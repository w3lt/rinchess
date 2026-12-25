//! Interpretation of single messages from UCI engines.

use crate::agent::{Bound, Evaluation, EvaluationValue, MoveInfo};

/// Principal variations are cut off at this length.
const MAX_PV_MOVES: usize = 64;

/// An option declared by an engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UciOption {
    /// The name as declared.
    pub name: String,
    /// The type with its constraints.
    pub kind: OptionKind,
}

/// The type of an option.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(missing_docs)] // The names are those of the protocol.
pub enum OptionKind {
    Check {
        default: Option<String>,
    },
    Spin {
        default: Option<String>,
        min: Option<i64>,
        max: Option<i64>,
    },
    Combo {
        default: Option<String>,
        values: Vec<String>,
    },
    Button,
    String {
        default: Option<String>,
    },
}

impl UciOption {
    /// Parses what follows `option`. Names and values may contain spaces.
    pub(super) fn parse(words: &[&str]) -> Option<Self> {
        const KEYS: [&str; 5] = ["type", "default", "min", "max", "var"];
        let words = words.strip_prefix(&["name"])?;
        let name_end = words.iter().position(|&word| word == "type")?;
        let name = words[..name_end].join(" ");
        if name.is_empty() {
            return None;
        }
        let kind = *words.get(name_end + 1)?;
        let mut default = None;
        let (mut min, mut max) = (None, None);
        let mut values = Vec::new();
        let mut rest = &words[name_end + 2..];
        while let Some((&key, tail)) = rest.split_first() {
            let end = tail
                .iter()
                .position(|word| KEYS.contains(word))
                .unwrap_or(tail.len());
            let value = tail[..end].join(" ");
            match key {
                "default" => default = Some(value),
                "min" => min = value.parse().ok(),
                "max" => max = value.parse().ok(),
                "var" => values.push(value),
                _ => {}
            }
            rest = &tail[end..];
        }
        let kind = match kind {
            "check" => OptionKind::Check { default },
            "spin" => OptionKind::Spin { default, min, max },
            "combo" => OptionKind::Combo { default, values },
            "button" => OptionKind::Button,
            "string" => OptionKind::String { default },
            _ => return None,
        };
        Some(Self { name, kind })
    }

    /// Checks whether the option accepts a value.
    pub(super) fn check(&self, value: &str) -> Result<(), String> {
        let name = &self.name;
        match &self.kind {
            OptionKind::Check { .. } if !matches!(value, "true" | "false") => Err(format!(
                "option {name} must be true or false, not {value:?}"
            )),
            OptionKind::Spin { min, max, .. } => match value.parse::<i64>() {
                Ok(number)
                    if min.is_none_or(|min| number >= min)
                        && max.is_none_or(|max| number <= max) =>
                {
                    Ok(())
                }
                _ => Err(format!(
                    "option {name} must be a number from {} to {}, not {value:?}",
                    min.map_or("-∞".to_owned(), |min| min.to_string()),
                    max.map_or("∞".to_owned(), |max| max.to_string()),
                )),
            },
            OptionKind::Combo { values, .. }
                if !values.iter().any(|known| known.eq_ignore_ascii_case(value)) =>
            {
                Err(format!(
                    "option {name} must be one of {values:?}, not {value:?}"
                ))
            }
            OptionKind::Button if value != "true" => Err(format!(
                "option {name} is a button, which can only be set to true"
            )),
            _ => Ok(()),
        }
    }

    /// Returns the declared default. Buttons have none.
    pub fn default(&self) -> Option<&str> {
        match &self.kind {
            OptionKind::Check { default }
            | OptionKind::Spin { default, .. }
            | OptionKind::Combo { default, .. }
            | OptionKind::String { default } => default.as_deref(),
            OptionKind::Button => None,
        }
    }
}

/// Returns whether a text has the form of a move, legal or not.
pub(super) fn is_move(text: &str) -> bool {
    let bytes = text.as_bytes();
    let is_square = |at: usize| {
        matches!(bytes.get(at), Some(b'a'..=b'h')) && matches!(bytes.get(at + 1), Some(b'1'..=b'8'))
    };
    is_square(0)
        && is_square(2)
        && match bytes.len() {
            4 => true,
            5 => matches!(bytes[4], b'n' | b'b' | b'r' | b'q'),
            _ => false,
        }
}

/// Merges what follows `info` into what is known about the search. Anything
/// that cannot be understood is ignored.
pub(super) fn merge_info(info: &mut MoveInfo, words: &[&str]) {
    let mut depth = None;
    let mut selective_depth = None;
    let mut evaluation = None;
    let mut pv = None;
    let mut index = 0;
    while let Some(&word) = words.get(index) {
        index += 1;
        let value = words.get(index).copied().unwrap_or_default();
        match word {
            // Free text, which could look like anything.
            "string" => break,
            // Only the best line describes the decision.
            "multipv" if value != "1" => return,
            "depth" => depth = value.parse().ok(),
            "seldepth" => selective_depth = value.parse().ok(),
            "nodes" => info.nodes = value.parse().ok().or(info.nodes),
            "time" => info.engine_time_ms = value.parse().ok().or(info.engine_time_ms),
            "nps" => info.nps = value.parse().ok().or(info.nps),
            "hashfull" => info.hash_permille = value.parse().ok().or(info.hash_permille),
            "tbhits" => {
                if value.parse::<u64>().is_ok() {
                    info.extra.insert(word.to_owned(), value.to_owned());
                }
            }
            "wdl" => {
                let values = words.get(index..index + 3).unwrap_or_default();
                if values.len() == 3 && values.iter().all(|value| value.parse::<u32>().is_ok()) {
                    info.extra.insert(word.to_owned(), values.join(" "));
                }
            }
            "score" => {
                let number = words.get(index + 1).and_then(|number| number.parse().ok());
                let value = match (value, number) {
                    ("cp", Some(number)) => Some(EvaluationValue::Centipawns(number)),
                    ("mate", Some(number)) => Some(EvaluationValue::Mate(number)),
                    _ => None,
                };
                let bound = match words.get(index + 2) {
                    Some(&"lowerbound") => Some(Bound::Lower),
                    Some(&"upperbound") => Some(Bound::Upper),
                    _ => None,
                };
                evaluation = value.map(|value| Evaluation { value, bound });
            }
            "pv" => {
                let moves: Vec<_> = words[index..]
                    .iter()
                    .copied()
                    .take_while(|word| is_move(word))
                    .take(MAX_PV_MOVES)
                    .collect();
                pv = (!moves.is_empty()).then(|| moves.join(" "));
            }
            _ => {}
        }
    }
    // Without a score, a depth is only that of the iteration in progress.
    if evaluation.is_some() {
        info.evaluation = evaluation;
        info.depth = depth.or(info.depth);
        info.selective_depth = selective_depth.or(info.selective_depth);
        if pv.is_some() {
            info.pv = pv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn option(line: &str) -> Option<UciOption> {
        UciOption::parse(&line.split_whitespace().collect::<Vec<_>>())
    }

    fn info(lines: &[&str]) -> MoveInfo {
        let mut info = MoveInfo::default();
        for line in lines {
            merge_info(&mut info, &line.split_whitespace().collect::<Vec<_>>());
        }
        info
    }

    #[test]
    fn options_of_every_type() {
        let spin = option("name Move Overhead type spin default 10 min 0 max 5000").unwrap();
        assert_eq!(spin.name, "Move Overhead");
        assert_eq!(spin.default(), Some("10"));
        assert!(
            spin.check("5000").is_ok() && spin.check("5001").is_err() && spin.check("x").is_err()
        );
        let combo =
            option("name Style type combo default Very Solid var Very Solid var Risky").unwrap();
        assert_eq!(combo.default(), Some("Very Solid"));
        assert!(combo.check("risky").is_ok() && combo.check("Solid").is_err());
        let check = option("name Ponder type check default false").unwrap();
        assert!(check.check("true").is_ok() && check.check("1").is_err());
        assert_eq!(
            option("name Clear Hash type button").unwrap().kind,
            OptionKind::Button
        );
        let string = option("name File type string default <empty>").unwrap();
        assert_eq!(string.default(), Some("<empty>"));
        assert!(string.check("any thing").is_ok());
    }

    #[test]
    fn malformed_options_are_ignored() {
        for line in [
            "",
            "name",
            "name X",
            "name X type",
            "name X type magic",
            "name type spin",
        ] {
            assert_eq!(option(line), None, "{line}");
        }
    }

    #[test]
    fn progress_is_merged() {
        let info = info(&[
            "depth 9 seldepth 14 multipv 1 score cp -31 lowerbound nodes 100 nps 50 time 2 pv e2e4 e7e5",
            "depth 10 currmove d2d4 currmovenumber 2",
            "depth 10 multipv 2 score cp 900 nodes 7 pv a2a3",
            "nodes 200 hashfull 12 tbhits 3",
        ]);
        let evaluation = info.evaluation.unwrap();
        assert_eq!(evaluation.value, EvaluationValue::Centipawns(-31));
        assert_eq!(evaluation.bound, Some(Bound::Lower));
        assert_eq!(
            (info.depth, info.selective_depth, info.nodes),
            (Some(9), Some(14), Some(200))
        );
        assert_eq!(
            (info.pv.as_deref(), info.hash_permille),
            (Some("e2e4 e7e5"), Some(12))
        );
        assert_eq!(info.extra["tbhits"], "3");
        assert_eq!(info.quiescence_nodes, None, "never reported by UCI engines");
    }

    #[test]
    fn garbage_leaves_values_unavailable() {
        let garbage = [
            "",
            "score",
            "score cp",
            "score cp x",
            "depth",
            "nodes many",
            "pv",
            "wdl 1 2",
            "string score cp 5 nodes 3",
            "score mate 99999999999999",
            "depth -4 score cp",
        ];
        assert_eq!(info(&garbage), MoveInfo::default());
    }

    #[test]
    fn move_syntax() {
        for text in ["e2e4", "a7a8q", "h2h1n"] {
            assert!(is_move(text), "{text}");
        }
        for text in [
            "", "e2", "e2e9", "i2e4", "e7e8k", "e7e8Q", "0000", "(none)", "e2e4é",
        ] {
            assert!(!is_move(text), "{text}");
        }
    }
}
