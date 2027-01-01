//! Parsing of UCI commands.
//!
//! Parsing is purely syntactic. Positions and moves are interpreted by the
//! session, since they depend on its state.

use std::time::Duration;

/// A command sent by the GUI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    /// The first command. The engine introduces itself.
    Uci,
    /// Asks for an answer when everything before is done.
    IsReady,
    /// The next position belongs to another game.
    UciNewGame,
    /// Changes an option.
    SetOption {
        /// Its name, which may contain spaces.
        name: String,
        /// Its value. Buttons have none.
        value: Option<String>,
    },
    /// Sets up a game.
    Position {
        /// `None` is the starting position.
        fen: Option<String>,
        /// The moves after it, in UCI notation.
        moves: Vec<String>,
    },
    /// Asks for a move.
    Go(Go),
    /// Ends the search, which then reports its move.
    Stop,
    /// Ends the program.
    Quit,
}

/// The parameters of `go`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Go {
    /// Search no deeper than this.
    pub depth: Option<u32>,
    /// Search about so many nodes.
    pub nodes: Option<u64>,
    /// Use exactly this time.
    pub move_time: Option<Duration>,
    /// White's remaining time.
    pub white_time: Option<Duration>,
    /// Black's remaining time.
    pub black_time: Option<Duration>,
    /// What White gains for each move.
    pub white_increment: Option<Duration>,
    /// What Black gains for each move.
    pub black_increment: Option<Duration>,
    /// Moves until the next time control.
    pub moves_to_go: Option<u32>,
    /// Search until `stop`.
    pub infinite: bool,
    /// Problems that do not prevent a search, to be reported.
    pub warnings: Vec<String>,
}

/// Parses one line. Returns `Ok(None)` for an empty one.
///
/// Unknown words before a command are skipped, as the protocol demands.
///
/// # Errors
///
/// Fails if the line contains no command, or an incomplete one.
pub fn parse(line: &str) -> Result<Option<Command>, String> {
    let mut words = line.split_whitespace();
    let Some(first) = words.clone().next() else {
        return Ok(None);
    };
    while let Some(word) = words.next() {
        let rest: Vec<&str> = words.clone().collect();
        return match word {
            "uci" => Ok(Some(Command::Uci)),
            "isready" => Ok(Some(Command::IsReady)),
            "ucinewgame" => Ok(Some(Command::UciNewGame)),
            "setoption" => parse_option(&rest).map(Some),
            "position" => parse_position(&rest).map(Some),
            "go" => Ok(Some(Command::Go(parse_go(&rest)))),
            "stop" => Ok(Some(Command::Stop)),
            "quit" => Ok(Some(Command::Quit)),
            _ => continue,
        };
    }
    Err(format!("unknown command {first:?}"))
}

/// Parses `name <words> [value <words>]`.
fn parse_option(words: &[&str]) -> Result<Command, String> {
    let Some((&"name", rest)) = words.split_first() else {
        return Err("setoption needs a name".to_owned());
    };
    let (name, value) = match rest.iter().position(|&word| word == "value") {
        Some(index) => (&rest[..index], Some(rest[index + 1..].join(" "))),
        None => (rest, None),
    };
    if name.is_empty() {
        return Err("setoption needs a name".to_owned());
    }
    Ok(Command::SetOption {
        name: name.join(" "),
        value,
    })
}

/// Parses `startpos | fen <fields>`, each with optional `moves <moves>`.
fn parse_position(words: &[&str]) -> Result<Command, String> {
    let (setup, moves) = match words.iter().position(|&word| word == "moves") {
        Some(index) => (&words[..index], &words[index + 1..]),
        None => (words, &[][..]),
    };
    let fen = match setup {
        ["startpos"] => None,
        ["fen", fields @ ..] => Some(match fields.len() {
            // Some programs leave out the move counters.
            4 => format!("{} 0 1", fields.join(" ")),
            _ => fields.join(" "),
        }),
        _ => return Err("position needs startpos or fen".to_owned()),
    };
    Ok(Command::Position {
        fen,
        moves: moves.iter().map(|&mv| mv.to_owned()).collect(),
    })
}

fn parse_go(words: &[&str]) -> Go {
    let mut go = Go::default();
    let mut words = words.iter().copied().peekable();
    while let Some(word) = words.next() {
        match word {
            "infinite" => {
                go.infinite = true;
                continue;
            }
            "ponder" => {
                go.warnings.push("pondering is not supported".to_owned());
                continue;
            }
            "searchmoves" | "mate" => {
                go.warnings.push(format!("go {word} is not supported"));
                // Its arguments are not parameters of their own.
                while words.next_if(|word| !is_go_parameter(word)).is_some() {}
                continue;
            }
            _ if !is_go_parameter(word) => {
                go.warnings.push(format!("unknown go parameter {word:?}"));
                continue;
            }
            _ => {}
        }
        // Everything else takes a number. GUIs may send negative times.
        let value = words.next_if(|word| !is_go_parameter(word));
        let Some(number) = value.and_then(|value| value.parse::<i64>().ok()) else {
            go.warnings
                .push(format!("go {word} needs a number, not {value:?}"));
            continue;
        };
        let number = u64::try_from(number).unwrap_or(0);
        let small = u32::try_from(number).unwrap_or(u32::MAX);
        let time = Some(Duration::from_millis(number));
        match word {
            "depth" => go.depth = Some(small),
            "nodes" => go.nodes = Some(number),
            "movetime" => go.move_time = time,
            "wtime" => go.white_time = time,
            "btime" => go.black_time = time,
            "winc" => go.white_increment = time,
            "binc" => go.black_increment = time,
            _ => go.moves_to_go = Some(small),
        }
    }
    go
}

fn is_go_parameter(word: &str) -> bool {
    matches!(
        word,
        "searchmoves"
            | "ponder"
            | "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "depth"
            | "nodes"
            | "mate"
            | "movetime"
            | "infinite"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn go(line: &str) -> Go {
        match parse(line) {
            Ok(Some(Command::Go(go))) => go,
            other => panic!("{line}: {other:?}"),
        }
    }

    #[test]
    fn simple_commands() {
        assert_eq!(parse("  uci \r"), Ok(Some(Command::Uci)));
        assert_eq!(parse("isready"), Ok(Some(Command::IsReady)));
        assert_eq!(parse(""), Ok(None));
        assert_eq!(parse("joho isready"), Ok(Some(Command::IsReady)));
        assert!(parse("joho").is_err());
    }

    #[test]
    fn options_may_contain_spaces() {
        assert_eq!(
            parse("setoption name Clear Hash"),
            Ok(Some(Command::SetOption {
                name: "Clear Hash".to_owned(),
                value: None
            }))
        );
        assert_eq!(
            parse("setoption name Search Config value full  hash_mib=2"),
            Ok(Some(Command::SetOption {
                name: "Search Config".to_owned(),
                value: Some("full hash_mib=2".to_owned())
            }))
        );
        assert!(parse("setoption").is_err());
        assert!(parse("setoption name value 3").is_err());
    }

    #[test]
    fn positions() {
        assert_eq!(
            parse("position startpos moves e2e4 e7e5"),
            Ok(Some(Command::Position {
                fen: None,
                moves: vec!["e2e4".to_owned(), "e7e5".to_owned()]
            }))
        );
        assert_eq!(
            parse("position fen 4k3/8/8/8/8/8/8/4K3 w - -"),
            Ok(Some(Command::Position {
                fen: Some("4k3/8/8/8/8/8/8/4K3 w - - 0 1".to_owned()),
                moves: Vec::new()
            }))
        );
        assert!(parse("position").is_err());
        assert!(parse("position e2e4").is_err());
    }

    #[test]
    fn go_parameters() {
        let ms = |millis| Some(Duration::from_millis(millis));
        assert_eq!(
            go("go wtime 1000 btime -5 winc 10 binc 20 movestogo 3"),
            Go {
                white_time: ms(1000),
                black_time: ms(0),
                white_increment: ms(10),
                black_increment: ms(20),
                moves_to_go: Some(3),
                ..Go::default()
            }
        );
        assert_eq!(go("go"), Go::default());
        assert!(go("go infinite").infinite);
        assert_eq!(go("go depth 99999999999").depth, Some(u32::MAX));
    }

    #[test]
    fn bad_go_parameters_are_reported_but_harmless() {
        let go = go("go depth x nodes 7 searchmoves e2e4 d2d4 movetime depth 3 frobnicate");
        assert_eq!((go.depth, go.nodes, go.move_time), (Some(3), Some(7), None));
        assert_eq!(go.warnings.len(), 4);
    }
}
