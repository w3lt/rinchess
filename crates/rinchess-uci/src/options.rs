//! Engine options.

use rinchess_search::{Preset, SearchConfig, StandardEvaluator};
use std::time::Duration;

const DEFAULT_OVERHEAD_MS: u64 = 10;
const MAX_OVERHEAD_MS: u64 = 5_000;

/// The settings that GUIs can change.
#[derive(Clone, Debug)]
pub(crate) struct Options {
    pub(crate) config: SearchConfig,
    pub(crate) evaluator: StandardEvaluator,
    pub(crate) move_overhead: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            config: SearchConfig::default(),
            evaluator: StandardEvaluator::default(),
            move_overhead: Duration::from_millis(DEFAULT_OVERHEAD_MS),
        }
    }
}

/// What has to happen after an option was changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    /// The engine must be given the new configuration or evaluator.
    Reconfigure,
    /// The transposition table must be cleared.
    ClearHash,
    /// The new value is used by the next search.
    None,
}

impl Options {
    /// Returns the option declarations sent in reply to `uci`.
    pub(crate) fn declarations() -> Vec<String> {
        let defaults = SearchConfig::default();
        let presets: String = Preset::ALL
            .iter()
            .map(|preset| format!(" var {preset}"))
            .collect();
        vec![
            format!(
                "option name Hash type spin default {} min 1 max {}",
                defaults.hash_mib,
                SearchConfig::MAX_HASH_MIB
            ),
            "option name Clear Hash type button".to_owned(),
            format!(
                "option name Move Overhead type spin default {DEFAULT_OVERHEAD_MS} min 0 max \
                 {MAX_OVERHEAD_MS}"
            ),
            // For research. Ordinary users can ignore the rest.
            "option name Evaluator type combo default classical var classical var material"
                .to_owned(),
            format!(
                "option name Search Preset type combo default {}{presets}",
                Preset::Full
            ),
            "option name Search Config type string default <empty>".to_owned(),
        ]
    }

    /// Changes an option. Names are not case-sensitive.
    pub(crate) fn set(&mut self, name: &str, value: Option<&str>) -> Result<Effect, String> {
        let needed = || value.ok_or_else(|| format!("option {name} needs a value"));
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                let mebibytes = number(name, needed()?, 1, SearchConfig::MAX_HASH_MIB as u64)?;
                self.config.hash_mib = mebibytes as usize;
                Ok(Effect::Reconfigure)
            }
            "clear hash" => Ok(Effect::ClearHash),
            "move overhead" => {
                let millis = number(name, needed()?, 0, MAX_OVERHEAD_MS)?;
                self.move_overhead = Duration::from_millis(millis);
                Ok(Effect::None)
            }
            "evaluator" => {
                self.evaluator = needed()?.parse().map_err(|error| format!("{error}"))?;
                Ok(Effect::Reconfigure)
            }
            "search preset" => {
                let value = needed()?;
                let preset =
                    Preset::from_name(value).ok_or_else(|| format!("unknown preset {value:?}"))?;
                // The table size belongs to the Hash option.
                self.config = SearchConfig {
                    hash_mib: self.config.hash_mib,
                    ..preset.config()
                };
                Ok(Effect::Reconfigure)
            }
            "search config" => {
                let value = needed()?;
                if value != "<empty>" {
                    let hash_mib = self.config.hash_mib;
                    let mut config = self.config.clone();
                    config.apply(value).map_err(|error| error.to_string())?;
                    if !value.contains("hash_mib") {
                        config.hash_mib = hash_mib;
                    }
                    self.config = config;
                }
                Ok(Effect::Reconfigure)
            }
            _ => Err(format!("unknown option {name:?}")),
        }
    }
}

fn number(name: &str, value: &str, min: u64, max: u64) -> Result<u64, String> {
    match value.parse() {
        Ok(number) if (min..=max).contains(&number) => Ok(number),
        _ => Err(format!(
            "option {name} must be between {min} and {max}, not {value:?}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_applied() {
        let mut options = Options::default();
        assert_eq!(options.set("hash", Some("3")), Ok(Effect::Reconfigure));
        assert_eq!(options.set("Clear Hash", None), Ok(Effect::ClearHash));
        assert_eq!(options.set("Move Overhead", Some("25")), Ok(Effect::None));
        assert_eq!(options.move_overhead, Duration::from_millis(25));
        options.set("Search Preset", Some("alpha-beta")).unwrap();
        assert!(!options.config.quiescence);
        options
            .set("Search Config", Some("full aspiration_windows=true"))
            .unwrap();
        assert!(options.config.aspiration_windows);
        assert_eq!(options.config.hash_mib, 3, "presets keep the hash size");
        options.set("Search Config", Some("hash_mib=5")).unwrap();
        assert_eq!(options.config.hash_mib, 5);
    }

    #[test]
    fn bad_values_change_nothing() {
        let mut options = Options::default();
        for (name, value) in [
            ("Hash", Some("0")),
            ("Hash", Some("many")),
            ("Hash", None),
            ("Move Overhead", Some("-1")),
            ("Evaluator", Some("neural")),
            ("Search Preset", Some("best")),
            ("Search Config", Some("alpha_beta=false")),
            ("Ponder", Some("true")),
        ] {
            assert!(options.set(name, value).is_err(), "{name}");
        }
        assert_eq!(options.config, SearchConfig::default());
    }
}
