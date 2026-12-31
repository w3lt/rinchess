//! The participants of an experiment and their settings.

use super::LimitConfig;
use rinchess_search::{Preset, SearchConfig, StandardEvaluator};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;

/// A participant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum EngineConfig {
    /// A RinChess search inside the arena process.
    Native(NativeConfig),
    /// An external executable.
    Uci(UciConfig),
    /// Uniformly random legal moves.
    Random(RandomConfig),
}

/// A RinChess search inside the arena process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeConfig {
    /// Unique among the participants.
    pub name: String,
    /// The [`Preset`] to start from.
    #[serde(default = "default_preset")]
    pub preset: String,
    /// `classical` or `material`.
    #[serde(default = "default_evaluator")]
    pub evaluator: String,
    /// The transposition table size in MiB.
    #[serde(default = "default_hash")]
    pub hash_mib: usize,
    /// A budget that differs from the common one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<LimitConfig>,
    /// Changes to the preset, by the names of [`SearchConfig::KEYS`].
    #[serde(default)]
    pub search: BTreeMap<String, OptionValue>,
}

fn default_preset() -> String {
    Preset::Full.name().to_owned()
}

fn default_evaluator() -> String {
    "classical".to_owned()
}

const fn default_hash() -> usize {
    16
}

impl NativeConfig {
    /// Returns the search configuration described by the settings.
    ///
    /// # Errors
    ///
    /// Describes the first problem.
    pub fn search_config(&self) -> Result<SearchConfig, String> {
        let preset = Preset::from_name(&self.preset).ok_or_else(|| {
            let known: Vec<_> = Preset::ALL.iter().map(|preset| preset.name()).collect();
            format!(
                "unknown preset {:?}, expected one of {}",
                self.preset,
                known.join(", ")
            )
        })?;
        let mut config = SearchConfig {
            hash_mib: self.hash_mib,
            ..preset.config()
        };
        for (key, value) in &self.search {
            if key == "hash_mib" {
                return Err("set hash_mib next to the preset, not under search".to_owned());
            }
            config
                .set(key, &value.to_string())
                .map_err(|error| error.to_string())?;
        }
        config.validate().map_err(|error| error.to_string())?;
        Ok(config)
    }

    /// Returns the evaluator.
    ///
    /// # Errors
    ///
    /// Fails if the name is unknown.
    pub fn standard_evaluator(&self) -> Result<StandardEvaluator, String> {
        self.evaluator.parse().map_err(|error| format!("{error}"))
    }
}

/// An external engine that speaks UCI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UciConfig {
    /// Unique among the participants.
    pub name: String,
    /// The executable. `PATH` is not searched.
    pub command: PathBuf,
    /// Arguments, passed as they are without a shell.
    #[serde(default)]
    pub args: Vec<String>,
    /// The directory the engine runs in. By default that of the arena.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<PathBuf>,
    /// Files such as network weights that belong to the engine's identity.
    #[serde(default)]
    pub fingerprint_files: Vec<PathBuf>,
    /// Keeps the process for the next game instead of starting a new one.
    #[serde(default)]
    pub keep_alive: bool,
    /// A budget that differs from the common one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limits: Option<LimitConfig>,
    /// UCI options the engine must support, sent in this order.
    #[serde(default)]
    pub options: OptionList,
    /// UCI options that are skipped, and reported, if unsupported. Sent after
    /// the others.
    #[serde(default)]
    pub optional_options: OptionList,
}

/// A player of uniformly random legal moves.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomConfig {
    /// Unique among the participants.
    pub name: String,
}

/// Engine settings in the order they were written. The order can matter: a
/// preset, for example, must be chosen before it is modified.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OptionList(pub Vec<(String, OptionValue)>);

impl Serialize for OptionList {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(name, value)| (name, value)))
    }
}

impl<'de> Deserialize<'de> for OptionList {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Entries;
        impl<'de> Visitor<'de> for Entries {
            type Value = OptionList;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a table of options")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OptionList, A::Error> {
                let mut entries = Vec::new();
                while let Some(entry) = map.next_entry()? {
                    entries.push(entry);
                }
                Ok(OptionList(entries))
            }
        }
        deserializer.deserialize_map(Entries)
    }
}

/// The value of an engine setting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum OptionValue {
    /// `true` or `false`.
    Bool(bool),
    /// A whole number.
    Integer(i64),
    /// Anything else.
    Text(String),
}

impl fmt::Display for OptionValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(value) => value.fmt(f),
            Self::Integer(value) => value.fmt(f),
            Self::Text(value) => value.fmt(f),
        }
    }
}

impl EngineConfig {
    /// Returns the participant's name.
    pub fn name(&self) -> &str {
        match self {
            Self::Native(engine) => &engine.name,
            Self::Uci(engine) => &engine.name,
            Self::Random(engine) => &engine.name,
        }
    }

    /// Returns the budget that differs from the common one, if any.
    pub fn own_limits(&self) -> Option<LimitConfig> {
        match self {
            Self::Native(engine) => engine.limits,
            Self::Uci(engine) => engine.limits,
            Self::Random(_) => None,
        }
    }

    /// Returns the memory for transposition tables of one instance in MiB, or
    /// `None` if unknown.
    pub fn hash_mib(&self) -> Option<u64> {
        match self {
            Self::Native(engine) => {
                let uses_table = engine.search_config().is_ok_and(|c| c.transposition_table);
                Some(if uses_table {
                    engine.hash_mib as u64
                } else {
                    0
                })
            }
            Self::Uci(engine) => engine.option("hash")?.to_string().parse().ok(),
            Self::Random(_) => Some(0),
        }
    }

    /// Returns the number of search threads, or `None` if unknown.
    pub fn threads(&self) -> Option<u64> {
        match self {
            Self::Uci(engine) => engine.option("threads")?.to_string().parse().ok(),
            Self::Native(_) | Self::Random(_) => Some(1),
        }
    }
}

impl UciConfig {
    /// Returns a requested option. Names are not case-sensitive.
    fn option(&self, name: &str) -> Option<&OptionValue> {
        self.options
            .0
            .iter()
            .chain(&self.optional_options.0)
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value)
    }
}

/// Chooses the TOML type that a hand-written file would use.
pub(super) fn parse_value(text: &str) -> OptionValue {
    if let Ok(value) = text.parse() {
        OptionValue::Bool(value)
    } else if let Ok(value) = text.parse() {
        OptionValue::Integer(value)
    } else {
        OptionValue::Text(text.to_owned())
    }
}
