//! The configuration of a dataset.

use crate::openings::{Evaluation, Openings};
use crate::synthetic::Endgame;
use rinchess_rl::dataset::Source;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// The version of the configuration format.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

/// A configuration that cannot be used. Lists all problems that were found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError(pub Vec<String>);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.join("\n"))
    }
}

impl std::error::Error for ConfigError {}

/// The content of a configuration file. Paths are not written to manifests.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DatasetConfig {
    /// Always [`CONFIG_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The name of the dataset.
    pub name: String,
    /// The seed of all random choices.
    pub seed: u64,
    /// The number of starts.
    pub starts: u32,
    /// The number of starts after which a shard is closed.
    #[serde(default = "default_shard_starts")]
    pub shard_starts: u32,
    /// The share of each source.
    pub mixture: Mixture,
    /// The share of each split.
    #[serde(default)]
    pub split: SplitConfig,
    /// Constructed endgames.
    #[serde(default)]
    pub synthetic: SyntheticConfig,
    /// Random games.
    #[serde(default)]
    pub random: RandomConfig,
    /// Games of the classical engine.
    #[serde(default)]
    pub classical: ClassicalConfig,
    /// Opening suites that are used to evaluate agents, relative to this file.
    #[serde(default, skip_serializing)]
    pub evaluation_suites: Vec<PathBuf>,
}

const fn default_shard_starts() -> u32 {
    1_000
}

/// The weights of the sources. Their sum does not matter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[allow(missing_docs)]
pub struct Mixture {
    pub standard: f64,
    pub synthetic: f64,
    pub random: f64,
    pub classical: f64,
}

impl Mixture {
    /// Returns the weight of a source.
    pub const fn weight(&self, source: Source) -> f64 {
        match source {
            Source::Standard => self.standard,
            Source::Synthetic => self.synthetic,
            Source::Random => self.random,
            Source::Classical => self.classical,
        }
    }
}

/// The shares of the splits, which must add up to 1.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub struct SplitConfig {
    pub train: f64,
    pub validation: f64,
    pub test: f64,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            train: 0.9,
            validation: 0.05,
            test: 0.05,
        }
    }
}

/// How endgames are constructed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SyntheticConfig {
    /// The kinds of endgames, which all occur equally often.
    pub endgames: Vec<Endgame>,
    /// How many placements are tried for one endgame.
    pub max_attempts: u32,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            endgames: Endgame::ALL.to_vec(),
            max_attempts: 1_000,
        }
    }
}

/// How random games are played.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RandomConfig {
    /// The greatest length. Each game has a random length up to this one, unless
    /// it ends earlier.
    pub max_plies: u32,
    /// The largest number of starts from one game.
    pub starts_per_game: u32,
}

impl Default for RandomConfig {
    fn default() -> Self {
        Self {
            max_plies: 160,
            starts_per_game: 2,
        }
    }
}

/// How games of the classical engine are obtained.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassicalConfig {
    /// The file with the opening families, relative to this file.
    #[serde(skip_serializing)]
    pub openings: Option<PathBuf>,
    /// How many different openings are derived from each family.
    pub openings_per_family: u32,
    /// The smallest number of random moves after the moves of the family.
    pub min_random_plies: u32,
    /// The largest number of random moves after the moves of the family.
    pub max_random_plies: u32,
    /// The participants. Everyone plays everyone from both sides of each opening.
    pub engines: Vec<EngineConfig>,
    /// The length at which a game is cut off.
    pub max_plies: u32,
    /// The largest number of starts from one game.
    pub starts_per_game: u32,
    /// Whether to use the legal moves of games that were cut off. Such games
    /// have no result, and none is recorded.
    pub keep_truncated: bool,
    /// Finished arena experiments to take games from in addition, relative to
    /// this file. Only their moves are used.
    #[serde(skip_serializing)]
    pub imports: Vec<PathBuf>,
}

impl Default for ClassicalConfig {
    fn default() -> Self {
        Self {
            openings: None,
            openings_per_family: 2,
            min_random_plies: 2,
            max_random_plies: 5,
            engines: Vec::new(),
            max_plies: 300,
            starts_per_game: 5,
            keep_truncated: false,
            imports: Vec::new(),
        }
    }
}

/// A participant in the classical games.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// `classical` or `material`.
    pub evaluator: String,
    /// The nodes for each move.
    pub nodes: u64,
}

impl EngineConfig {
    /// Returns the name used in the arena.
    pub fn name(&self) -> String {
        format!("{}-{}", self.evaluator, self.nodes)
    }
}

/// A validated configuration with everything it refers to.
#[derive(Clone, Debug)]
pub struct Definition {
    /// The configuration.
    pub config: DatasetConfig,
    /// The opening families.
    pub openings: Openings,
    /// The openings reserved for evaluation.
    pub evaluation: Evaluation,
    /// The directories of the arena experiments to import.
    pub imports: Vec<PathBuf>,
}

impl Definition {
    /// Reads and validates a configuration file.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path)
            .map_err(|error| ConfigError(vec![format!("{}: {error}", path.display())]))?;
        let base = path.parent().unwrap_or(Path::new("."));
        Self::parse(&text, base)
    }

    /// Validates the text of a configuration whose paths are relative to `base`.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn parse(text: &str, base: &Path) -> Result<Self, ConfigError> {
        let config: DatasetConfig =
            toml::from_str(text).map_err(|error| ConfigError(vec![error.to_string()]))?;
        let mut problems = config.problems();
        let mut evaluation = Evaluation::default();
        for path in &config.evaluation_suites {
            if let Err(error) = evaluation.add(&base.join(path)) {
                problems.push(error);
            }
        }
        let openings = match &config.classical.openings {
            Some(path) => Openings::load(&base.join(path), &evaluation).unwrap_or_else(|error| {
                problems.extend(error);
                Openings::default()
            }),
            None => Openings::default(),
        };
        if !problems.is_empty() {
            return Err(ConfigError(problems));
        }
        Ok(Self {
            imports: config
                .classical
                .imports
                .iter()
                .map(|path| base.join(path))
                .collect(),
            config,
            openings,
            evaluation,
        })
    }

    /// Returns how many starts each source provides, in the order of
    /// [`Source::ALL`]. Remainders go to the sources with the largest fractions.
    pub fn quotas(&self) -> [u32; 4] {
        let weights = Source::ALL.map(|source| self.config.mixture.weight(source));
        let total: f64 = weights.iter().sum();
        let exact = weights.map(|weight| f64::from(self.config.starts) * weight / total);
        // Shares like 0.15 are not exact in binary.
        let mut quotas = exact.map(|share| (share + 1e-9).floor() as u32);
        let mut order = [0, 1, 2, 3];
        order.sort_by(|&a, &b| {
            let rest = |index: usize| exact[index] - f64::from(quotas[index]);
            rest(b).total_cmp(&rest(a)).then(a.cmp(&b))
        });
        let missing = self.config.starts - quotas.iter().sum::<u32>();
        for index in order.into_iter().take(missing as usize) {
            quotas[index] += 1;
        }
        quotas
    }

    /// Divides the starts of a source between training, validation, and test.
    pub fn split_quotas(&self, quota: u32) -> [u32; 3] {
        let share = |fraction: f64| (f64::from(quota) * fraction).round() as u32;
        let validation = share(self.config.split.validation).min(quota);
        let test = share(self.config.split.test).min(quota - validation);
        [quota - validation - test, validation, test]
    }
}

impl DatasetConfig {
    fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut require = |condition: bool, problem: &str| {
            if !condition {
                problems.push(problem.to_owned());
            }
        };
        require(
            self.schema_version == CONFIG_SCHEMA_VERSION,
            "schema_version must be 1",
        );
        let is_plain = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
        require(
            !self.name.is_empty() && self.name.len() <= 64 && self.name.chars().all(is_plain),
            "name must consist of letters, digits, '-', '_', and '.'",
        );
        require(
            (1..=100_000_000).contains(&self.starts),
            "starts must be between 1 and 100 million",
        );
        require(self.shard_starts > 0, "shard_starts must be positive");
        let weights = Source::ALL.map(|source| self.mixture.weight(source));
        require(
            weights
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.0)
                && weights.iter().sum::<f64>() > 0.0,
            "the weights of the mixture must not be negative, and one must be positive",
        );
        let split = self.split;
        let shares = [split.train, split.validation, split.test];
        require(
            shares.iter().all(|share| (0.0..=1.0).contains(share))
                && (shares.iter().sum::<f64>() - 1.0).abs() < 1e-9,
            "the shares of the splits must add up to 1",
        );
        if self.mixture.synthetic > 0.0 {
            require(
                !self.synthetic.endgames.is_empty() && self.synthetic.max_attempts > 0,
                "synthetic needs endgames and max_attempts",
            );
        }
        if self.mixture.random > 0.0 {
            require(
                self.random.max_plies > 0 && self.random.starts_per_game > 0,
                "random.max_plies and random.starts_per_game must be positive",
            );
        }
        if self.mixture.classical > 0.0 {
            let classical = &self.classical;
            require(
                classical.max_plies > 0 && classical.starts_per_game > 0,
                "classical.max_plies and classical.starts_per_game must be positive",
            );
            require(
                classical.openings.is_some() || !classical.imports.is_empty(),
                "classical needs openings to play from or experiments to import",
            );
            if classical.openings.is_some() {
                let mut names: Vec<_> = classical.engines.iter().map(EngineConfig::name).collect();
                names.sort();
                names.dedup();
                require(
                    names.len() >= 2 && names.len() == classical.engines.len(),
                    "classical needs at least two different engines",
                );
                require(
                    classical.openings_per_family > 0
                        && classical.min_random_plies <= classical.max_random_plies,
                    "classical.openings_per_family or the range of random plies is invalid",
                );
            }
            for engine in &classical.engines {
                require(
                    ["classical", "material"].contains(&engine.evaluator.as_str())
                        && engine.nodes > 0,
                    "an engine needs the evaluator classical or material, and nodes",
                );
            }
        }
        problems
    }
}
