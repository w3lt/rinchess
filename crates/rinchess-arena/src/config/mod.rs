//! The experiment configuration: its format, defaults, and validation.
//!
//! The same types describe a hand-written file and the resolved copy stored
//! with the results. Resolving fills in every default, so the copy is complete,
//! and it can be read again by the same code.

mod engines;
mod paths;
mod validation;

pub use engines::{EngineConfig, NativeConfig, OptionList, OptionValue, RandomConfig, UciConfig};
pub(crate) use validation::{is_label, is_name};

use crate::openings::{OpeningSuite, SuiteError};
use engines::parse_value;
use paths::{normalize, relative_to};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The version of the experiment format this crate reads and writes.
pub const SCHEMA_VERSION: u32 = 1;

/// A complete experiment definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentConfig {
    /// Must be [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Names the experiment and, by default, its result directory.
    pub name: String,
    /// Free text for the report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Determines opening selection, engine seeds, and bootstrap samples.
    pub seed: u64,
    /// Who plays whom, and how often.
    pub tournament: TournamentConfig,
    /// Where games start.
    #[serde(default)]
    pub openings: OpeningsConfig,
    /// The budget of every engine without its own.
    pub limits: LimitConfig,
    /// How time is charged.
    #[serde(default)]
    pub timing: TimingConfig,
    /// Timeouts that protect the tournament from broken engines.
    #[serde(default)]
    pub process: ProcessConfig,
    /// What is stored about each move.
    #[serde(default)]
    pub recording: RecordingConfig,
    /// How results are counted.
    #[serde(default)]
    pub statistics: StatisticsConfig,
    /// An optional sequential test.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprt: Option<SprtConfig>,
    /// The participants.
    pub engines: Vec<EngineConfig>,
}

/// The tournament structure.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TournamentConfig {
    /// Which participants meet.
    pub format: Format,
    /// Opening pairs per pairing and round. Each pair is two games.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pairs: Option<u32>,
    /// Games per pairing and round if openings are not paired.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub games: Option<u32>,
    /// How often everything is repeated, with new openings.
    #[serde(default = "one")]
    pub rounds: u32,
    /// In a comparison, the engine that all others play against. By default the
    /// first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<String>,
    /// Games played at the same time. Not part of the experiment's identity.
    #[serde(default = "one_worker")]
    pub concurrency: usize,
    /// Ends a game after this many plies played by the engines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_plies: Option<u32>,
    /// Who claims draws.
    #[serde(default)]
    pub draw_policy: DrawPolicy,
}

const fn one() -> u32 {
    1
}

const fn one_worker() -> usize {
    1
}

/// Which participants meet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Format {
    /// Two engines.
    Match,
    /// Everyone against everyone.
    RoundRobin,
    /// Two independent instances of one engine.
    SelfPlay,
    /// One baseline against each of the others, all on the same openings.
    Comparison,
}

/// Who claims draws by threefold repetition and the fifty-move rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DrawPolicy {
    /// The arena, as soon as the position on the board can be claimed.
    #[default]
    AutoClaim,
    /// Only the agents. Not possible with UCI engines.
    Strict,
}

/// Where games start.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OpeningsConfig {
    /// The opening suite. Without one, games start from the initial position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// The order in which openings are used.
    pub selection: Selection,
    /// Whether an opening may be used more than once per pairing.
    pub replacement: bool,
    /// Whether each opening is played twice with colors reversed. By default
    /// true, except in self-play.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paired: Option<bool>,
}

/// How openings are chosen from a suite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Selection {
    /// In file order. With replacement, the suite starts over when exhausted.
    #[default]
    Sequential,
    /// Uniformly at random, determined by the experiment's seed.
    Random,
}

/// The budget for each move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum LimitConfig {
    /// A fixed search depth.
    Depth {
        /// The depth in plies, as the engine understands it.
        depth: u32,
    },
    /// A fixed number of nodes, as the engine counts them.
    Nodes {
        /// The number of nodes.
        nodes: u64,
    },
    /// A fixed time for every move.
    Movetime {
        /// Milliseconds per move.
        movetime_ms: u64,
    },
    /// A game clock.
    Clock {
        /// Milliseconds at the start of the game.
        initial_time_ms: u64,
        /// Milliseconds added after each completed move.
        #[serde(default)]
        increment_ms: u64,
    },
}

impl LimitConfig {
    /// Returns whether results depend on the speed of the machine.
    pub const fn is_timed(self) -> bool {
        matches!(self, Self::Movetime { .. } | Self::Clock { .. })
    }
}

impl fmt::Display for LimitConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Depth { depth } => write!(f, "depth {depth}"),
            Self::Nodes { nodes } => write!(f, "{nodes} nodes per move"),
            Self::Movetime { movetime_ms } => write!(f, "{movetime_ms} ms per move"),
            Self::Clock {
                initial_time_ms,
                increment_ms,
            } => {
                write!(f, "{initial_time_ms} ms + {increment_ms} ms per move")
            }
        }
    }
}

/// How time is charged. Applies to all participants alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TimingConfig {
    /// Subtracted from the measured time of every move before it is charged.
    pub communication_overhead_ms: u64,
    /// How far a budget may be exceeded before the game is forfeited.
    pub margin_ms: u64,
    /// Time that native engines keep in reserve. UCI engines have options of
    /// their own for this.
    pub native_move_overhead_ms: u64,
}

impl Default for TimingConfig {
    fn default() -> Self {
        Self {
            communication_overhead_ms: 0,
            margin_ms: 50,
            native_move_overhead_ms: 10,
        }
    }
}

/// Timeouts for engines that do not react. These protect the tournament and are
/// unrelated to playing time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProcessConfig {
    /// From starting an executable to `uciok`.
    pub startup_timeout_ms: u64,
    /// From `isready` to `readyok`.
    pub ready_timeout_ms: u64,
    /// The longest search if the budget is a depth or a number of nodes.
    pub search_timeout_ms: u64,
    /// The time allowed beyond a timed budget before a search is stopped.
    pub watchdog_grace_ms: u64,
    /// The time to react to `stop` or `quit` before the process is killed.
    pub stop_timeout_ms: u64,
}

impl Default for ProcessConfig {
    fn default() -> Self {
        Self {
            startup_timeout_ms: 10_000,
            ready_timeout_ms: 10_000,
            search_timeout_ms: 600_000,
            watchdog_grace_ms: 2_000,
            stop_timeout_ms: 1_000,
        }
    }
}

/// What is stored about each game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordingConfig {
    /// The detail of the per-move analysis. Moves, times, and totals are always
    /// stored.
    pub analysis: Analysis,
}

/// The detail of the per-move analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Analysis {
    /// Nothing.
    Off,
    /// Everything except principal variations.
    #[default]
    Compact,
    /// Everything.
    Full,
}

/// How results are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StatisticsConfig {
    /// The number of bootstrap samples for confidence intervals.
    pub bootstrap_samples: u32,
    /// Games that reached `max_plies`.
    pub max_plies: MaxPliesPolicy,
    /// Games lost on time or by an illegal action.
    pub forfeits: Inclusion,
    /// Games lost by a crash, a protocol violation, or a hanging engine.
    pub engine_failures: Inclusion,
}

impl Default for StatisticsConfig {
    fn default() -> Self {
        Self {
            bootstrap_samples: 10_000,
            max_plies: MaxPliesPolicy::Exclude,
            forfeits: Inclusion::Include,
            engine_failures: Inclusion::Exclude,
        }
    }
}

/// How games that were cut off are scored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MaxPliesPolicy {
    /// As half a point each, a guess about games whose result is unknown. They
    /// are still reported separately.
    Draw,
    /// Not at all, the default. Their opening pairs leave the paired statistics.
    Exclude,
}

/// Whether a class of games counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Inclusion {
    /// Count the games as wins and losses.
    Include,
    /// Leave the games out.
    Exclude,
}

/// A sequential probability ratio test. The number of pairs of the tournament
/// is the maximum sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SprtConfig {
    /// The logistic Elo difference of the null hypothesis, first engine minus
    /// second.
    pub elo0: f64,
    /// The logistic Elo difference of the alternative hypothesis.
    pub elo1: f64,
    /// The probability of accepting `elo1` although `elo0` is true.
    #[serde(default = "five_percent")]
    pub alpha: f64,
    /// The probability of accepting `elo0` although `elo1` is true.
    #[serde(default = "five_percent")]
    pub beta: f64,
    /// Permits openings to repeat, which breaks the assumption that pairs are
    /// independent.
    #[serde(default)]
    pub allow_repeated_openings: bool,
}

const fn five_percent() -> f64 {
    0.05
}

/// Why an experiment cannot be used. Lists every problem that was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigError {
    /// One message per problem.
    pub problems: Vec<String>,
}

impl ConfigError {
    fn single(problem: impl fmt::Display) -> Self {
        Self {
            problems: vec![problem.to_string()],
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid experiment")?;
        for problem in &self.problems {
            write!(f, "\n  - {problem}")?;
        }
        Ok(())
    }
}

impl std::error::Error for ConfigError {}

impl From<SuiteError> for ConfigError {
    fn from(error: SuiteError) -> Self {
        Self {
            problems: error.problems,
        }
    }
}

/// A validated experiment, ready to be scheduled.
#[derive(Clone, Debug)]
pub struct Experiment {
    /// The configuration with all defaults filled in and absolute paths.
    pub config: ExperimentConfig,
    /// The openings to choose from.
    pub suite: OpeningSuite,
    /// Things that are allowed but may surprise.
    pub warnings: Vec<String>,
}

impl Experiment {
    /// Reads and validates an experiment file with its opening suite.
    ///
    /// Relative paths in the file refer to the directory that contains it.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| ConfigError::single(format!("{}: {error}", path.display())))?;
        let base = path.parent().unwrap_or(Path::new(""));
        Self::parse(&text, base)
    }

    /// Like [`load`](Self::load), for text that belongs to a directory.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn parse(text: &str, base: &Path) -> Result<Self, ConfigError> {
        let base = std::path::absolute(base).map_err(ConfigError::single)?;
        let mut config: ExperimentConfig = toml::from_str(text).map_err(ConfigError::single)?;
        if config.schema_version != SCHEMA_VERSION {
            return Err(ConfigError::single(format!(
                "schema_version {} is not supported, only {SCHEMA_VERSION}",
                config.schema_version
            )));
        }
        config.for_each_path(|path| normalize(&base.join(path)));
        config.fill_in_defaults();
        let mut problems = config.problems();
        let suite = match &config.openings.path {
            Some(path) => OpeningSuite::load(path),
            None => Ok(OpeningSuite::initial_position()),
        };
        let suite = match suite {
            Ok(suite) => suite,
            Err(error) => {
                problems.extend(error.problems);
                return Err(ConfigError { problems });
            }
        };
        problems.extend(config.problems_with(&suite));
        if !problems.is_empty() {
            return Err(ConfigError { problems });
        }
        let warnings = config.warnings(&suite);
        Ok(Self {
            config,
            suite,
            warnings,
        })
    }
}

impl ExperimentConfig {
    /// Returns whether every opening is played with both colors.
    pub fn is_paired(&self) -> bool {
        self.openings
            .paired
            .unwrap_or(self.tournament.format != Format::SelfPlay)
    }

    /// Returns the budget of a participant.
    pub fn limits_of(&self, engine: &EngineConfig) -> LimitConfig {
        engine.own_limits().unwrap_or(self.limits)
    }

    /// Returns whether the budget of any participant is a time.
    pub fn is_timed(&self) -> bool {
        self.engines
            .iter()
            .any(|engine| self.limits_of(engine).is_timed())
    }

    /// Returns the number of openings each pairing uses.
    pub fn openings_per_pairing(&self) -> usize {
        let count = if self.is_paired() {
            self.tournament.pairs
        } else {
            self.tournament.games
        };
        count.unwrap_or(0) as usize * self.tournament.rounds as usize
    }

    /// Returns the index of the engine that a comparison is made with.
    pub fn baseline_index(&self) -> usize {
        self.tournament
            .baseline
            .as_ref()
            .and_then(|name| self.engines.iter().position(|engine| engine.name() == name))
            .unwrap_or(0)
    }

    /// Returns the timeout for a search that has no time budget.
    pub fn search_timeout(&self) -> Duration {
        Duration::from_millis(self.process.search_timeout_ms)
    }

    /// Writes the configuration as TOML for a file in `directory`. Paths below
    /// a common root become relative to it, so that the file does not depend on
    /// where the project is stored.
    ///
    /// # Panics
    ///
    /// Never, since every configuration can be represented.
    pub fn to_toml(&self, directory: &Path) -> String {
        let mut config = self.clone();
        config.for_each_path(|path| relative_to(path, directory));
        toml::to_string(&config).expect("the format can represent every configuration")
    }

    /// Returns the configuration without what must not affect its identity:
    /// the worker count, and paths, whose contents are identified separately.
    pub(crate) fn definition(&self) -> Self {
        let mut config = self.clone();
        config.tournament.concurrency = 1;
        config.for_each_path(|path| path.file_name().map_or_else(PathBuf::new, PathBuf::from));
        for engine in &mut config.engines {
            if let EngineConfig::Uci(engine) = engine {
                engine.working_dir = None;
            }
        }
        config
    }

    fn for_each_path(&mut self, change: impl Fn(&Path) -> PathBuf) {
        if let Some(path) = &mut self.openings.path {
            *path = change(path);
        }
        for engine in &mut self.engines {
            if let EngineConfig::Uci(engine) = engine {
                engine.command = change(&engine.command);
                if let Some(path) = &mut engine.working_dir {
                    *path = change(path);
                }
                for path in &mut engine.fingerprint_files {
                    *path = change(path);
                }
            }
        }
    }

    fn fill_in_defaults(&mut self) {
        self.openings.paired = Some(self.is_paired());
        if self.tournament.format == Format::Comparison
            && self.tournament.baseline.is_none()
            && let Some(first) = self.engines.first()
        {
            self.tournament.baseline = Some(first.name().to_owned());
        }
        for engine in &mut self.engines {
            // An invalid configuration is reported by validation.
            if let EngineConfig::Native(native) = engine
                && let Ok(config) = native.search_config()
            {
                native.search = config
                    .to_string()
                    .split(' ')
                    .filter_map(|setting| setting.split_once('='))
                    .filter(|(key, _)| *key != "hash_mib")
                    .map(|(key, value)| (key.to_owned(), parse_value(value)))
                    .collect();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rinchess_search::SearchConfig;

    const BASE: &str = r#"
        schema_version = 1
        name = "test"
        seed = 7
        [tournament]
        format = "match"
        pairs = 1
        [limits]
        type = "nodes"
        nodes = 1000
        [[engines]]
        name = "A"
        type = "native"
        [[engines]]
        name = "B"
        type = "native"
        evaluator = "material"
        search = { quiescence = false }
    "#;

    fn parse(text: &str) -> Result<Experiment, ConfigError> {
        Experiment::parse(text, Path::new("/project/experiments"))
    }

    /// Returns the problems after replacing text in a valid configuration.
    fn problems(changes: &[(&str, &str)]) -> String {
        let mut text = BASE.to_owned();
        for (from, to) in changes {
            assert!(text.contains(from), "{from}");
            text = text.replacen(from, to, 1);
        }
        parse(&text).map_or_else(|error| error.to_string(), |_| String::new())
    }

    #[test]
    fn defaults_are_filled_in() {
        let config = parse(BASE).unwrap().config;
        assert_eq!(config.openings.paired, Some(true));
        assert_eq!(config.tournament.concurrency, 1);
        let EngineConfig::Native(engine) = &config.engines[1] else {
            panic!()
        };
        assert_eq!(engine.search["quiescence"], OptionValue::Bool(false));
        assert_eq!(engine.search["alpha_beta"], OptionValue::Bool(true));
        assert_eq!(
            engine.search["tt_score_reuse"].to_string(),
            "at-least-depth"
        );
        assert_eq!(engine.search.len(), SearchConfig::KEYS.len() - 1);
    }

    #[test]
    fn resolved_configurations_can_be_read_again() {
        let config = parse(BASE).unwrap().config;
        let directory = Path::new("/project/results/x");
        let again = Experiment::parse(&config.to_toml(directory), directory).unwrap();
        assert_eq!(again.config, config);
    }

    #[test]
    fn paths_are_relative_to_the_file_and_stay_portable() {
        let path = normalize(Path::new("/project/experiments/configs/../openings/a.toml"));
        assert_eq!(path, Path::new("/project/experiments/openings/a.toml"));
        let relative = relative_to(&path, Path::new("/project/results/x"));
        assert_eq!(relative, Path::new("../../experiments/openings/a.toml"));
    }

    #[test]
    fn identity_ignores_workers_but_not_seeds() {
        let config = parse(BASE).unwrap().config;
        let mut other = config.clone();
        other.tournament.concurrency = 4;
        assert_eq!(config.definition(), other.definition());
        other.seed += 1;
        assert_ne!(config.definition(), other.definition());
    }

    #[test]
    fn contradictions_are_rejected() {
        assert_eq!(problems(&[]), "");
        for (from, to, expected) in [
            (
                "schema_version = 1",
                "schema_version = 2",
                "schema_version 2",
            ),
            ("name = \"test\"", "name = \"a/b\"", "may only contain"),
            ("pairs = 1", "games = 1", "tournament.pairs must be given"),
            ("pairs = 1", "pairs = 1\ngames = 2", "contradicts paired"),
            ("pairs = 1", "pairs = 0", "positive"),
            ("pairs = 1", "pairs = 2", "suite has only 1"),
            (
                "pairs = 1",
                "pairs = 1\nthreads = 2",
                "unknown field `threads`",
            ),
            ("\"match\"", "\"self-play\"", "exactly 1 engine"),
            (
                "pairs = 1",
                "pairs = 1\nbaseline = \"A\"",
                "only meaningful in a comparison",
            ),
            ("nodes = 1000", "nodes = 0", "nodes must be positive"),
            (
                "nodes = 1000",
                "nodes = 10\ndepth = 3",
                "unknown field `depth`",
            ),
            ("name = \"B\"", "name = \"A\"", "not unique"),
            ("name = \"B\"", "name = \"B|\"", "printable ASCII"),
            ("\"material\"", "\"neural\"", "unknown evaluator"),
            ("quiescence = false", "alpha_beta = false", "alpha_beta"),
            ("quiescence = false", "hash_mib = 1", "next to the preset"),
            ("quiescence = false", "magic = 1", "magic"),
            (
                "quiescence = false",
                "iterative_deepening = false, order_pv = false",
                "only depth",
            ),
            (
                "evaluator = \"material\"",
                "preset = \"best\"",
                "unknown preset",
            ),
        ] {
            let found = problems(&[(from, to)]);
            assert!(
                found.contains(expected),
                "{to}: expected {expected:?} in {found:?}"
            );
        }
    }

    #[test]
    fn all_problems_are_listed() {
        let found = problems(&[
            ("nodes = 1000", "nodes = 0"),
            ("\"material\"", "\"neural\""),
        ]);
        assert_eq!(found.matches("\n  - ").count(), 2, "{found}");
    }

    #[test]
    fn uci_engines_are_checked() {
        let uci = |extra: &str| {
            problems(&[
                ("type = \"native\"", &format!("type = \"uci\"\n{extra}")),
                ("pairs = 1", "pairs = 1\ndraw_policy = \"strict\""),
            ])
        };
        let found =
            uci("command = \"missing\"\noptions = { Hash = 1 }\noptional_options = { hash = 2 }");
        assert!(
            found.contains("/project/experiments/missing is not a file"),
            "{found}"
        );
        assert!(found.contains("cannot express draw claims"), "{found}");
        assert!(found.contains("\"hash\" is given twice"), "{found}");
        assert!(uci("").contains("missing field `command`"));
    }

    #[test]
    fn options_keep_their_order() {
        let text =
            "name = \"E\"\ncommand = \"e\"\noptions = { Zeta = 1, Alpha = true, Mid = \"x y\" }";
        let config: UciConfig = toml::from_str(text).unwrap();
        let again: UciConfig = toml::from_str(&toml::to_string(&config).unwrap()).unwrap();
        assert_eq!(config, again);
        let names: Vec<_> = config
            .options
            .0
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, ["Zeta", "Alpha", "Mid"]);
    }

    #[test]
    fn sprt_is_checked() {
        let sprt = |text: &str| problems(&[("[limits]", &format!("[sprt]\n{text}\n[limits]"))]);
        assert_eq!(sprt("elo0 = 0\nelo1 = 10"), "");
        assert!(sprt("elo0 = 5\nelo1 = 5").contains("elo0 < elo1"));
        assert!(sprt("elo0 = 0\nelo1 = 5\nalpha = 0.5").contains("alpha"));
        let repeated = problems(&[(
            "[limits]",
            "[sprt]\nelo0 = 0\nelo1 = 5\n[openings]\nreplacement = true\n[limits]",
        )]);
        assert!(repeated.contains("independent pairs"), "{repeated}");
    }

    #[test]
    fn surprising_settings_cause_warnings() {
        let text = BASE
            .replacen(
                "pairs = 1",
                "pairs = 9\nconcurrency = 2\n[openings]\nreplacement = true",
                1,
            )
            .replacen(
                "evaluator =",
                "limits = { type = \"nodes\", nodes = 5 }\nevaluator =",
                1,
            );
        let warnings = parse(&text).unwrap().warnings.join("\n");
        assert!(warnings.contains("asymmetric"), "{warnings}");
        assert!(warnings.contains("identical games"), "{warnings}");
        let timed = BASE
            .replacen("pairs = 1", "pairs = 1\nconcurrency = 2", 1)
            .replacen(
                "type = \"nodes\"\n        nodes = 1000",
                "type = \"clock\"\ninitial_time_ms = 1000",
                1,
            );
        assert!(parse(&timed).unwrap().warnings[0].contains("contention"));
    }
}
