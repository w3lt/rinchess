//! The experiment configuration: its format, defaults, and validation.
//!
//! The same types describe a hand-written file and the resolved copy stored
//! with the results. Resolving fills in every default, so the copy is complete,
//! and it can be read again by the same code.

use crate::openings::{OpeningSuite, SuiteError};
use rinchess_search::{Preset, SearchConfig, StandardEvaluator};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};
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

    fn problems(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let mut require = |condition: bool, message: &dyn Fn() -> String| {
            if !condition {
                problems.push(message());
            }
        };
        let tournament = &self.tournament;
        require(is_name(&self.name), &|| {
            format!(
                "name {:?} may only contain letters, digits, '-', '_', and '.'",
                self.name
            )
        });
        require(i64::try_from(self.seed).is_ok(), &|| {
            "seed is too large".to_owned()
        });

        let engines = self.engines.len();
        match tournament.format {
            Format::Match => require(engines == 2, &|| {
                format!("a match needs exactly 2 engines, not {engines}")
            }),
            Format::SelfPlay => require(engines == 1, &|| {
                format!("self-play needs exactly 1 engine, not {engines}")
            }),
            Format::RoundRobin | Format::Comparison => require(engines >= 2, &|| {
                format!("this format needs at least 2 engines, not {engines}")
            }),
        }
        if self.is_paired() {
            require(tournament.format != Format::SelfPlay, &|| {
                "self-play cannot be paired, since both players are the same".to_owned()
            });
            require(tournament.pairs.is_some_and(|n| n > 0), &|| {
                "tournament.pairs must be given and positive".to_owned()
            });
            require(tournament.games.is_none(), &|| {
                "tournament.games contradicts paired openings; use pairs".to_owned()
            });
        } else {
            require(tournament.games.is_some_and(|n| n > 0), &|| {
                "tournament.games must be given and positive if openings are not paired".to_owned()
            });
            require(tournament.pairs.is_none(), &|| {
                "tournament.pairs contradicts openings that are not paired; use games".to_owned()
            });
        }
        require(tournament.rounds > 0, &|| {
            "tournament.rounds must be positive".to_owned()
        });
        require((1..=1024).contains(&tournament.concurrency), &|| {
            "tournament.concurrency must be between 1 and 1024".to_owned()
        });
        require(tournament.max_plies != Some(0), &|| {
            "tournament.max_plies must be positive".to_owned()
        });
        if let Some(baseline) = &tournament.baseline {
            require(tournament.format == Format::Comparison, &|| {
                "tournament.baseline is only meaningful in a comparison".to_owned()
            });
            require(self.engines.iter().any(|e| e.name() == baseline), &|| {
                format!("tournament.baseline {baseline:?} is not an engine")
            });
        }
        for (name, value) in [
            ("startup_timeout_ms", self.process.startup_timeout_ms),
            ("ready_timeout_ms", self.process.ready_timeout_ms),
            ("search_timeout_ms", self.process.search_timeout_ms),
            ("stop_timeout_ms", self.process.stop_timeout_ms),
        ] {
            require(value > 0, &|| format!("process.{name} must be positive"));
        }
        require(
            (1_000..=1_000_000).contains(&self.statistics.bootstrap_samples),
            &|| "statistics.bootstrap_samples must be between 1000 and 1000000".to_owned(),
        );
        problems.extend(limit_problem("limits", self.limits));
        problems.extend(self.sprt_problems());

        for (index, engine) in self.engines.iter().enumerate() {
            let name = engine.name();
            if !is_label(name) {
                problems.push(format!(
                    "engine name {name:?} must be printable ASCII without quotes or backslashes"
                ));
            }
            if self.engines[..index]
                .iter()
                .any(|other| other.name() == name)
            {
                problems.push(format!("engine name {name:?} is not unique"));
            }
            if let Some(limits) = engine.own_limits() {
                problems.extend(limit_problem(&format!("engine {name}: limits"), limits));
            }
            problems.extend(
                self.engine_problems(engine)
                    .into_iter()
                    .map(|problem| format!("engine {name}: {problem}")),
            );
        }
        problems
    }

    fn engine_problems(&self, engine: &EngineConfig) -> Vec<String> {
        let mut problems = Vec::new();
        match engine {
            EngineConfig::Native(native) => {
                match native.search_config() {
                    Ok(config) => {
                        let has_depth = matches!(self.limits_of(engine), LimitConfig::Depth { .. });
                        if !config.iterative_deepening && !has_depth {
                            problems.push(
                                "without iterative_deepening, a search has no result until it is \
                                 finished, so only depth limits are possible"
                                    .to_owned(),
                            );
                        }
                    }
                    Err(error) => problems.push(error),
                }
                problems.extend(native.standard_evaluator().err());
            }
            EngineConfig::Uci(uci) => {
                if self.tournament.draw_policy == DrawPolicy::Strict {
                    problems.push(
                        "UCI cannot express draw claims, so draw_policy must be auto-claim"
                            .to_owned(),
                    );
                }
                for path in std::iter::once(&uci.command).chain(&uci.fingerprint_files) {
                    if !path.is_file() {
                        problems.push(format!("{} is not a file", path.display()));
                    }
                }
                if let Some(path) = &uci.working_dir
                    && !path.is_dir()
                {
                    problems.push(format!("{} is not a directory", path.display()));
                }
                for (name, value) in uci.options.0.iter().chain(&uci.optional_options.0) {
                    if name.contains(['\n', '\r']) || value.to_string().contains(['\n', '\r']) {
                        problems.push(format!("option {name:?} contains a line break"));
                    }
                }
                let mut names: Vec<_> = uci
                    .options
                    .0
                    .iter()
                    .chain(&uci.optional_options.0)
                    .map(|(name, _)| name.to_ascii_lowercase())
                    .collect();
                names.sort_unstable();
                if let Some(twice) = names.windows(2).find(|pair| pair[0] == pair[1]) {
                    problems.push(format!("option {:?} is given twice", twice[0]));
                }
            }
            EngineConfig::Random(_) => {}
        }
        problems
    }

    fn sprt_problems(&self) -> Vec<String> {
        let Some(sprt) = self.sprt else {
            return Vec::new();
        };
        let mut problems = Vec::new();
        if self.tournament.format != Format::Match || !self.is_paired() {
            problems.push("sprt needs the format match and paired openings".to_owned());
        }
        let is_elo = |elo: f64| elo.is_finite() && elo.abs() <= 1_000.0;
        if !(is_elo(sprt.elo0) && is_elo(sprt.elo1) && sprt.elo0 < sprt.elo1) {
            problems.push("sprt needs elo0 < elo1, both within ±1000".to_owned());
        }
        let is_risk = |p: f64| p > 0.0 && p < 0.5;
        if !(is_risk(sprt.alpha) && is_risk(sprt.beta)) {
            problems.push("sprt.alpha and sprt.beta must be between 0 and 0.5".to_owned());
        }
        if self.openings.replacement && !sprt.allow_repeated_openings {
            problems.push(
                "sprt assumes independent pairs, which repeated openings violate; use \
                 replacement = false or set sprt.allow_repeated_openings"
                    .to_owned(),
            );
        }
        problems
    }

    fn problems_with(&self, suite: &OpeningSuite) -> Vec<String> {
        let mut problems = Vec::new();
        let needed = self.openings_per_pairing();
        let available = suite.openings.len();
        if !self.openings.replacement && needed > available {
            problems.push(format!(
                "each pairing needs {needed} openings, but the suite has only {available}; reduce \
                 the number of games or set openings.replacement = true"
            ));
        }
        if self.tournament.draw_policy == DrawPolicy::AutoClaim {
            for opening in &suite.openings {
                if opening.is_claimable_draw() {
                    problems.push(format!(
                        "opening {:?} would be claimed as a draw before the first move",
                        opening.id
                    ));
                }
            }
        }
        problems
    }

    fn warnings(&self, suite: &OpeningSuite) -> Vec<String> {
        let mut warnings = suite.warnings.clone();
        for engine in &self.engines {
            if let Some(limits) = engine.own_limits()
                && limits != self.limits
            {
                warnings.push(format!(
                    "asymmetric budgets: {} plays with {limits} instead of {}",
                    engine.name(),
                    self.limits
                ));
            }
            if let (EngineConfig::Uci(_), None) = (engine, engine.threads()) {
                warnings.push(format!(
                    "{} has no Threads option set, so its CPU use is unknown",
                    engine.name()
                ));
            }
        }
        let has_random = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Random(_)));
        let is_timed = self.engines.iter().any(|e| self.limits_of(e).is_timed());
        if self.openings.replacement && !has_random && !is_timed {
            warnings.push(
                "openings may repeat, and deterministic engines then play identical games, which \
                 add no information"
                    .to_owned(),
            );
        }
        if is_timed && self.tournament.concurrency > 1 {
            warnings.push(
                "timed budgets with several workers: contention affects playing strength; use \
                 concurrency = 1 for strict comparisons"
                    .to_owned(),
            );
        }
        let has_native = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Native(_)));
        let has_uci = self
            .engines
            .iter()
            .any(|e| matches!(e, EngineConfig::Uci(_)));
        if matches!(self.limits, LimitConfig::Nodes { .. }) && has_uci {
            warnings.push(format!(
                "node counts of independent engines are not comparable{}",
                if has_native {
                    ", unless the UCI engine is RinChess itself"
                } else {
                    ""
                }
            ));
        }
        warnings
    }
}

fn limit_problem(place: &str, limits: LimitConfig) -> Option<String> {
    // A day per move or game is far beyond any sensible budget, and keeps all
    // time arithmetic away from overflow.
    const DAY_MS: u64 = 86_400_000;
    let problem = match limits {
        LimitConfig::Depth { depth } => {
            (!(1..=128).contains(&depth)).then_some("depth must be between 1 and 128")
        }
        LimitConfig::Nodes { nodes } => {
            (nodes == 0 || i64::try_from(nodes).is_err()).then_some("nodes must be positive")
        }
        LimitConfig::Movetime { movetime_ms } => (!(1..=DAY_MS).contains(&movetime_ms))
            .then_some("movetime_ms must be positive and at most a day"),
        LimitConfig::Clock {
            initial_time_ms,
            increment_ms,
        } => (!(1..=DAY_MS).contains(&initial_time_ms) || increment_ms > DAY_MS)
            .then_some("initial_time_ms must be positive, and no time longer than a day"),
    };
    problem.map(|problem| format!("{place}: {problem}"))
}

/// Chooses the TOML type that a hand-written file would use.
fn parse_value(text: &str) -> OptionValue {
    if let Ok(value) = text.parse() {
        OptionValue::Bool(value)
    } else if let Ok(value) = text.parse() {
        OptionValue::Integer(value)
    } else {
        OptionValue::Text(text.to_owned())
    }
}

/// Returns whether a text is usable as a file name on every system.
pub(crate) fn is_name(text: &str) -> bool {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    (1..=100).contains(&text.len()) && text.chars().all(allowed) && !text.starts_with('.')
}

/// Returns whether a text can appear in tables and PGN tags without escaping.
pub(crate) fn is_label(text: &str) -> bool {
    let allowed = |c: char| (c.is_ascii_graphic() || c == ' ') && !matches!(c, '"' | '\\' | '|');
    (1..=100).contains(&text.len()) && text.trim() == text && text.chars().all(allowed)
}

/// Removes `.` and `..` without consulting the file system, so that symbolic
/// links keep their names.
fn normalize(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                result.pop();
            }
            other => result.push(other),
        }
    }
    result
}

/// Expresses an absolute path relative to an absolute directory.
fn relative_to(path: &Path, directory: &Path) -> PathBuf {
    let directory = normalize(directory);
    let common = path
        .components()
        .zip(directory.components())
        .take_while(|(a, b)| a == b)
        .count();
    let up = directory.components().count() - common;
    std::iter::repeat_n(Component::ParentDir, up)
        .chain(path.components().skip(common))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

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
