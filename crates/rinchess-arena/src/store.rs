//! Durable storage of experiments.
//!
//! `games.jsonl` is the authoritative result: one line per completed game, only
//! ever appended to, and written to disk before the next game counts. Every
//! other result file can be regenerated from it.
//!
//! ```text
//! manifest.json     what was run, where, and with which engines
//! config.toml       the resolved configuration
//! schedule.json     all planned games
//! games.jsonl       completed games
//! failures.jsonl    games that could not be held, for information
//! logs/             conversations with engines that failed
//! games.pgn, games.csv, summary.json, summary.csv, report.md    derived
//! ```

use crate::agents::EngineIdentity;
use crate::config::{Experiment, ExperimentConfig};
use crate::controller::VoidGame;
use crate::digest::sha256_hex;
use crate::environment::{Environment, utc_now};
use crate::record::{GameRecord, RECORD_SCHEMA_VERSION};
use crate::schedule::Schedule;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// The version of the directory layout.
pub const STORE_SCHEMA_VERSION: u32 = 1;

const MANIFEST: &str = "manifest.json";
const CONFIG: &str = "config.toml";
const SCHEDULE: &str = "schedule.json";
const GAMES: &str = "games.jsonl";
const FAILURES: &str = "failures.jsonl";
const LOGS: &str = "logs";
const LOCK: &str = ".lock";

/// Why stored results cannot be used.
#[derive(Debug)]
pub enum StoreError {
    /// A file operation failed.
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The cause.
        error: io::Error,
    },
    /// The stored data is damaged or contradictory.
    Corrupt {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        problem: String,
    },
    /// The experiment differs from the stored one.
    Incompatible(Vec<String>),
    /// Another process is using the directory.
    Locked(PathBuf),
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Corrupt { path, problem } => write!(f, "{}: {problem}", path.display()),
            Self::Incompatible(problems) => {
                f.write_str("the experiment differs from the stored one, so results would mix")?;
                for problem in problems {
                    write!(f, "\n  - {problem}")?;
                }
                Ok(())
            }
            Self::Locked(path) => {
                write!(f, "{} is in use by another process", path.display())
            }
        }
    }
}

impl std::error::Error for StoreError {}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> StoreError + '_ {
    move |error| StoreError::Io {
        path: path.to_owned(),
        error,
    }
}

/// The description of an experiment. Written once, apart from the sessions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    /// The version of the directory layout.
    pub store_schema_version: u32,
    /// The version of the records in `games.jsonl`.
    pub record_schema_version: u32,
    /// The version of `config.toml`.
    pub config_schema_version: u32,
    /// The name of the directory.
    pub experiment_id: String,
    /// When the experiment was created, in UTC.
    pub created_at: String,
    /// The random seed.
    pub seed: u64,
    /// The checksum of everything in the configuration that affects results.
    /// Neither paths nor the number of workers do.
    pub definition_sha256: String,
    /// The name of the opening suite.
    pub opening_suite: String,
    /// The checksum of the opening suite.
    pub opening_suite_sha256: String,
    /// The checksum of `schedule.json`.
    pub schedule_sha256: String,
    /// The number of planned games.
    pub scheduled_games: usize,
    /// The participants, in the order of the configuration.
    pub engines: Vec<EngineIdentity>,
    /// Every period of play.
    pub sessions: Vec<Session>,
}

/// A period of play, from starting or resuming to ending or interrupting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Session {
    /// When it started, in UTC.
    pub started_at: String,
    /// The number of workers.
    pub workers: usize,
    /// The machine and software.
    pub environment: Environment,
}

impl Session {
    /// Describes a session that starts now.
    pub fn now(workers: usize) -> Self {
        Self {
            started_at: utc_now(),
            workers,
            environment: Environment::collect(),
        }
    }
}

/// An experiment directory.
#[derive(Debug)]
pub struct Store {
    directory: PathBuf,
    manifest: Manifest,
    schedule: Schedule,
    /// The position of each game in the schedule.
    index: HashMap<String, usize>,
    /// Which games are complete, in the order of the schedule.
    completed: Vec<bool>,
}

impl Store {
    /// Creates the directory of a new experiment.
    ///
    /// # Errors
    ///
    /// Fails if the directory exists or cannot be written.
    pub fn create(
        directory: &Path,
        experiment: &Experiment,
        schedule: &Schedule,
        engines: &[EngineIdentity],
    ) -> Result<Self, StoreError> {
        let directory = std::path::absolute(directory).map_err(io_error(directory))?;
        if let Some(parent) = directory.parent() {
            fs::create_dir_all(parent).map_err(io_error(parent))?;
        }
        // Fails if it exists, so nothing is ever overwritten.
        fs::create_dir(&directory).map_err(io_error(&directory))?;
        let logs = directory.join(LOGS);
        fs::create_dir(&logs).map_err(io_error(&logs))?;
        let experiment_id = directory
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let manifest = Manifest {
            store_schema_version: STORE_SCHEMA_VERSION,
            record_schema_version: RECORD_SCHEMA_VERSION,
            config_schema_version: experiment.config.schema_version,
            experiment_id,
            created_at: utc_now(),
            seed: experiment.config.seed,
            definition_sha256: definition_sha256(&experiment.config),
            opening_suite: experiment.suite.name.clone(),
            opening_suite_sha256: experiment.suite.sha256.clone(),
            schedule_sha256: schedule.sha256(),
            scheduled_games: schedule.games.len(),
            engines: engines.to_vec(),
            sessions: Vec::new(),
        };
        write_atomically(
            &directory.join(CONFIG),
            &experiment.config.to_toml(&directory),
        )?;
        write_atomically(&directory.join(SCHEDULE), &schedule.to_json())?;
        let games = directory.join(GAMES);
        File::create_new(&games)
            .and_then(|file| file.sync_all())
            .map_err(io_error(&games))?;
        let store = Self::assemble(directory, manifest, schedule.clone());
        // Last, so that a directory with a manifest is complete.
        store.save_manifest()?;
        Ok(store)
    }

    fn assemble(directory: PathBuf, manifest: Manifest, schedule: Schedule) -> Self {
        let index = schedule
            .games
            .iter()
            .enumerate()
            .map(|(i, game)| (game.id.clone(), i))
            .collect();
        let completed = vec![false; schedule.games.len()];
        Self {
            directory,
            manifest,
            schedule,
            index,
            completed,
        }
    }

    /// Opens an experiment and verifies all its files and records.
    ///
    /// # Errors
    ///
    /// Fails if anything is missing, damaged, or contradictory. A last line of
    /// `games.jsonl` that was not written completely is no error.
    pub fn open(directory: &Path) -> Result<Self, StoreError> {
        let directory = std::path::absolute(directory).map_err(io_error(directory))?;
        let read = |name: &str| {
            let path = directory.join(name);
            fs::read_to_string(&path).map_err(io_error(&path))
        };
        let corrupt = |name: &str, problem: String| StoreError::Corrupt {
            path: directory.join(name),
            problem,
        };
        let manifest: Manifest = serde_json::from_str(&read(MANIFEST)?)
            .map_err(|error| corrupt(MANIFEST, error.to_string()))?;
        for (found, supported) in [
            (manifest.store_schema_version, STORE_SCHEMA_VERSION),
            (manifest.record_schema_version, RECORD_SCHEMA_VERSION),
        ] {
            if found != supported {
                return Err(corrupt(
                    MANIFEST,
                    format!("version {found} is not {supported}"),
                ));
            }
        }
        let text = read(SCHEDULE)?;
        if sha256_hex(text.as_bytes()) != manifest.schedule_sha256 {
            return Err(corrupt(SCHEDULE, "the file was modified".to_owned()));
        }
        let schedule: Schedule =
            serde_json::from_str(&text).map_err(|error| corrupt(SCHEDULE, error.to_string()))?;
        let mut store = Self::assemble(directory, manifest, schedule);
        let mut completed = vec![false; store.schedule.games.len()];
        store.for_each_game(|index, _| completed[index] = true)?;
        store.completed = completed;
        Ok(store)
    }

    /// Reads the resolved configuration and its opening suite.
    ///
    /// # Errors
    ///
    /// Fails if the configuration or a file it refers to is not usable.
    pub fn experiment(&self) -> Result<Experiment, crate::config::ConfigError> {
        Experiment::load(&self.directory.join(CONFIG))
    }

    /// Reads the resolved configuration alone. Unlike
    /// [`experiment`](Self::experiment), this does not need the engines or the
    /// opening suite, so results can be evaluated on any machine.
    ///
    /// # Errors
    ///
    /// Fails if the file was modified.
    pub fn config(&self) -> Result<ExperimentConfig, StoreError> {
        let path = self.directory.join(CONFIG);
        let text = fs::read_to_string(&path).map_err(io_error(&path))?;
        let corrupt = |problem: String| StoreError::Corrupt {
            path: path.clone(),
            problem,
        };
        let config = toml::from_str(&text).map_err(|error| corrupt(error.to_string()))?;
        if definition_sha256(&config) != self.manifest.definition_sha256 {
            return Err(corrupt("the file was modified".to_owned()));
        }
        Ok(config)
    }

    /// Verifies that an experiment is still the one that was started.
    ///
    /// # Errors
    ///
    /// Lists every difference that would affect results.
    pub fn check_compatible(
        &self,
        experiment: &Experiment,
        schedule: &Schedule,
        engines: &[EngineIdentity],
    ) -> Result<(), StoreError> {
        let mut problems = Vec::new();
        if definition_sha256(&experiment.config) != self.manifest.definition_sha256 {
            problems.push("the configuration was modified".to_owned());
        }
        if experiment.suite.sha256 != self.manifest.opening_suite_sha256 {
            problems.push("the opening suite was modified".to_owned());
        }
        if engines.len() != self.manifest.engines.len() {
            problems.push("the number of engines changed".to_owned());
        }
        for (now, then) in engines.iter().zip(&self.manifest.engines) {
            if now.binary_sha256 != then.binary_sha256 {
                let binary = if now.kind == "uci" {
                    "executable"
                } else {
                    "arena executable"
                };
                problems.push(format!("the {binary} of engine {} changed", now.name));
            } else if now.fingerprint != then.fingerprint {
                problems.push(format!("the identity of engine {} changed", now.name));
            }
        }
        if problems.is_empty() && schedule.sha256() != self.manifest.schedule_sha256 {
            problems.push("the same configuration now gives another schedule".to_owned());
        }
        if problems.is_empty() {
            Ok(())
        } else {
            Err(StoreError::Incompatible(problems))
        }
    }

    /// Returns the directory as an absolute path.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Returns the description of the experiment.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// Returns the planned games.
    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// Returns which games are complete, in the order of the schedule.
    pub fn completed(&self) -> &[bool] {
        &self.completed
    }

    /// Calls `handle` with the schedule index and the record of every completed
    /// game, in the order they were completed. Only one record is in memory at a
    /// time.
    ///
    /// # Errors
    ///
    /// Fails if a record is damaged, contradicts the schedule or the rules of
    /// chess, or appears twice.
    pub fn for_each_game(
        &self,
        mut handle: impl FnMut(usize, GameRecord),
    ) -> Result<(), StoreError> {
        let path = self.directory.join(GAMES);
        let file = File::open(&path).map_err(io_error(&path))?;
        let mut reader = BufReader::new(file);
        let mut seen = vec![false; self.schedule.games.len()];
        let mut line = Vec::new();
        for number in 1.. {
            line.clear();
            reader
                .read_until(b'\n', &mut line)
                .map_err(io_error(&path))?;
            if line.pop() != Some(b'\n') {
                // The end, or a write that was interrupted.
                break;
            }
            let (index, record) = self.decode(&line).map_err(|problem| StoreError::Corrupt {
                path: path.clone(),
                problem: format!("line {number}: {problem}"),
            })?;
            if std::mem::replace(&mut seen[index], true) {
                return Err(StoreError::Corrupt {
                    path,
                    problem: format!("line {number}: game {} appears twice", record.game_id),
                });
            }
            handle(index, record);
        }
        Ok(())
    }

    fn decode(&self, line: &[u8]) -> Result<(usize, GameRecord), String> {
        let line = std::str::from_utf8(line).map_err(|error| error.to_string())?;
        let record: GameRecord = open_seal(line)?;
        let index = *self
            .index
            .get(&record.game_id)
            .ok_or_else(|| format!("game {:?} is not in the schedule", record.game_id))?;
        self.check(index, &record)
            .map_err(|problem| format!("{}: {problem}", record.game_id))?;
        Ok((index, record))
    }

    /// Verifies that a record belongs to its place in the schedule and that the
    /// game is possible.
    fn check(&self, index: usize, record: &GameRecord) -> Result<(), String> {
        let planned = &self.schedule.games[index];
        let opening = self
            .schedule
            .opening(&planned.opening_id)
            .ok_or("unknown opening")?;
        let fingerprint = |name: &str| {
            let engine = self
                .manifest
                .engines
                .iter()
                .find(|engine| engine.name == name);
            engine.map(|engine| engine.fingerprint.as_str())
        };
        let agrees = record.experiment_id == self.manifest.experiment_id
            && record.pair_id == planned.pair_id
            && record.round == planned.round
            && record.opening_id == planned.opening_id
            && record.initial_fen == opening.initial_fen()
            && record
                .opening_moves
                .split_whitespace()
                .eq(opening.moves.split_whitespace())
            && record.white.engine == planned.white
            && record.black.engine == planned.black
            && record.white.seed == planned.white_seed
            && record.black.seed == planned.black_seed
            && Some(record.white.fingerprint.as_str()) == fingerprint(&planned.white)
            && Some(record.black.fingerprint.as_str()) == fingerprint(&planned.black);
        if !agrees {
            return Err("the record contradicts the schedule or the manifest".to_owned());
        }
        record.replay().map(drop)
    }

    /// Starts a session: takes exclusive possession of the directory, repairs an
    /// interrupted write, and records the circumstances.
    ///
    /// # Errors
    ///
    /// Fails if another process is writing or a file cannot be written.
    pub fn begin_session(mut self, session: Session) -> Result<StoreWriter, StoreError> {
        let path = self.directory.join(LOCK);
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .map_err(io_error(&path))?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(StoreError::Locked(self.directory)),
            Err(TryLockError::Error(error)) => return Err(StoreError::Io { path, error }),
        }
        let path = self.directory.join(GAMES);
        let games = repair(&path).map_err(io_error(&path))?;
        // Another process may have finished between opening and locking.
        let sessions = std::mem::take(&mut self.manifest.sessions);
        self = Self::open(&self.directory)?;
        if self.manifest.sessions != sessions {
            return Err(StoreError::Locked(self.directory));
        }
        self.manifest.sessions.push(session);
        self.save_manifest()?;
        Ok(StoreWriter {
            store: self,
            games,
            _lock: lock,
        })
    }

    fn save_manifest(&self) -> Result<(), StoreError> {
        let mut text = serde_json::to_string_pretty(&self.manifest)
            .expect("a manifest contains only plain data");
        text.push('\n');
        write_atomically(&self.directory.join(MANIFEST), &text)
    }

    /// Returns the games that could not be held, oldest first. They are only
    /// informative, so damaged lines are skipped.
    ///
    /// # Errors
    ///
    /// Fails if the file exists but cannot be read.
    pub fn void_games(&self) -> Result<Vec<VoidGame>, StoreError> {
        let path = self.directory.join(FAILURES);
        match fs::read_to_string(&path) {
            Ok(text) => Ok(text
                .lines()
                .filter_map(|line| serde_json::from_str(line).ok())
                .collect()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(error) => Err(StoreError::Io { path, error }),
        }
    }

    /// Writes a derived file, replacing an older version.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be written.
    pub fn write_derived(&self, name: &str, text: &str) -> Result<(), StoreError> {
        write_atomically(&self.directory.join(name), text)
    }
}

/// An experiment that is being played. Holds a lock on the directory.
#[derive(Debug)]
pub struct StoreWriter {
    store: Store,
    games: File,
    _lock: File,
}

impl StoreWriter {
    /// Returns the experiment.
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Ends the session.
    pub fn into_store(self) -> Store {
        self.store
    }

    /// Stores a completed game durably.
    ///
    /// # Errors
    ///
    /// Fails if the game is already complete, does not belong to the experiment,
    /// or cannot be written. The file must not be written to afterwards, since
    /// its end is then unknown.
    pub fn append(&mut self, record: &GameRecord) -> Result<usize, StoreError> {
        let path = self.store.directory.join(GAMES);
        let line = seal(record);
        // Reads back exactly what will be stored, so an impossible record is
        // noticed now and not when the experiment is resumed.
        let (index, _) =
            self.store
                .decode(line.as_bytes())
                .map_err(|problem| StoreError::Corrupt {
                    path: path.clone(),
                    problem,
                })?;
        if self.store.completed[index] {
            let problem = format!("game {} is already complete", record.game_id);
            return Err(StoreError::Corrupt { path, problem });
        }
        self.games
            .write_all(format!("{line}\n").as_bytes())
            .and_then(|()| self.games.sync_data())
            .map_err(io_error(&path))?;
        self.store.completed[index] = true;
        Ok(index)
    }

    /// Notes a game that could not be held.
    ///
    /// # Errors
    ///
    /// Fails if the note cannot be written.
    pub fn append_failure(&mut self, failure: &VoidGame) -> Result<(), StoreError> {
        let path = self.store.directory.join(FAILURES);
        let line = serde_json::to_string(failure).expect("a failure contains only plain data");
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| file.write_all(format!("{line}\n").as_bytes()))
            .map_err(io_error(&path))
    }

    /// Stores the conversation with an engine that failed.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be written.
    pub fn write_log(&self, game_id: &str, text: &str) -> Result<(), StoreError> {
        let path = self
            .store
            .directory
            .join(LOGS)
            .join(format!("{game_id}.log"));
        fs::write(&path, text).map_err(io_error(&path))
    }
}

/// Returns the checksum of what determines the results, apart from the engines
/// and the openings themselves.
fn definition_sha256(config: &ExperimentConfig) -> String {
    let definition = serde_json::to_string(&config.definition())
        .expect("a configuration contains only plain data");
    sha256_hex(definition.as_bytes())
}

const SEAL: &str = ",\"checksum\":\"";
const SEAL_DIGITS: usize = 16;

/// Writes a record as a JSON object whose last member is a checksum of the text
/// before it.
fn seal(record: &GameRecord) -> String {
    let mut text = serde_json::to_string(record).expect("a record contains only plain data");
    text.pop();
    let checksum = sha256_hex(text.as_bytes());
    text + SEAL + &checksum[..SEAL_DIGITS] + "\"}"
}

fn open_seal(line: &str) -> Result<GameRecord, String> {
    let body_length = line.len().checked_sub(SEAL.len() + SEAL_DIGITS + 2);
    let (body, end) = body_length
        .and_then(|length| line.split_at_checked(length))
        .ok_or("the record is too short")?;
    let checksum = end
        .strip_prefix(SEAL)
        .and_then(|end| end.strip_suffix("\"}"))
        .ok_or("the checksum is missing")?;
    if sha256_hex(body.as_bytes())[..SEAL_DIGITS] != *checksum {
        return Err("the checksum does not match".to_owned());
    }
    serde_json::from_str(&format!("{body}}}")).map_err(|error| error.to_string())
}

/// Opens a file for appending after removing an incomplete last line. The game
/// it belonged to counts as not played.
fn repair(path: &Path) -> io::Result<File> {
    let mut file = OpenOptions::new().read(true).append(true).open(path)?;
    let length = file.metadata()?.len();
    let mut end = length;
    let mut block = [0; 4096];
    // Searches backward for the last line break.
    while end > 0 {
        let start = end.saturating_sub(block.len() as u64);
        let part = &mut block[..(end - start) as usize];
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(part)?;
        if let Some(index) = part.iter().rposition(|&byte| byte == b'\n') {
            end = start + index as u64 + 1;
            break;
        }
        end = start;
    }
    if end < length {
        file.set_len(end)?;
        file.sync_all()?;
    }
    Ok(file)
}

/// Replaces a file so that at every moment either the old or the new version
/// exists completely.
fn write_atomically(path: &Path, text: &str) -> Result<(), StoreError> {
    let mut name = path.file_name().unwrap_or_default().to_owned();
    name.push(".tmp");
    let temporary = path.with_file_name(name);
    let write = || {
        let mut file = File::create(&temporary)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        // Makes the renaming itself durable.
        File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all()
    };
    write().map_err(io_error(path))
}
