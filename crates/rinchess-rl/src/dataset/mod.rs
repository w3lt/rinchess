//! Datasets of episode starts.
//!
//! A dataset is a directory with a `manifest.json` and shards, which are text
//! files with one [`Trajectory`] per line. A trajectory is a position with the
//! moves played from it and the places where episodes start, so a game is stored
//! once however many starts it provides. It ends at its last start: what
//! happened later in the source game is not in the dataset at all, and neither
//! is its result or any evaluation.
//!
//! [`Dataset::open`] verifies checksums and replays every game under the rules of
//! the core. A dataset that opens is therefore usable. The program
//! `rinchess-datagen` creates datasets.

mod sample;
mod statistics;

pub use sample::{SampleError, Weights};
pub use statistics::{Overlap, SourceStatistics, Statistics};

use crate::digest::{content_id, sha256_hex};
use crate::episode::{DrawPolicy, EpisodeStart, is_playable};
use rinchess_core::{Game, Move, Position};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Identifies the format in the manifest.
pub const FORMAT: &str = "rinchess-episode-starts";
/// The version of the dataset format.
pub const DATASET_SCHEMA_VERSION: u32 = 1;
/// The name of the manifest, which is written last.
pub const MANIFEST: &str = "manifest.json";

/// Where a start comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// The initial position.
    Standard,
    /// A constructed endgame, which may be unreachable from the initial position.
    Synthetic,
    /// A game of uniformly random moves.
    Random,
    /// A game between configurations of the classical engine.
    Classical,
}

impl Source {
    /// All sources. The position in this list is the number in the Python API.
    pub const ALL: [Self; 4] = [
        Self::Standard,
        Self::Synthetic,
        Self::Random,
        Self::Classical,
    ];

    /// Returns the name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Standard => "standard",
            Self::Synthetic => "synthetic",
            Self::Random => "random",
            Self::Classical => "classical",
        }
    }
}

/// What a start may be used for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    /// Training.
    Train,
    /// Decisions during development.
    Validation,
    /// The final evaluation.
    Test,
    /// The initial position. It is part of every split and none, so it is outside
    /// all claims about unseen data.
    Control,
}

impl Split {
    /// All splits. The position in this list is the number in the Python API.
    pub const ALL: [Self; 4] = [Self::Train, Self::Validation, Self::Test, Self::Control];

    /// Returns the name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
            Self::Control => "control",
        }
    }
}

/// A place in a trajectory where an episode starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mark {
    /// The number of moves played before.
    pub ply: u32,
    /// How often the start counts. Only the initial position counts more than
    /// once.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub copies: u32,
}

const fn one() -> u32 {
    1
}

#[allow(clippy::trivially_copy_pass_by_ref)] // Required by `serde`.
const fn is_one(copies: &u32) -> bool {
    *copies == 1
}

/// A line of a shard.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trajectory {
    /// Derived from the position and the moves, see [`Trajectory::content_id`].
    pub id: String,
    /// The kind of source.
    pub source: Source,
    /// The split of all its starts.
    pub split: Split,
    /// What must not be divided between splits: a source game, a family of
    /// openings, or a class of equivalent positions.
    pub group: String,
    /// The kind of endgame, the family of openings, or similar.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Which program played the source game. For information, not for models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generator: Option<String>,
    /// Openings of an evaluation suite that the trajectory passes through. Such
    /// a trajectory must not support claims about unseen openings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evaluation_overlap: Vec<String>,
    /// The position before the first move, or `None` for the initial position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fen: Option<String>,
    /// The moves in UCI notation, separated by spaces.
    pub moves: String,
    /// The starts, by increasing ply.
    pub starts: Vec<Mark>,
}

impl Trajectory {
    /// Returns the identifier that belongs to the content. The same content has
    /// the same identifier in every dataset.
    pub fn content_id(&self) -> String {
        start_id(self.fen.as_deref(), self.moves.split_whitespace())
    }
}

/// Returns the identifier of a start: of its position, moves, and nothing else.
pub fn start_id<'a>(fen: Option<&str>, moves: impl Iterator<Item = &'a str>) -> String {
    let mut text = fen.unwrap_or("startpos").to_owned();
    for mv in moves {
        text.push(' ');
        text.push_str(mv);
    }
    content_id(&text)
}

/// A file with trajectories.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shard {
    /// The name within the directory.
    pub file: String,
    /// The source of all its trajectories.
    pub source: Source,
    /// The checksum of the file.
    pub sha256: String,
    /// The size of the file.
    pub bytes: u64,
    /// The number of lines.
    pub trajectories: u64,
    /// The number of starts, with copies.
    pub starts: u64,
}

impl Shard {
    /// Describes the text of a shard.
    pub fn describe(file: String, source: Source, trajectories: &[Trajectory], text: &str) -> Self {
        Self {
            file,
            source,
            sha256: sha256_hex(text.as_bytes()),
            bytes: text.len() as u64,
            trajectories: trajectories.len() as u64,
            starts: trajectories
                .iter()
                .flat_map(|trajectory| &trajectory.starts)
                .map(|mark| u64::from(mark.copies))
                .sum(),
        }
    }
}

/// Writes trajectories as the text of a shard.
///
/// # Panics
///
/// Never, because trajectories contain only plain data.
pub fn shard_text(trajectories: &[Trajectory]) -> String {
    trajectories
        .iter()
        .map(|trajectory| {
            serde_json::to_string(trajectory).expect("a trajectory contains only plain data") + "\n"
        })
        .collect()
}

/// A family of openings and what it may be used for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Family {
    /// The name.
    pub id: String,
    /// The split that was chosen before any game was played.
    pub split: Split,
    /// The number of trajectories.
    pub trajectories: u64,
    /// The number of starts.
    pub starts: u64,
    /// The trajectories that pass through an opening of an evaluation suite.
    pub evaluation_overlaps: u64,
    /// Whether results on this family may be called results on unseen openings.
    pub supports_held_out_claims: bool,
}

/// The description of a dataset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    /// Always [`FORMAT`].
    pub format: String,
    /// The version of the format.
    pub schema_version: u32,
    /// The version of the procedures that generated the content.
    pub generator_version: u32,
    /// The name given in the configuration.
    pub name: String,
    /// When the dataset was completed, in UTC. Not part of the content.
    pub created_at: String,
    /// The seed of all random choices.
    pub seed: u64,
    /// The checksum of everything that determines the content.
    pub definition_sha256: String,
    /// The checksum over the checksums of all shards.
    pub content_sha256: String,
    /// The number of starts, with copies.
    pub starts: u64,
    /// The configuration, without paths.
    pub config: serde_json::Value,
    /// The revision, compiler, and machine. Not part of the content.
    pub environment: BTreeMap<String, String>,
    /// All shards in order.
    pub shards: Vec<Shard>,
    /// Why candidates were rejected, for each source.
    pub rejections: BTreeMap<String, BTreeMap<String, u64>>,
    /// The families of openings.
    pub families: Vec<Family>,
    /// Counts, balance, and overlaps.
    pub statistics: Statistics,
}

/// Returns the checksum over all shards.
pub fn content_sha256(shards: &[Shard]) -> String {
    let text: String = shards
        .iter()
        .map(|shard| format!("{} {}\n", shard.file, shard.sha256))
        .collect();
    sha256_hex(text.as_bytes())
}

/// Why a dataset cannot be used.
#[derive(Debug)]
pub enum DatasetError {
    /// A file cannot be read.
    Io {
        /// The file.
        path: PathBuf,
        /// The cause.
        error: std::io::Error,
    },
    /// The content is damaged or contradictory.
    Invalid {
        /// The file, and the line if the problem is in one.
        place: String,
        /// What is wrong.
        problem: String,
    },
}

impl fmt::Display for DatasetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Invalid { place, problem } => write!(f, "{place}: {problem}"),
        }
    }
}

impl std::error::Error for DatasetError {}

fn invalid(place: impl Into<String>, problem: impl fmt::Display) -> DatasetError {
    DatasetError::Invalid {
        place: place.into(),
        problem: problem.to_string(),
    }
}

/// The game of a trajectory after it was replayed.
#[derive(Clone, Debug)]
struct ReplayedGame {
    position: Position,
    moves: Vec<Move>,
}

/// One start, as many times as it counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    trajectory: u32,
    ply: u32,
}

/// What is known about a start apart from the state itself. None of this may
/// reach a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartInfo {
    /// The identifier of the start.
    pub id: String,
    /// The identifier of the trajectory.
    pub trajectory: String,
    /// The number of moves before the start.
    pub ply: u32,
    /// The source.
    pub source: Source,
    /// The split.
    pub split: Split,
    /// See [`Trajectory::group`].
    pub group: String,
    /// See [`Trajectory::category`].
    pub category: Option<String>,
    /// See [`Trajectory::generator`].
    pub generator: Option<String>,
    /// See [`Trajectory::evaluation_overlap`].
    pub evaluation_overlap: Vec<String>,
}

/// A verified collection of starts in memory.
#[derive(Clone, Debug)]
pub struct Dataset {
    trajectories: Vec<Trajectory>,
    games: Vec<ReplayedGame>,
    entries: Vec<Entry>,
    /// The entries of every source and split.
    strata: BTreeMap<(Source, Split), Vec<u32>>,
}

impl Dataset {
    /// Reads and verifies a dataset and its manifest.
    ///
    /// # Errors
    ///
    /// Fails if a file is missing or was modified, a game is not legal, a start is
    /// terminal, or a group or start is in more than one split.
    pub fn open(directory: &Path) -> Result<(Self, Manifest), DatasetError> {
        let read = |name: &str| {
            let path = directory.join(name);
            fs::read_to_string(&path).map_err(|error| DatasetError::Io { path, error })
        };
        let text = read(MANIFEST)?;
        let value: serde_json::Value =
            serde_json::from_str(&text).map_err(|error| invalid(MANIFEST, error))?;
        // Before the rest, which another version may not have.
        if value["format"] != FORMAT || value["schema_version"] != DATASET_SCHEMA_VERSION {
            return Err(invalid(
                MANIFEST,
                format!(
                    "format {} version {} is not {FORMAT} version {DATASET_SCHEMA_VERSION}",
                    value["format"], value["schema_version"]
                ),
            ));
        }
        let manifest: Manifest =
            serde_json::from_value(value).map_err(|error| invalid(MANIFEST, error))?;
        if content_sha256(&manifest.shards) != manifest.content_sha256 {
            return Err(invalid(MANIFEST, "the list of shards was modified"));
        }
        let mut trajectories = Vec::new();
        for shard in &manifest.shards {
            if Path::new(&shard.file).components().count() != 1 {
                return Err(invalid(MANIFEST, "a shard must be in the directory itself"));
            }
            trajectories.extend(parse_shard(shard, &read(&shard.file)?)?);
        }
        let dataset = Self::new(trajectories)?;
        if dataset.len() as u64 != manifest.starts {
            return Err(invalid(MANIFEST, "the number of starts is wrong"));
        }
        Ok((dataset, manifest))
    }

    /// Builds a dataset from trajectories after verifying them.
    ///
    /// # Errors
    ///
    /// Fails for the same reasons as [`open`](Self::open), except those that
    /// concern files.
    pub fn new(trajectories: Vec<Trajectory>) -> Result<Self, DatasetError> {
        let mut games = Vec::with_capacity(trajectories.len());
        let mut entries = Vec::new();
        let mut strata: BTreeMap<_, Vec<u32>> = BTreeMap::new();
        let mut group_splits: HashMap<&str, Split> = HashMap::new();
        let mut start_places: HashMap<String, &str> = HashMap::new();
        for (index, trajectory) in trajectories.iter().enumerate() {
            let place = || format!("trajectory {}", trajectory.id);
            let game = verify(trajectory).map_err(|problem| invalid(place(), problem))?;
            let split = *group_splits
                .entry(&trajectory.group)
                .or_insert(trajectory.split);
            if split != trajectory.split {
                return Err(invalid(
                    place(),
                    format!(
                        "group {} is in the splits {} and {}",
                        trajectory.group,
                        split.as_str(),
                        trajectory.split.as_str()
                    ),
                ));
            }
            for mark in &trajectory.starts {
                let moves = trajectory.moves.split_whitespace().take(mark.ply as usize);
                let id = start_id(trajectory.fen.as_deref(), moves);
                if let Some(other) = start_places.insert(id, &trajectory.id) {
                    return Err(invalid(
                        place(),
                        format!("the start at ply {} is also in {other}", mark.ply),
                    ));
                }
                for _ in 0..mark.copies {
                    let stratum = strata
                        .entry((trajectory.source, trajectory.split))
                        .or_default();
                    stratum.push(entries.len() as u32);
                    entries.push(Entry {
                        trajectory: index as u32,
                        ply: mark.ply,
                    });
                }
            }
            games.push(game);
        }
        Ok(Self {
            games,
            entries,
            strata,
            trajectories,
        })
    }

    /// Returns the number of starts, with copies.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether there are no starts.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all trajectories.
    pub fn trajectories(&self) -> &[Trajectory] {
        &self.trajectories
    }

    /// Returns a start: the position and the moves up to it, never later ones.
    ///
    /// # Panics
    ///
    /// Panics if there is no such start.
    pub fn start(&self, index: usize) -> EpisodeStart {
        let entry = self.entries[index];
        let game = &self.games[entry.trajectory as usize];
        EpisodeStart {
            position: game.position.clone(),
            moves: game.moves[..entry.ply as usize].to_vec(),
        }
    }

    /// Returns what is known about a start.
    ///
    /// # Panics
    ///
    /// Panics if there is no such start.
    pub fn info(&self, index: usize) -> StartInfo {
        let entry = self.entries[index];
        let trajectory = &self.trajectories[entry.trajectory as usize];
        let moves = trajectory.moves.split_whitespace().take(entry.ply as usize);
        StartInfo {
            id: start_id(trajectory.fen.as_deref(), moves),
            trajectory: trajectory.id.clone(),
            ply: entry.ply,
            source: trajectory.source,
            split: trajectory.split,
            group: trajectory.group.clone(),
            category: trajectory.category.clone(),
            generator: trajectory.generator.clone(),
            evaluation_overlap: trajectory.evaluation_overlap.clone(),
        }
    }

    /// Returns the starts of a source in a split.
    pub fn stratum(&self, source: Source, split: Split) -> &[u32] {
        self.strata.get(&(source, split)).map_or(&[], Vec::as_slice)
    }

    /// Estimates the memory used, in bytes.
    pub fn memory(&self) -> usize {
        let text = |trajectory: &Trajectory| {
            size_of::<Trajectory>()
                + trajectory.id.len()
                + trajectory.group.len()
                + trajectory.moves.len()
                + trajectory.fen.as_ref().map_or(0, String::len)
                + trajectory.starts.len() * size_of::<Mark>()
        };
        let texts: usize = self.trajectories.iter().map(text).sum();
        let games: usize = self
            .games
            .iter()
            .map(|game| size_of::<ReplayedGame>() + game.moves.len() * size_of::<Move>())
            .sum();
        texts + games + self.entries.len() * (size_of::<Entry>() + size_of::<u32>())
    }
}

/// Reads the text of a shard after comparing its checksum.
///
/// # Errors
///
/// Fails if the text is not what the description says.
pub fn parse_shard(shard: &Shard, text: &str) -> Result<Vec<Trajectory>, DatasetError> {
    if sha256_hex(text.as_bytes()) != shard.sha256 {
        return Err(invalid(&shard.file, "the checksum does not match"));
    }
    let mut trajectories = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let place = || format!("{}, line {}", shard.file, number + 1);
        let trajectory: Trajectory =
            serde_json::from_str(line).map_err(|error| invalid(place(), error))?;
        if trajectory.source != shard.source {
            return Err(invalid(place(), "the source is not that of the shard"));
        }
        trajectories.push(trajectory);
    }
    let found = Shard::describe(shard.file.clone(), shard.source, &trajectories, text);
    if found != *shard {
        return Err(invalid(&shard.file, "the counts are wrong"));
    }
    Ok(trajectories)
}

/// Returns whether an episode can start in the current position of a game under
/// both draw policies.
pub fn is_start(game: &Game) -> bool {
    // Automatic claims end more games than explicit ones, so this policy decides.
    is_playable(game, DrawPolicy::AutoClaim)
}

/// Replays a trajectory.
fn verify(trajectory: &Trajectory) -> Result<ReplayedGame, String> {
    if trajectory.id != trajectory.content_id() {
        return Err("the identifier does not belong to the content".to_owned());
    }
    let position = match &trajectory.fen {
        Some(fen) => Position::from_fen(fen).map_err(|error| error.to_string())?,
        None => Position::startpos(),
    };
    let mut game = Game::from_position(position.clone());
    let mut marks = trajectory.starts.iter().peekable();
    let mut moves = trajectory.moves.split_whitespace();
    for ply in 0.. {
        if let Some(mark) = marks.next_if(|mark| mark.ply == ply) {
            if mark.copies == 0 {
                return Err(format!("the start at ply {ply} does not count"));
            }
            if !is_start(&game) {
                return Err(format!("the start at ply {ply} is terminal"));
            }
        }
        let Some(text) = moves.next() else {
            break;
        };
        game.play_uci(text)
            .map_err(|error| format!("move {ply}, {text}: {error}"))?;
    }
    if let Some(mark) = marks.next() {
        return Err(format!("the start at ply {} is out of order", mark.ply));
    }
    let last = trajectory.starts.last().ok_or("there is no start")?;
    if last.ply as usize != game.moves().len() {
        return Err("moves after the last start must not be stored".to_owned());
    }
    Ok(ReplayedGame {
        position,
        moves: game.moves().collect(),
    })
}
