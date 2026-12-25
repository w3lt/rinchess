//! Generates datasets of episode starts for `rinchess-rl`.
//!
//! Four sources are mixed by weight: the initial position, constructed endgames,
//! random games, and games between configurations of the classical engine. The
//! last are played and stored by `rinchess-arena`. This crate is separate from
//! `rinchess-rl` so that the arena can depend on the latter.
//!
//! The content of a dataset depends only on its configuration, its openings, and
//! the program, never on the number of threads or on interruptions.
//!
//! - [`config`] reads the configuration and [`openings`] the opening families.
//! - [`synthetic`], [`random`], and [`classical`] propose starts.
//! - [`generate`] accepts them, writes the shards, and resumes.

pub mod classical;
pub mod config;
pub mod generate;
pub mod openings;
pub mod random;
pub mod synthetic;

use rinchess_core::Game;
use rinchess_rl::dataset::{Split, is_start};
use rinchess_rl::rng::Rng;
use std::collections::BTreeMap;

/// How often candidates were rejected for each reason.
pub type Rejections = BTreeMap<String, u64>;

/// A game that starts can be taken from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// The position before the first move, or `None` for the initial position.
    pub fen: Option<String>,
    /// All moves in UCI notation. Those after the last accepted start are not
    /// stored.
    pub moves: Vec<String>,
    /// Possible starts in the order of preference.
    pub plies: Vec<u32>,
    /// See [`rinchess_rl::dataset::Trajectory::group`].
    pub group: String,
    /// The split of the group.
    pub split: Split,
    /// The kind of endgame or the family of openings.
    pub category: Option<String>,
    /// Who played.
    pub generator: Option<String>,
}

/// What became of one attempt. Attempts are numbered, and each depends only on
/// its number and the configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Attempt {
    /// The result, if there is one.
    pub candidate: Option<Candidate>,
    /// What was rejected on the way.
    pub rejections: Rejections,
}

impl Attempt {
    fn rejected(reason: &str) -> Self {
        Self {
            candidate: None,
            rejections: Rejections::from([(reason.to_owned(), 1)]),
        }
    }
}

/// Assigns a group to a split. Depends only on the seed and the group, so equal
/// groups always meet in the same split.
pub fn split_of(seed: u64, group: &str, split: &config::SplitConfig) -> Split {
    let place = Rng::for_stream(seed, &format!("split|{group}")).unit();
    if place < split.train {
        Split::Train
    } else if place < split.train + split.validation {
        Split::Validation
    } else {
        Split::Test
    }
}

/// Lists the plies from `first` on at which an episode could start.
fn possible_starts(fen: Option<&str>, moves: &[String], first: usize) -> Result<Vec<u32>, String> {
    let mut game = match fen {
        Some(fen) => Game::from_position(fen.parse().map_err(|error| format!("{error}"))?),
        None => Game::new(),
    };
    let mut plies = Vec::new();
    for ply in 0..=moves.len() {
        if ply >= first && is_start(&game) {
            plies.push(ply as u32);
        }
        if let Some(text) = moves.get(ply) {
            game.play_uci(text)
                .map_err(|error| format!("move {ply}, {text}: {error}"))?;
        }
    }
    Ok(plies)
}
