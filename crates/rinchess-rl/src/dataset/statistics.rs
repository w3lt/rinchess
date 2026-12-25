//! Counts that show what a dataset contains and how its splits overlap.

use super::{Dataset, Source, Split};
use crate::encode::{Board, CONTEXT_SIZE, Observation, Perspective};
use crate::episode::{DrawPolicy, Episode, EpisodeRules};
use rinchess_core::Color;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// What a source contributes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceStatistics {
    /// Starts, with copies.
    pub starts: u64,
    /// Starts per split, with copies.
    pub splits: BTreeMap<String, u64>,
    /// Trajectories.
    pub trajectories: u64,
    /// Different starts, compared with their history.
    pub unique_starts: u64,
    /// Different positions, compared as the player to move sees them: pieces,
    /// castling rights, and legal en passant captures.
    pub unique_positions: u64,
    /// `1 - unique_positions / starts`, rounded so that it survives JSON.
    pub position_duplicate_rate: f64,
    /// Starts with White to move.
    pub white_to_move: u64,
    /// Starts with Black to move.
    pub black_to_move: u64,
    /// The smallest, middle, and largest number of moves before a start.
    pub plies: [u32; 3],
    /// Starts by the number of pieces on the board, kings and pawns included.
    pub piece_counts: BTreeMap<u32, u64>,
    /// Trajectories by category.
    pub categories: BTreeMap<String, u64>,
    /// Trajectories by the program that played them.
    pub generators: BTreeMap<String, u64>,
}

/// How many different items two splits share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Overlap {
    /// The splits.
    pub splits: [String; 2],
    /// Placements of pieces on the board, whoever is to move.
    pub placements: u64,
    /// Positions as the player to move sees them, so that a position and its
    /// mirror image with exchanged colors are the same.
    pub canonical_positions: u64,
    /// Starts with the same history.
    pub histories: u64,
}

/// Everything that is counted.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Statistics {
    /// By source.
    pub sources: BTreeMap<String, SourceStatistics>,
    /// For every pair of splits.
    pub overlaps: Vec<Overlap>,
}

/// The parts of a context that belong to the identity of a position.
type Canonical = (Board, [i32; 6]);

fn canonical(context: &[i32; CONTEXT_SIZE], board: Board) -> Canonical {
    // Rights, and the en passant target only if a capture is legal.
    let target = if context[6] == 1 { context[5] } else { -1 };
    (
        board,
        [
            context[1], context[2], context[3], context[4], target, context[6],
        ],
    )
}

impl Dataset {
    /// Computes the statistics.
    ///
    /// # Panics
    ///
    /// Never, because all starts were verified.
    pub fn statistics(&self) -> Statistics {
        #[derive(Default)]
        struct Seen {
            placements: HashSet<Board>,
            positions: HashSet<Canonical>,
            histories: HashSet<(u32, u32)>,
        }
        let mut statistics = Statistics::default();
        let mut splits: BTreeMap<Split, Seen> = BTreeMap::new();
        for source in Source::ALL {
            let mut summary = SourceStatistics::default();
            let mut positions = HashSet::new();
            let mut plies = Vec::new();
            for trajectory in self.trajectories.iter().filter(|t| t.source == source) {
                summary.trajectories += 1;
                for (map, key) in [
                    (&mut summary.categories, &trajectory.category),
                    (&mut summary.generators, &trajectory.generator),
                ] {
                    if let Some(key) = key {
                        *map.entry(key.clone()).or_default() += 1;
                    }
                }
            }
            let mut last = None;
            for (index, entry) in self.entries.iter().enumerate() {
                let trajectory = &self.trajectories[entry.trajectory as usize];
                if trajectory.source != source {
                    continue;
                }
                let split = trajectory.split;
                summary.starts += 1;
                *summary.splits.entry(split.as_str().to_owned()).or_default() += 1;
                plies.push(entry.ply);
                // Copies follow each other.
                let is_copy = last.replace(*entry) == Some(*entry);
                let rules = EpisodeRules {
                    draw_policy: DrawPolicy::ExplicitClaim,
                    max_plies: None,
                };
                let episode =
                    Episode::new(&self.start(index), rules).expect("all starts were verified");
                let position = episode.game().position();
                match position.side_to_move() {
                    Color::White => summary.white_to_move += 1,
                    Color::Black => summary.black_to_move += 1,
                }
                let pieces = position.occupied().count() as u32;
                *summary.piece_counts.entry(pieces).or_default() += 1;
                if is_copy {
                    continue;
                }
                summary.unique_starts += 1;
                let seen = Observation::of_episode(&episode, Perspective::Actor, 1);
                let key = canonical(&seen.context, seen.boards[0]);
                positions.insert(key);
                let split = splits.entry(split).or_default();
                split.positions.insert(key);
                let board = *episode
                    .frames()
                    .next()
                    .expect("there is a current position");
                split.placements.insert(board);
                split.histories.insert((entry.trajectory, entry.ply));
            }
            if summary.starts == 0 {
                continue;
            }
            plies.sort_unstable();
            summary.plies = [plies[0], plies[plies.len() / 2], plies[plies.len() - 1]];
            summary.unique_positions = positions.len() as u64;
            let rate = 1.0 - summary.unique_positions as f64 / summary.starts as f64;
            summary.position_duplicate_rate = (rate * 1e4).round() / 1e4;
            statistics
                .sources
                .insert(source.as_str().to_owned(), summary);
        }
        let splits: Vec<(Split, Seen)> = splits.into_iter().collect();
        for (index, (first, a)) in splits.iter().enumerate() {
            for (second, b) in &splits[index + 1..] {
                statistics.overlaps.push(Overlap {
                    splits: [first.as_str().to_owned(), second.as_str().to_owned()],
                    placements: a.placements.intersection(&b.placements).count() as u64,
                    canonical_positions: a.positions.intersection(&b.positions).count() as u64,
                    // Verified to be different when the dataset was opened.
                    histories: a.histories.intersection(&b.histories).count() as u64,
                });
            }
        }
        statistics
    }
}
