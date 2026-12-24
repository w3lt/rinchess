//! The transposition table.

use crate::{Score, ScoreReuse};
use rinchess_core::{Move, MoveKind, Square};
use std::fmt;

/// How a stored score relates to the exact value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Bound {
    /// The score is the value.
    Exact = 1,
    /// The value is at least the score, because a cutoff ended the search.
    Lower = 2,
    /// The value is at most the score, because no move raised alpha.
    Upper = 3,
}

/// One stored result.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// The complete Zobrist hash.
    key: u64,
    /// The history the score depends on; see `PathHistory::context`.
    context: u64,
    /// `NO_MOVE` if there is none, which is half the size of an `Option`.
    best_move: Move,
    /// Relative to the node; see `Score::to_table`.
    score: i16,
    depth: u8,
    /// How far ahead the search asked for the history; see
    /// `PathHistory::context`.
    reach: u8,
    /// The generation in the upper six bits and the bound in the lower two. A
    /// zero bound marks an unused entry.
    tag: u8,
}

const _: () = assert!(size_of::<Entry>() == 24);

/// Not a possible move.
const NO_MOVE: Move = Move::new(Square::A1, Square::A1, MoveKind::Quiet);

impl Entry {
    const EMPTY: Self = Self {
        key: 0,
        context: 0,
        best_move: NO_MOVE,
        score: 0,
        depth: 0,
        reach: 0,
        tag: 0,
    };

    #[inline]
    const fn bound(&self) -> Option<Bound> {
        match self.tag & 3 {
            0 => None,
            1 => Some(Bound::Exact),
            2 => Some(Bound::Lower),
            _ => Some(Bound::Upper),
        }
    }

    #[inline]
    fn best_move(&self) -> Option<Move> {
        (self.best_move != NO_MOVE).then_some(self.best_move)
    }

    #[inline]
    const fn generation(&self) -> u8 {
        self.tag >> 2
    }
}

/// The number of entries a position can be stored in.
const BUCKET_SIZE: usize = 4;
/// Generations are counted modulo this.
const GENERATIONS: u8 = 64;

/// Counters describing the use of the transposition table during one search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TableStats {
    /// Lookups, one for every interior node.
    pub probes: u64,
    /// Lookups that found the position.
    pub hits: u64,
    /// Hits whose score had an acceptable depth and history.
    pub usable_hits: u64,
    /// Usable hits whose bound replaced the search of the node.
    pub cutoffs: u64,
    /// Results written.
    pub stores: u64,
    /// Writes that displaced a different position.
    pub replacements: u64,
}

/// The result of a successful lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
    pub(crate) best_move: Option<Move>,
    /// The score and its bound, if it may be used for the node.
    pub(crate) score: Option<(Score, Bound)>,
    /// How far ahead the score depends on the history.
    pub(crate) reach: u32,
}

/// What a search learned about a node.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Record {
    pub(crate) depth: u32,
    /// At most `MAX_REACH`.
    pub(crate) reach: u32,
    pub(crate) score: Score,
    pub(crate) bound: Bound,
    pub(crate) best_move: Option<Move>,
}

/// The largest reach that can be stored. Larger ones may be replaced by it: the
/// history always matters at this distance, so contexts no longer depend on it.
pub(crate) const MAX_REACH: u32 = u8::MAX as u32;

/// A fixed-size hash table of search results.
///
/// # Collisions
///
/// The upper bits of the Zobrist hash select a bucket of four entries, and the
/// complete 64-bit hash is stored and compared. Two positions are therefore
/// confused only if their full hashes are equal, which is improbable but not
/// impossible. Moves are always checked against the legal moves before use, so
/// a confusion can produce a wrong score but never an illegal move.
///
/// # Replacement
///
/// A position already in its bucket is overwritten, keeping the old move if the
/// new result has none. Otherwise an unused entry is taken, or else the entry
/// that is least valuable: those from earlier searches first, then those with
/// the smallest depth, then the first in the bucket. The outcome depends only
/// on the sequence of operations.
pub(crate) struct TranspositionTable {
    entries: Vec<Entry>,
    used: usize,
    generation: u8,
    pub(crate) stats: TableStats,
}

/// The memory for a transposition table is not available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationError {
    /// The requested size.
    pub mebibytes: usize,
}

impl fmt::Display for AllocationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cannot allocate {} MiB for hashing", self.mebibytes)
    }
}

impl std::error::Error for AllocationError {}

impl TranspositionTable {
    /// Allocates a table using at most `mebibytes` MiB.
    pub(crate) fn new(mebibytes: usize) -> Result<Self, AllocationError> {
        let buckets = mebibytes.saturating_mul(1 << 20) / (BUCKET_SIZE * size_of::<Entry>());
        Self::with_buckets(buckets.max(1)).ok_or(AllocationError { mebibytes })
    }

    fn with_buckets(buckets: usize) -> Option<Self> {
        let mut entries = Vec::new();
        let len = buckets.checked_mul(BUCKET_SIZE)?;
        entries.try_reserve_exact(len).ok()?;
        entries.resize(len, Entry::EMPTY);
        Some(Self {
            entries,
            used: 0,
            generation: 0,
            stats: TableStats::default(),
        })
    }

    /// Forgets everything, as if the table were new.
    pub(crate) fn clear(&mut self) {
        self.entries.fill(Entry::EMPTY);
        self.used = 0;
        self.generation = 0;
        self.stats = TableStats::default();
    }

    /// Starts a new search: resets the counters and ages all entries.
    pub(crate) fn begin_search(&mut self) {
        self.generation = (self.generation + 1) % GENERATIONS;
        self.stats = TableStats::default();
    }

    /// Returns how much of the table is in use, in permille.
    pub(crate) fn occupancy_permille(&self) -> u32 {
        (self.used as u128 * 1000 / self.entries.len() as u128) as u32
    }

    /// Returns the index of the first entry for a key.
    #[inline]
    fn bucket(&self, key: u64) -> usize {
        // Maps the hash range proportionally onto the buckets, which works for
        // any number of them.
        let buckets = self.entries.len() / BUCKET_SIZE;
        ((u128::from(key) * buckets as u128) >> 64) as usize * BUCKET_SIZE
    }

    /// Looks up the position with hash `key` at a node `ply` plies from the
    /// root that needs a search to `depth`.
    ///
    /// `context` returns the node's history context for a given reach.
    #[inline]
    pub(crate) fn probe(
        &mut self,
        key: u64,
        depth: u32,
        ply: usize,
        reuse: ScoreReuse,
        context: impl FnOnce(u32) -> u64,
    ) -> Option<Hit> {
        self.stats.probes += 1;
        let start = self.bucket(key);
        let entry = self.entries[start..start + BUCKET_SIZE]
            .iter()
            .find(|entry| entry.key == key && entry.bound().is_some())?;
        self.stats.hits += 1;

        let stored_depth = u32::from(entry.depth);
        let depth_suffices = match reuse {
            ScoreReuse::Never => false,
            ScoreReuse::ExactDepth => stored_depth == depth,
            ScoreReuse::AtLeastDepth => stored_depth >= depth,
        };
        // The stored search asked for the history up to `reach` plies ahead. Its
        // result holds here if this node's history gives the same answers.
        let reach = u32::from(entry.reach);
        let score = if depth_suffices && context(reach) == entry.context {
            Score::from_table(entry.score, ply).zip(entry.bound())
        } else {
            None
        };
        self.stats.usable_hits += u64::from(score.is_some());
        Some(Hit {
            best_move: entry.best_move(),
            score,
            reach,
        })
    }

    /// Stores the result of a completely searched node.
    #[inline]
    pub(crate) fn store(&mut self, key: u64, context: u64, ply: usize, record: Record) {
        self.stats.stores += 1;
        let start = self.bucket(key);
        let generation = self.generation;
        let bucket = &mut self.entries[start..start + BUCKET_SIZE];

        // Smaller is less valuable. A matching entry must always be chosen, and
        // `min_by_key` returns the first of several equal ones.
        let slot = bucket
            .iter_mut()
            .min_by_key(|entry| {
                if entry.bound().is_none() {
                    (1, false, 0)
                } else if entry.key == key {
                    (0, false, 0)
                } else {
                    (2, entry.generation() == generation, entry.depth)
                }
            })
            .expect("buckets are not empty");

        let mut best_move = record.best_move;
        if slot.bound().is_none() {
            self.used += 1;
        } else if slot.key != key {
            self.stats.replacements += 1;
        } else {
            best_move = best_move.or(slot.best_move());
        }
        *slot = Entry {
            key,
            context,
            best_move: best_move.unwrap_or(NO_MOVE),
            score: record.score.to_table(ply),
            depth: record.depth as u8,
            reach: record.reach as u8,
            tag: generation << 2 | record.bound as u8,
        };
    }
}

impl fmt::Debug for TranspositionTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranspositionTable")
            .field("entries", &self.entries.len())
            .field("used", &self.used)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOVE: Move = Move::new(Square::E2, Square::E4, MoveKind::DoublePawnPush);

    fn record(depth: u32, score: Score, bound: Bound) -> Record {
        Record {
            depth,
            reach: depth,
            score,
            bound,
            best_move: Some(MOVE),
        }
    }

    fn exact(depth: u32) -> Record {
        record(depth, Score::centipawns(depth as i32), Bound::Exact)
    }

    fn table() -> TranspositionTable {
        TranspositionTable::with_buckets(1).unwrap()
    }

    fn probe(
        table: &mut TranspositionTable,
        key: u64,
        depth: u32,
        reuse: ScoreReuse,
    ) -> Option<Hit> {
        table.probe(key, depth, 0, reuse, |_| 0)
    }

    #[test]
    fn bounds_are_stored_and_returned() {
        let mut table = table();
        for (key, bound) in [(1, Bound::Exact), (2, Bound::Lower), (3, Bound::Upper)] {
            let score = Score::centipawns(-17);
            table.store(key, 0, 0, record(5, score, bound));
            let hit = probe(&mut table, key, 5, ScoreReuse::ExactDepth).unwrap();
            assert_eq!(hit.score, Some((score, bound)));
            assert_eq!(hit.best_move, Some(MOVE));
        }
        assert_eq!(probe(&mut table, 4, 5, ScoreReuse::ExactDepth), None);
        // An unused entry has key zero but is not a hit for it.
        assert_eq!(probe(&mut table, 0, 5, ScoreReuse::ExactDepth), None);
    }

    #[test]
    fn scores_need_an_acceptable_depth_but_moves_do_not() {
        let mut table = table();
        table.store(1, 0, 0, exact(5));
        for (reuse, usable) in [
            (ScoreReuse::Never, [false, false, false]),
            (ScoreReuse::ExactDepth, [false, true, false]),
            (ScoreReuse::AtLeastDepth, [true, true, false]),
        ] {
            for (depth, usable) in [4, 5, 6].into_iter().zip(usable) {
                let hit = probe(&mut table, 1, depth, reuse).unwrap();
                assert_eq!(hit.best_move, Some(MOVE));
                assert_eq!(hit.score.is_some(), usable, "{reuse} {depth}");
            }
        }
    }

    #[test]
    fn scores_need_the_same_history_context() {
        let mut table = table();
        table.store(1, 77, 0, exact(5));
        let mut usable = |context: u64| {
            let hit = table.probe(1, 3, 0, ScoreReuse::AtLeastDepth, |depth| {
                assert_eq!(depth, 5, "the stored depth decides");
                context
            });
            hit.unwrap().score.is_some()
        };
        assert!(usable(77));
        assert!(!usable(78));
        assert!(!usable(0));
    }

    #[test]
    fn mate_scores_are_relative_to_the_node() {
        let mut table = table();
        table.store(1, 0, 4, record(5, Score::mate_in(7), Bound::Exact));
        let hit = table.probe(1, 5, 10, ScoreReuse::ExactDepth, |_| 0);
        assert_eq!(hit.unwrap().score, Some((Score::mate_in(13), Bound::Exact)));
    }

    #[test]
    fn colliding_positions_share_a_bucket_until_it_is_full() {
        let mut table = table();
        for key in 1..=4 {
            table.store(key, 0, 0, exact(10 - key as u32));
        }
        assert_eq!(table.occupancy_permille(), 1000);
        assert_eq!(table.stats.replacements, 0);
        // The shallowest entry, with key 4, makes room.
        table.store(5, 0, 0, exact(1));
        assert_eq!(table.stats.replacements, 1);
        assert!(probe(&mut table, 4, 1, ScoreReuse::Never).is_none());
        for key in [1, 2, 3, 5] {
            assert!(probe(&mut table, key, 1, ScoreReuse::Never).is_some());
        }
    }

    #[test]
    fn entries_of_earlier_searches_are_replaced_first() {
        let mut table = table();
        table.store(1, 0, 0, exact(20));
        table.begin_search();
        for key in 2..=4 {
            table.store(key, 0, 0, exact(1));
        }
        table.store(5, 0, 0, exact(1));
        assert!(probe(&mut table, 1, 1, ScoreReuse::Never).is_none());
        assert!(probe(&mut table, 2, 1, ScoreReuse::Never).is_some());
    }

    #[test]
    fn a_new_result_replaces_the_old_but_keeps_its_move() {
        let mut table = table();
        table.store(1, 0, 0, exact(9));
        let update = Record {
            best_move: None,
            ..record(2, Score::DRAW, Bound::Upper)
        };
        table.store(1, 0, 0, update);
        let hit = probe(&mut table, 1, 2, ScoreReuse::ExactDepth).unwrap();
        assert_eq!(hit.score, Some((Score::DRAW, Bound::Upper)));
        assert_eq!(hit.best_move, Some(MOVE));
        assert_eq!(table.used, 1);
        assert_eq!(table.stats.replacements, 0);
    }

    #[test]
    fn clearing_forgets_everything() {
        let mut table = table();
        table.store(1, 0, 0, exact(9));
        table.clear();
        assert_eq!(table.occupancy_permille(), 0);
        assert_eq!(probe(&mut table, 1, 9, ScoreReuse::ExactDepth), None);
    }

    #[test]
    fn memory_stays_within_the_requested_size() {
        for mebibytes in [1, 3, 16] {
            let table = TranspositionTable::new(mebibytes).unwrap();
            let bytes = table.entries.capacity() * size_of::<Entry>();
            assert!(bytes <= mebibytes << 20);
            assert!(bytes > (mebibytes << 20) - 100);
            // Every hash maps into the table.
            assert_eq!(table.bucket(0), 0);
            assert_eq!(table.bucket(u64::MAX), table.entries.len() - BUCKET_SIZE);
        }
    }

    #[test]
    fn impossible_sizes_are_reported() {
        assert!(TranspositionTable::new(usize::MAX).is_err());
    }
}
