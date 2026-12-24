//! Search scores.

use std::fmt;
use std::ops::Neg;

/// The largest distance from the root, in plies, that a search ever reaches,
/// quiescence included.
pub const MAX_PLY: usize = 256;

/// The value of a position in centipawns, or the distance to a forced mate.
///
/// A score is always relative to one side, by convention the side to move:
/// positive is good for it. Negation switches to the opponent's view and is
/// always exact, because the range is symmetric.
///
/// # Range
///
/// | Value                     | Meaning                                    |
/// |---------------------------|--------------------------------------------|
/// | `±32000`                  | infinity: a window bound, never a result   |
/// | `31000 - n`, `n ≤ 1000`   | the side to move mates in `n` plies        |
/// | `-31000 + n`, `n ≤ 1000`  | the side to move is mated in `n` plies     |
/// | `-29999 ..= 29999`        | ordinary evaluation in centipawns          |
///
/// Every value fits in an `i16`, and arithmetic is done in `i32`, so nothing
/// can overflow. A faster mate scores higher, and a slower defeat scores higher
/// than a faster one, so maximizing scores prefers both.
///
/// # Mate distance
///
/// During a search, `n` counts plies *from the root*, so that scores from
/// different depths of one tree compare correctly. A transposition table needs
/// the distance *from the stored node* instead, because the node can be reached
/// at another ply, so scores are converted when they are stored and read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Score(i32);

/// The meaning of a [`Score`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScoreValue {
    /// An ordinary evaluation.
    Centipawns(i32),
    /// The side to move forces mate in this many plies.
    MateIn(u32),
    /// The side to move is mated in this many plies, or already is if zero.
    MatedIn(u32),
}

const INFINITY: i32 = 32_000;
const MATE: i32 = 31_000;
const MAX_MATE_PLIES: i32 = 1_000;
const MIN_MATE: i32 = MATE - MAX_MATE_PLIES;
const MAX_EVALUATION: i32 = MIN_MATE - 1;

const _: () = assert!(MAX_PLY < MAX_MATE_PLIES as usize);

impl Score {
    /// The value of a drawn game.
    pub const DRAW: Self = Self(0);
    /// Greater than every possible result.
    pub const INFINITY: Self = Self(INFINITY);
    /// Less than every possible result.
    pub const NEG_INFINITY: Self = Self(-INFINITY);
    /// The largest value an evaluation can have.
    pub const MAX_EVALUATION: Self = Self(MAX_EVALUATION);

    /// Creates an evaluation. Values are clamped to the evaluation range, so
    /// that they can never be mistaken for a mate.
    #[inline]
    pub const fn centipawns(value: i32) -> Self {
        if value > MAX_EVALUATION {
            Self(MAX_EVALUATION)
        } else if value < -MAX_EVALUATION {
            Self(-MAX_EVALUATION)
        } else {
            Self(value)
        }
    }

    /// Returns the score for giving mate `ply` plies from the root.
    #[inline]
    pub const fn mate_in(ply: usize) -> Self {
        debug_assert!(ply <= MAX_MATE_PLIES as usize);
        Self(MATE - ply as i32)
    }

    /// Returns the score for being mated `ply` plies from the root.
    #[inline]
    pub const fn mated_in(ply: usize) -> Self {
        debug_assert!(ply <= MAX_MATE_PLIES as usize);
        Self(-MATE + ply as i32)
    }

    /// Returns whether the score is a forced mate for either side.
    #[inline]
    pub const fn is_mate(self) -> bool {
        self.0.abs() >= MIN_MATE && self.0.abs() <= MATE
    }

    /// Returns the raw number, for storage and statistics.
    #[inline]
    pub const fn raw(self) -> i32 {
        self.0
    }

    /// Returns what the score means.
    pub const fn value(self) -> ScoreValue {
        if self.is_mate() {
            if self.0 > 0 {
                ScoreValue::MateIn((MATE - self.0) as u32)
            } else {
                ScoreValue::MatedIn((MATE + self.0) as u32)
            }
        } else {
            ScoreValue::Centipawns(self.0)
        }
    }

    /// Returns the next higher score: the upper end of a null window.
    #[inline]
    pub(crate) const fn successor(self) -> Self {
        debug_assert!(self.0 < INFINITY);
        Self(self.0 + 1)
    }

    /// Moves a window bound, stopping at infinity.
    pub(crate) fn offset(self, delta: i32) -> Self {
        Self(self.0.saturating_add(delta).clamp(-INFINITY, INFINITY))
    }

    /// Converts a root-relative score into one relative to a node at `ply`.
    ///
    /// The conversion only shifts mate scores and is strictly increasing on the
    /// scores a node can have, so it maps bounds to bounds.
    #[inline]
    pub(crate) const fn to_table(self, ply: usize) -> i16 {
        let shift = ply as i32;
        let value = if !self.is_mate() {
            self.0
        } else if self.0 > 0 {
            self.0 + shift
        } else {
            self.0 - shift
        };
        debug_assert!(value.abs() <= MATE);
        value as i16
    }

    /// Reverts [`to_table`](Self::to_table) for a node at `ply`, which may
    /// differ from the ply the score was stored at.
    ///
    /// Returns `None` if the mate would be too far from the root to encode.
    #[inline]
    pub(crate) const fn from_table(value: i16, ply: usize) -> Option<Self> {
        let stored = Self(value as i32);
        if !stored.is_mate() {
            return Some(stored);
        }
        let shift = ply as i32;
        let score = Self(if stored.0 > 0 {
            stored.0 - shift
        } else {
            stored.0 + shift
        });
        if score.is_mate() { Some(score) } else { None }
    }
}

impl Neg for Score {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

/// Formats as `+0.35`, `mate in 3 plies`, or `mated in 2 plies`.
impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.value() {
            ScoreValue::Centipawns(value) => {
                let sign = if value < 0 { '-' } else { '+' };
                write!(f, "{sign}{}.{:02}", value.abs() / 100, value.abs() % 100)
            }
            ScoreValue::MateIn(plies) => write!(f, "mate in {plies} plies"),
            ScoreValue::MatedIn(plies) => write!(f, "mated in {plies} plies"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_are_ordered_by_desirability() {
        let ascending = [
            Score::NEG_INFINITY,
            Score::mated_in(0),
            Score::mated_in(2),
            Score::mated_in(MAX_PLY),
            Score::centipawns(i32::MIN),
            Score::centipawns(-1),
            Score::DRAW,
            Score::centipawns(1),
            Score::MAX_EVALUATION,
            Score::mate_in(MAX_PLY),
            Score::mate_in(3),
            Score::mate_in(1),
            Score::INFINITY,
        ];
        assert!(ascending.is_sorted_by(|a, b| a < b));
    }

    #[test]
    fn negation_swaps_mating_and_being_mated() {
        assert_eq!(-Score::mate_in(5), Score::mated_in(5));
        assert_eq!(-Score::INFINITY, Score::NEG_INFINITY);
        assert_eq!(-Score::DRAW, Score::DRAW);
    }

    #[test]
    fn evaluations_never_look_like_mates() {
        for value in [i32::MIN, -MATE, -MIN_MATE, 0, MIN_MATE, MATE, i32::MAX] {
            assert!(!Score::centipawns(value).is_mate());
        }
        assert!(Score::mate_in(MAX_PLY).is_mate());
        assert!(Score::mated_in(0).is_mate());
        assert!(!Score::INFINITY.is_mate());
        assert!(!Score::NEG_INFINITY.is_mate());
    }

    #[test]
    fn values_report_plies() {
        assert_eq!(Score::mate_in(3).value(), ScoreValue::MateIn(3));
        assert_eq!(Score::mated_in(4).value(), ScoreValue::MatedIn(4));
        assert_eq!(Score::centipawns(-35).value(), ScoreValue::Centipawns(-35));
    }

    #[test]
    fn table_scores_measure_mates_from_the_node() {
        // Mate at ply 9, seen from a node at ply 4, is five plies away.
        let stored = Score::mate_in(9).to_table(4);
        assert_eq!(Score::from_table(stored, 0), Some(Score::mate_in(5)));
        assert_eq!(Score::from_table(stored, 7), Some(Score::mate_in(12)));
        let stored = Score::mated_in(9).to_table(4);
        assert_eq!(Score::from_table(stored, 7), Some(Score::mated_in(12)));
        let stored = Score::centipawns(-250).to_table(4);
        assert_eq!(Score::from_table(stored, 7), Some(Score::centipawns(-250)));
    }

    #[test]
    fn unrepresentable_table_mates_are_rejected() {
        let stored = Score::mate_in(990).to_table(0);
        assert_eq!(Score::from_table(stored, 10), Some(Score::mate_in(1_000)));
        assert_eq!(Score::from_table(stored, 11), None);
    }

    #[test]
    fn bounds_stop_at_infinity() {
        assert_eq!(Score::mate_in(0).offset(i32::MAX), Score::INFINITY);
        assert_eq!(Score::mated_in(0).offset(i32::MIN), Score::NEG_INFINITY);
        assert_eq!(Score::DRAW.offset(25), Score::centipawns(25));
    }

    #[test]
    fn display_is_readable() {
        assert_eq!(Score::centipawns(-5).to_string(), "-0.05");
        assert_eq!(Score::centipawns(135).to_string(), "+1.35");
        assert_eq!(Score::mate_in(3).to_string(), "mate in 3 plies");
    }
}
