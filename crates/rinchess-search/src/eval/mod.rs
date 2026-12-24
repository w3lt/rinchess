//! Static evaluation.
//!
//! Search depends only on the [`Evaluator`] trait and is compiled separately
//! for each implementation, so calls are dispatched statically.

mod classical;
mod material;

pub use classical::{ClassicalEvaluator, ClassicalWeights, EvaluationBreakdown, Tapered, Term};
pub use material::{MaterialEvaluator, MaterialValues};

use crate::Score;
use rinchess_core::Position;
use std::fmt;
use std::str::FromStr;

/// Estimates the value of a position without searching.
///
/// # Contract
///
/// - The score is from the point of view of the **side to move**.
/// - The result is an ordinary evaluation, never a mate score. Checkmate,
///   stalemate, and draws are the search's business, and an evaluator is never
///   asked about them.
/// - The result depends only on what
///   [`repetition_key`](Position::repetition_key) covers: placement, side to
///   move, castling rights, and en passant. In particular it must ignore the
///   move counters, because the transposition table identifies positions
///   without them.
/// - Equal positions always get equal scores.
///
/// Evaluators receive the complete position and compute from scratch. An
/// evaluator maintaining incremental state would need hooks for making and
/// unmaking moves; they should be added together with the first such evaluator.
pub trait Evaluator {
    /// Returns the value of `position` for the side to move.
    fn evaluate(&self, position: &Position) -> Score;
}

impl<E: Evaluator + ?Sized> Evaluator for &E {
    #[inline]
    fn evaluate(&self, position: &Position) -> Score {
        (**self).evaluate(position)
    }
}

/// One of the built-in evaluators, for tools that choose at run time.
///
/// The choice costs one well-predicted branch per evaluation.
#[derive(Clone, Debug)]
pub enum StandardEvaluator {
    /// Material only.
    Material(MaterialEvaluator),
    /// The complete handcrafted evaluation.
    Classical(Box<ClassicalEvaluator>),
}

impl Default for StandardEvaluator {
    fn default() -> Self {
        Self::Classical(Box::default())
    }
}

impl Evaluator for StandardEvaluator {
    #[inline]
    fn evaluate(&self, position: &Position) -> Score {
        match self {
            Self::Material(evaluator) => evaluator.evaluate(position),
            Self::Classical(evaluator) => evaluator.evaluate(position),
        }
    }
}

/// Describes the evaluator and its configuration on one line.
impl fmt::Display for StandardEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Material(evaluator) => evaluator.fmt(f),
            Self::Classical(evaluator) => evaluator.fmt(f),
        }
    }
}

/// Parses `material` or `classical`, giving the default configuration.
impl FromStr for StandardEvaluator {
    type Err = UnknownEvaluator;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "material" => Ok(Self::Material(MaterialEvaluator::default())),
            "classical" => Ok(Self::default()),
            _ => Err(UnknownEvaluator(name.to_owned())),
        }
    }
}

/// The name does not denote a [`StandardEvaluator`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownEvaluator(pub String);

impl fmt::Display for UnknownEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown evaluator {:?}", self.0)
    }
}

impl std::error::Error for UnknownEvaluator {}
