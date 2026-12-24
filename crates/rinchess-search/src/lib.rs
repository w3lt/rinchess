//! Classical chess search for controlled experiments.
//!
//! The crate provides a single-threaded alpha-beta search whose techniques can
//! be switched on and off individually, handcrafted evaluations, and an
//! independent reference search that defines what a correct result is.
//!
//! ```
//! use rinchess_core::Game;
//! use rinchess_search::{ClassicalEvaluator, SearchConfig, SearchEngine, SearchLimits};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut engine = SearchEngine::new(
//!     ClassicalEvaluator::default(),
//!     SearchConfig::default(),
//! )?;
//! let mut game = Game::new();
//! let result = engine.search(&game, SearchLimits::depth(5))?;
//!
//! assert_eq!(result.completed_depth, 5);
//! game.play(result.best_move.expect("the game is not over"))?;
//! # Ok(())
//! # }
//! ```
//!
//! # Overview
//!
//! - [`SearchEngine`] runs searches. [`SearchLimits`] says when to end one, a
//!   [`SearchControl`] stops it from another thread, and [`SearchResult`] tells
//!   what was found and how much work it took.
//! - [`SearchConfig`] selects the algorithms, and [`Preset`] names the usual
//!   combinations.
//! - [`Evaluator`] is implemented by [`MaterialEvaluator`],
//!   [`ClassicalEvaluator`], and any other evaluation to be studied.
//! - [`mod@reference`] is the oracle.
//!
//! Draws that must be claimed are part of the model: a result contains a
//! [`Decision`], which can be to claim a draw instead of moving.
//!
//! `ARCHITECTURE.md` next to this crate explains the algorithms, their
//! correctness arguments, and the experimental method.

mod config;
mod engine;
mod eval;
mod history;
mod limits;
mod ordering;
mod pv;
pub mod reference;
mod score;
mod search;
mod table;

pub use config::{ConfigError, Preset, ScoreReuse, SearchConfig};
pub use engine::{Decision, Iteration, SearchEngine, SearchError, SearchResult, SearchStats};
pub use eval::{
    ClassicalEvaluator, ClassicalWeights, EvaluationBreakdown, Evaluator, MaterialEvaluator,
    MaterialValues, StandardEvaluator, Tapered, Term, UnknownEvaluator,
};
pub use limits::{Clock, MAX_DEPTH, SearchControl, SearchLimits, SearchTermination};
pub use pv::PrincipalVariation;
pub use score::{MAX_PLY, Score, ScoreValue};
pub use table::{AllocationError, TableStats};

/// Compiles and runs the examples in the architecture document.
#[cfg(doctest)]
#[doc = include_str!("../ARCHITECTURE.md")]
struct ArchitectureExamples;
