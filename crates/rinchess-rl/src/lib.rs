//! Reinforcement learning environments for chess.
//!
//! The crate turns games of [`rinchess_core`] into episodes with rewards, and
//! states into numbers. It knows nothing about Python, neural networks, or
//! search. The rules of chess stay in the core.
//!
//! - [`episode`] defines when episodes start and end, and who is rewarded.
//! - [`encode`] defines how states and actions become numbers.
//! - [`relations`] computes features of pairs of squares.

pub mod encode;
pub mod episode;
pub mod relations;
