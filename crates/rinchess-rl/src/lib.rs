//! Reinforcement learning environments for chess.
//!
//! The crate turns games of [`rinchess_core`] into episodes with rewards, and
//! states into numbers. It knows nothing about Python, neural networks, or
//! search. The rules of chess stay in the core.
//!
//! ```
//! use rinchess_rl::encode::Perspective;
//! use rinchess_rl::episode::{EpisodeRules, EpisodeStart};
//! use rinchess_rl::vector::{VectorConfig, VectorEnv};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut env = VectorEnv::new(VectorConfig {
//!     slots: 2,
//!     rules: EpisodeRules::default(),
//!     perspective: Perspective::Actor,
//!     history: 4,
//!     workers: 1,
//! })?;
//! let start = EpisodeStart::parse(None, "f2f3 e7e5 g2g4")?;
//! env.reset(&[0, 1], &[EpisodeStart::standard(), start], false)?;
//!
//! let observation = env.observe();
//! assert_eq!(observation.action_count, [20, 30]);
//!
//! // Slot 1 mates, slot 0 waits.
//! let mate = env.candidates(1).iter().position(|c| c.action.to_string() == "d8h4");
//! let step = env.step(&[-1, mate.unwrap() as i64], &observation.generation)?;
//! assert_eq!(step.reward, [0.0, 1.0]);
//! assert_eq!(step.terminated, [false, true]);
//! # Ok(())
//! # }
//! ```
//!
//! - [`episode`] defines when episodes start and end, and who is rewarded.
//! - [`encode`] defines how states and actions become numbers.
//! - [`relations`] computes features of pairs of squares.
//! - [`vector`] runs many episodes at once.
//! - [`dataset`] stores and samples the starts of episodes.
//! - [`record`] stores played episodes compactly and rebuilds their transitions.
//! - [`starts`] generates starts from random and from played games.
//!
//! `ARCHITECTURE.md` next to this crate contains the tensor and dataset
//! contracts and explains the design.

pub mod dataset;
pub mod digest;
pub mod encode;
pub mod episode;
pub mod record;
pub mod relations;
pub mod rng;
pub mod starts;
pub mod vector;

/// Compiles and runs the examples in the architecture document.
#[cfg(doctest)]
#[doc = include_str!("../ARCHITECTURE.md")]
struct ArchitectureExamples;
