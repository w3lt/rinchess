//! Reproducible tournaments between chess agents.
//!
//! The crate runs experiments that answer whether one agent plays better than
//! another under exactly stated conditions, and how certain the answer is. The
//! executable `rinchess-arena` is a thin layer over it.
//!
//! ```
//! use rinchess_arena::config::Experiment;
//! use rinchess_arena::schedule::Schedule;
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let experiment = Experiment::parse(
//!     r#"
//!     schema_version = 1
//!     name = "example"
//!     seed = 1
//!
//!     [tournament]
//!     format = "match"
//!     pairs = 1
//!
//!     [limits]
//!     type = "nodes"
//!     nodes = 1000
//!
//!     [[engines]]
//!     name = "RinChess"
//!     type = "native"
//!
//!     [[engines]]
//!     name = "Random"
//!     type = "random"
//!     "#,
//!     Path::new("."),
//! )?;
//! let schedule = Schedule::new(&experiment.config, &experiment.suite);
//! // Each opening is played with both colors.
//! assert_eq!(schedule.games.len(), 2);
//! assert_eq!(schedule.games[0].white, schedule.games[1].black);
//! # Ok(())
//! # }
//! ```
//!
//! # Overview
//!
//! - [`config`] and [`openings`] describe an experiment, and [`schedule`] turns
//!   the description into a fixed list of games.
//! - [`agent`] is the interface that anything must implement to take part.
//!   [`agents`] contains RinChess itself, UCI engines, and a random player.
//! - [`controller`] conducts one game, with [`clock`] keeping the time and
//!   [`record`] holding the outcome.
//! - [`runner`] plays the schedule on several threads, and [`store`] keeps the
//!   results safe and an interrupted experiment resumable.
//! - [`stats`], [`sprt`], [`report`], and [`pgn`] evaluate and present results.
//!
//! `ARCHITECTURE.md` next to this crate explains the design and its limits, and
//! `experiments/README.md` how to use the arena.

pub mod agent;
pub mod agents;
pub mod clock;
pub mod config;
pub mod controller;
pub mod digest;
pub mod environment;
pub mod estimate;
pub mod openings;
pub mod pgn;
pub mod record;
pub mod report;
pub mod rng;
pub mod runner;
pub mod schedule;
pub mod sprt;
pub mod stats;
pub mod store;

/// Compiles and runs the examples in the architecture document.
#[cfg(doctest)]
#[doc = include_str!("../ARCHITECTURE.md")]
struct ArchitectureExamples;
