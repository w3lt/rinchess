//! The Python extension `rinchess_rl._native`.
//!
//! This crate only converts arguments and results. Everything else is in
//! `rinchess-rl`, and the documented interface is the Python package in
//! `training/`. The crate is empty unless the feature `extension` is enabled.
//!
//! Arrays that are returned own their memory. No later call changes them. The
//! global interpreter lock is released while the environment works.

#[cfg(feature = "extension")]
mod extension;
