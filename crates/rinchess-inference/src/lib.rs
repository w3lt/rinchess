//! Plays agents that were trained and exported by the Python package.
//!
//! A file of an agent contains everything between the numbers of
//! [`rinchess_rl::encode`] and the chosen action, so this crate knows nothing
//! about networks and runs every design without being built again. It evaluates
//! any number of boards in one call. `ARCHITECTURE.md` explains the design.
//!
//! The crate is empty unless the feature `runtime` is enabled.
#![cfg_attr(
    feature = "runtime",
    doc = r#"
```no_run
use rinchess_core::Game;
use rinchess_inference::{Agent, Options};
use std::path::Path;

# fn main() -> Result<(), rinchess_inference::Error> {
let mut agent = Agent::load(Path::new("alpha1-G50.onnx"), Options::default())?;
let games = [Game::new(), Game::new()];
let seen = games.each_ref().map(|game| agent.observe(game));
for (seen, found) in seen.iter().zip(agent.evaluate(&seen.each_ref())?) {
    let best = found.best.expect("the game is not over");
    println!("{}: {}", seen.candidates[best].action, found.values[best]);
}
# Ok(())
# }
```
"#
)]

#[cfg(feature = "runtime")]
mod about;
#[cfg(feature = "runtime")]
mod agent;
#[cfg(feature = "runtime")]
mod runtime;
#[cfg(feature = "runtime")]
mod tensors;

#[cfg(feature = "runtime")]
pub use {
    about::About,
    agent::{Agent, Error, Evaluation, Options},
    runtime::Device,
};
