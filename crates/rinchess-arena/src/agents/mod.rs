//! The agents that come with the arena, and how they are identified.

mod identity;
mod native;
mod random;
pub mod uci;

pub use identity::{EngineIdentity, FileIdentity};
pub use native::NativeAgent;
pub use random::RandomAgent;

use crate::agent::{Agent, AgentError, FailureKind};
use crate::config::{EngineConfig, ExperimentConfig};
use rinchess_search::SearchControl;

/// Creates the agents of a tournament. Implement this to let other kinds of
/// agents play, such as learned ones.
pub trait AgentFactory: Sync {
    /// Creates a new, independent instance of a participant. Called on the
    /// thread that will use it.
    ///
    /// The agent should end its work soon after `cancel` is stopped.
    ///
    /// # Errors
    ///
    /// A failure makes the game void.
    fn create(&self, engine: usize, cancel: &SearchControl) -> Result<Box<dyn Agent>, AgentError>;
}

/// Creates the agents described by a configuration.
#[derive(Debug)]
pub struct StandardFactory {
    config: ExperimentConfig,
    /// The state of each external executable when it was identified.
    stamps: Vec<Option<uci::FileStamp>>,
}

impl StandardFactory {
    /// Starts every participant once to verify that it works and to identify
    /// it.
    ///
    /// # Errors
    ///
    /// Fails if an engine cannot be started or does not support a mandatory
    /// option.
    pub fn new(
        config: &ExperimentConfig,
        cancel: &SearchControl,
    ) -> Result<(Self, Vec<EngineIdentity>), AgentError> {
        let mut stamps = Vec::new();
        let mut identities = Vec::new();
        for engine in &config.engines {
            let limits = config.limits_of(engine).to_string();
            let failed = |error: AgentError| {
                AgentError::new(error.kind, format!("engine {}: {error}", engine.name()))
            };
            let (stamp, identity) = match engine {
                EngineConfig::Native(native) => {
                    NativeAgent::new(native, config.timing, cancel.clone()).map_err(failed)?;
                    (
                        None,
                        EngineIdentity::native(native, limits).map_err(failed)?,
                    )
                }
                EngineConfig::Random(random) => (
                    None,
                    EngineIdentity::random(random, limits).map_err(failed)?,
                ),
                EngineConfig::Uci(uci) => {
                    // Taken first, so that a later change is always noticed.
                    let stamp = uci::FileStamp::of(&uci.command).map_err(failed)?;
                    let agent = uci::UciAgent::start(uci, config.process, cancel.clone())
                        .map_err(failed)?;
                    let identity = EngineIdentity::uci(uci, &agent, limits).map_err(failed)?;
                    (Some(stamp), identity)
                }
            };
            stamps.push(stamp);
            identities.push(identity);
        }
        Ok((
            Self {
                config: config.clone(),
                stamps,
            },
            identities,
        ))
    }
}

impl AgentFactory for StandardFactory {
    fn create(&self, engine: usize, cancel: &SearchControl) -> Result<Box<dyn Agent>, AgentError> {
        Ok(match &self.config.engines[engine] {
            EngineConfig::Native(native) => Box::new(NativeAgent::new(
                native,
                self.config.timing,
                cancel.clone(),
            )?),
            EngineConfig::Random(random) => Box::new(RandomAgent::new(&random.name)),
            EngineConfig::Uci(uci) => {
                if Some(uci::FileStamp::of(&uci.command)?) != self.stamps[engine] {
                    return Err(AgentError::new(
                        FailureKind::Startup,
                        "the executable was modified during the experiment",
                    ));
                }
                Box::new(uci::UciAgent::start(
                    uci,
                    self.config.process,
                    cancel.clone(),
                )?)
            }
        })
    }
}
