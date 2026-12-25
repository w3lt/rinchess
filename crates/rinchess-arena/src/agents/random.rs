//! A baseline that plays without any knowledge.

use crate::agent::{
    Action, Agent, AgentDecision, AgentError, FailureKind, GameContext, MoveInfo, MoveLimits,
};
use crate::rng::Rng;
use rinchess_core::Game;

/// Plays uniformly random legal moves, determined by the seed of the game.
#[derive(Clone, Debug)]
pub struct RandomAgent {
    name: String,
    rng: Rng,
}

impl RandomAgent {
    /// Creates an agent.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            rng: Rng::new(0),
        }
    }
}

impl Agent for RandomAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn new_game(&mut self, context: &GameContext<'_>) -> Result<(), AgentError> {
        self.rng = Rng::new(context.seed);
        Ok(())
    }

    fn decide(&mut self, game: &Game, _: &MoveLimits) -> Result<AgentDecision, AgentError> {
        let moves = game.position().legal_moves();
        if moves.is_empty() {
            return Err(AgentError::new(
                FailureKind::Internal,
                "asked after the game ended",
            ));
        }
        let action = Action::Play(moves[self.rng.below(moves.len())]);
        Ok(AgentDecision {
            action,
            info: MoveInfo::default(),
        })
    }
}
