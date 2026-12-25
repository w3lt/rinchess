//! RinChess searches inside the arena process.

use crate::agent::{
    Action, Agent, AgentDecision, AgentError, Budget, Evaluation, EvaluationValue, FailureKind,
    GameContext, MoveInfo, MoveLimits,
};
use crate::config::{NativeConfig, TimingConfig};
use rinchess_core::Game;
use rinchess_search::{
    Clock, Decision, ScoreValue, SearchControl, SearchEngine, SearchLimits, SearchResult,
    SearchTermination, StandardEvaluator,
};
use std::time::Duration;

/// A [`SearchEngine`] as an agent.
///
/// The transposition table is the only state that survives a search. It is kept
/// during a game and cleared before the next one.
#[derive(Debug)]
pub struct NativeAgent {
    name: String,
    engine: SearchEngine<StandardEvaluator>,
    overhead: Duration,
    cancel: SearchControl,
}

impl NativeAgent {
    /// Creates an agent. Stopping `cancel` interrupts it permanently.
    ///
    /// # Errors
    ///
    /// Fails if the configuration is invalid or memory is insufficient.
    pub fn new(
        config: &NativeConfig,
        timing: TimingConfig,
        cancel: SearchControl,
    ) -> Result<Self, AgentError> {
        let failed = |message: String| AgentError::new(FailureKind::Startup, message);
        let evaluator = config.standard_evaluator().map_err(failed)?;
        let engine = SearchEngine::new(evaluator, config.search_config().map_err(failed)?)
            .map_err(|error| failed(error.to_string()))?;
        Ok(Self {
            name: config.name.clone(),
            engine,
            overhead: Duration::from_millis(timing.native_move_overhead_ms),
            cancel,
        })
    }

    fn limits(&self, limits: &MoveLimits) -> SearchLimits {
        // Without a time budget, the watchdog is only a deadline. It cannot
        // influence a search that ends before it.
        let untimed = SearchLimits::move_time(limits.watchdog);
        match limits.budget {
            Budget::Depth(depth) => SearchLimits {
                depth: Some(depth),
                ..untimed
            },
            Budget::Nodes(nodes) => SearchLimits {
                nodes: Some(nodes),
                ..untimed
            },
            Budget::Movetime(time) => SearchLimits {
                move_overhead: self.overhead,
                ..SearchLimits::move_time(time)
            },
            Budget::Clock { own, .. } => SearchLimits {
                move_overhead: self.overhead,
                ..SearchLimits::clock(Clock {
                    remaining: own.remaining,
                    increment: own.increment,
                    moves_to_go: None,
                })
            },
        }
    }
}

impl Agent for NativeAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn new_game(&mut self, _: &GameContext<'_>) -> Result<(), AgentError> {
        self.engine.clear();
        Ok(())
    }

    fn decide(&mut self, game: &Game, limits: &MoveLimits) -> Result<AgentDecision, AgentError> {
        let search = self.limits(limits);
        let result = self
            .engine
            .search_with(game, search, &self.cancel, |_| {})
            .map_err(|error| AgentError::new(FailureKind::Internal, error.to_string()))?;
        let is_timed = matches!(limits.budget, Budget::Movetime(_) | Budget::Clock { .. });
        match result.termination {
            SearchTermination::Stopped => {
                return Err(AgentError::new(FailureKind::Cancelled, "interrupted"));
            }
            SearchTermination::Time if !is_timed => {
                return Err(AgentError::new(
                    FailureKind::SearchTimeout,
                    format!("the search did not end within {:?}", limits.watchdog),
                ));
            }
            _ => {}
        }
        let action = match result.decision {
            Some(Decision::Play(mv)) => Action::Play(mv),
            Some(Decision::ClaimDraw(claim)) => Action::ClaimDraw(claim),
            Some(Decision::ClaimDrawWith(claim, mv)) => Action::ClaimDrawWith(claim, mv),
            None => {
                return Err(AgentError::new(
                    FailureKind::Internal,
                    "asked after the game ended",
                ));
            }
        };
        Ok(AgentDecision {
            action,
            info: info(&result),
        })
    }
}

fn info(result: &SearchResult) -> MoveInfo {
    let moves = |plies: u32| plies.div_ceil(2) as i32;
    let value = match result.score.value() {
        ScoreValue::Centipawns(value) => EvaluationValue::Centipawns(value),
        ScoreValue::MateIn(plies) => EvaluationValue::Mate(moves(plies)),
        ScoreValue::MatedIn(plies) => EvaluationValue::Mate(-moves(plies)),
    };
    let pv = result.principal_variation.to_string();
    MoveInfo {
        evaluation: Some(Evaluation { value, bound: None }),
        depth: Some(result.completed_depth),
        selective_depth: Some(result.stats.selective_depth),
        nodes: Some(result.stats.total_nodes()),
        quiescence_nodes: Some(result.stats.quiescence_nodes),
        engine_time_ms: Some(result.elapsed.as_millis() as u64),
        nps: Some(result.nodes_per_second()),
        hash_permille: Some(result.hash_permille),
        pv: (!pv.is_empty()).then_some(pv),
        extra: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent(cancel: SearchControl) -> NativeAgent {
        let config = toml::from_str("name = \"N\"\nhash_mib = 1").unwrap();
        NativeAgent::new(&config, TimingConfig::default(), cancel).unwrap()
    }

    const HOUR: Duration = Duration::from_secs(3_600);

    #[test]
    fn budgets_are_respected_and_reported() {
        let mut agent = agent(SearchControl::new());
        let game = Game::new();
        let limits = MoveLimits {
            budget: Budget::Nodes(5_000),
            watchdog: HOUR,
        };
        let info = agent.decide(&game, &limits).unwrap().info;
        assert_eq!(info.nodes, Some(5_000));
        assert!(info.quiescence_nodes < info.nodes && info.pv.is_some());
        let limits = MoveLimits {
            budget: Budget::Depth(3),
            watchdog: HOUR,
        };
        assert_eq!(agent.decide(&game, &limits).unwrap().info.depth, Some(3));
    }

    #[test]
    fn new_games_start_without_memory() {
        let mut agent = agent(SearchControl::new());
        let context = GameContext {
            game_id: "g",
            color: rinchess_core::Color::White,
            seed: 0,
            initial_fen: None,
        };
        let limits = MoveLimits {
            budget: Budget::Depth(5),
            watchdog: HOUR,
        };
        let mut nodes = || agent.decide(&Game::new(), &limits).unwrap().info.nodes;
        let cold = nodes();
        assert_ne!(nodes(), cold, "the table is kept during a game");
        agent.new_game(&context).unwrap();
        assert_eq!(
            agent.decide(&Game::new(), &limits).unwrap().info.nodes,
            cold
        );
    }

    #[test]
    fn hanging_searches_are_ended() {
        let mut agent = agent(SearchControl::new());
        let limits = MoveLimits {
            budget: Budget::Depth(100),
            watchdog: Duration::from_millis(20),
        };
        let error = agent.decide(&Game::new(), &limits).unwrap_err();
        assert_eq!(error.kind, FailureKind::SearchTimeout);
    }

    #[test]
    fn cancellation_is_permanent() {
        let cancel = SearchControl::new();
        let mut agent = agent(cancel.clone());
        cancel.stop();
        let limits = MoveLimits {
            budget: Budget::Depth(100),
            watchdog: HOUR,
        };
        assert_eq!(
            agent.decide(&Game::new(), &limits).unwrap_err().kind,
            FailureKind::Cancelled
        );
    }

    #[test]
    fn mates_are_counted_in_moves() {
        let mut agent = agent(SearchControl::new());
        let fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1";
        let game = Game::from_position(rinchess_core::Position::from_fen(fen).unwrap());
        let limits = MoveLimits {
            budget: Budget::Depth(3),
            watchdog: HOUR,
        };
        let info = agent.decide(&game, &limits).unwrap().info;
        assert_eq!(info.evaluation.unwrap().value, EvaluationValue::Mate(1));
    }
}
