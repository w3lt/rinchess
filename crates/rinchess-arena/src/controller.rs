//! The authoritative conduct of a single game.
//!
//! The controller owns the [`Game`]. Agents see it and propose actions; whether
//! a move is legal, a claim is justified, time has run out, or the game is over
//! is decided here and nowhere else.

use crate::agent::{Action, Agent, AgentError, FailureKind, GameContext};
use crate::clock::GameClock;
use crate::config::{Analysis, DrawPolicy, ExperimentConfig, LimitConfig};
use crate::environment::utc_now;
use crate::openings::Opening;
use crate::record::{
    AnalysisRecord, ClaimRecord, DecisionRecord, EndReason, FailureRecord, GameRecord, GameResult,
    RECORD_SCHEMA_VERSION, SideRecord, SideTotals, time_forfeit_result,
};
use crate::schedule::ScheduledGame;
use rinchess_core::{Color, DrawClaim, Game, Move, Outcome};
use rinchess_search::SearchControl;
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// The order in which claims are tried, the same for everyone.
const CLAIMS: [DrawClaim; 2] = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule];

/// Everything that defines one game.
#[derive(Clone, Copy, Debug)]
pub struct GameSetup<'a> {
    /// The name of the experiment, for the record.
    pub experiment_id: &'a str,
    /// The entry in the schedule.
    pub game: &'a ScheduledGame,
    /// The opening the entry refers to.
    pub opening: &'a Opening,
    /// The rules.
    pub config: &'a ExperimentConfig,
    /// The budgets of White and Black.
    pub limits: [LimitConfig; 2],
    /// The fingerprints of White and Black.
    pub fingerprints: [&'a str; 2],
}

/// What became of a scheduled game.
#[derive(Clone, Debug)]
pub enum Played {
    /// The game has a result, possibly a forfeit.
    Finished {
        /// The record.
        record: Box<GameRecord>,
        /// Help for investigating a failure, if there was one.
        diagnostics: Option<String>,
    },
    /// The game could not be held. It has no result and may be tried again.
    Void {
        /// The reason.
        failure: VoidGame,
        /// Help for investigating the failure.
        diagnostics: Option<String>,
    },
    /// The experiment was interrupted. The game will be played from the start.
    Cancelled,
}

/// A game that could not be held.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoidGame {
    /// The identifier in the schedule.
    pub game_id: String,
    /// The participant that failed, if any.
    pub engine: Option<String>,
    /// The kind of failure.
    pub kind: FailureKind,
    /// An explanation for people.
    pub message: String,
    /// When it happened, in UTC.
    pub time: String,
}

impl VoidGame {
    /// Creates the description of a failure that happened just now.
    pub fn new(game_id: &str, engine: Option<&str>, error: &AgentError) -> Self {
        Self {
            game_id: game_id.to_owned(),
            engine: engine.map(str::to_owned),
            kind: error.kind,
            message: bounded(&error.message),
            time: utc_now(),
        }
    }
}

/// How a game ended.
struct Ending {
    result: GameResult,
    reason: EndReason,
    claim: Option<ClaimRecord>,
    failure: Option<FailureRecord>,
}

impl Ending {
    const fn new(result: GameResult, reason: EndReason) -> Self {
        Self {
            result,
            reason,
            claim: None,
            failure: None,
        }
    }

    /// The side to move loses because something went wrong.
    fn failed(
        result: GameResult,
        reason: EndReason,
        side: Color,
        kind: Option<FailureKind>,
        message: &str,
    ) -> Self {
        let failure = FailureRecord {
            side: side.to_string(),
            kind,
            message: bounded(message),
        };
        Self {
            failure: Some(failure),
            ..Self::new(result, reason)
        }
    }

    /// The core ended the game.
    fn by_rules(game: &Game) -> Option<Self> {
        let termination = game.termination()?;
        let result = match termination.outcome() {
            Outcome::Win(color) => GameResult::win(color),
            Outcome::Draw => GameResult::Draw,
        };
        Some(Self::new(result, termination.into()))
    }

    /// A draw claim was accepted.
    fn by_claim(game: &Game, by: String, intended: Option<Move>) -> Option<Self> {
        let claim = ClaimRecord {
            by,
            intended_move: intended.map(|mv| mv.to_string()),
        };
        Some(Self {
            claim: Some(claim),
            ..Self::by_rules(game)?
        })
    }
}

/// Plays one game.
pub fn play<'a>(
    setup: &GameSetup<'_>,
    white: &'a mut dyn Agent,
    black: &'a mut dyn Agent,
    cancel: &SearchControl,
) -> Played {
    let mut agents = [white, black];
    let scheduled = setup.game;
    let mut game = match setup.opening.game() {
        Ok(game) => game,
        Err(message) => {
            let error = AgentError::new(FailureKind::Internal, message);
            return Played::Void {
                failure: VoidGame::new(&scheduled.id, None, &error),
                diagnostics: None,
            };
        }
    };
    let seeds = [scheduled.white_seed, scheduled.black_seed];
    for color in Color::ALL {
        let agent = &mut agents[color.index()];
        let context = GameContext {
            game_id: &scheduled.id,
            color,
            seed: seeds[color.index()],
            initial_fen: setup.opening.fen.as_deref(),
        };
        if let Err(error) = agent.new_game(&context) {
            if error.kind == FailureKind::Cancelled || cancel.is_stopped() {
                return Played::Cancelled;
            }
            return Played::Void {
                failure: VoidGame::new(&scheduled.id, Some(agent.name()), &error),
                diagnostics: Some(agent.diagnostics()),
            };
        }
    }

    let config = setup.config;
    let opening_plies = game.moves().len();
    let mut clock = GameClock::new(setup.limits, config.timing, config.process);
    let mut totals = [SideTotals::default(); 2];
    let mut elapsed_us = Vec::new();
    let mut decisions = Vec::new();
    let mut diagnostics = None;
    let started_at = utc_now();
    let start = Instant::now();
    let ending = loop {
        if let Some(ending) = ending_before_move(&mut game, opening_plies, config) {
            break ending;
        }
        if cancel.is_stopped() {
            return Played::Cancelled;
        }
        let color = game.position().side_to_move();
        let position_hash = format!("{:016x}", game.position().zobrist_hash());
        let limits = clock.move_limits(color);
        let agent = &mut agents[color.index()];

        let asked = Instant::now();
        let decision = agent.decide(&game, &limits);
        let elapsed = asked.elapsed();

        let is_late = clock.is_late(color, elapsed);
        let (action, info) = match decision {
            Ok(decision) => (Ok(decision.action), decision.info),
            Err(error) if error.kind == FailureKind::Cancelled => return Played::Cancelled,
            Err(error) => {
                diagnostics = Some(agent.diagnostics());
                (Err(error), Default::default())
            }
        };
        let ending = match action {
            Ok(action) if !is_late => act(&mut game, action, config.tournament.draw_policy),
            Ok(_) => Some(late(&game, color, elapsed)),
            Err(error) => match failure(&game, color, &error, is_late) {
                Ok(ending) => Some(ending),
                // A fault of the arena must not count against the engine.
                Err(()) => {
                    return Played::Void {
                        failure: VoidGame::new(&scheduled.id, Some(agent.name()), &error),
                        diagnostics,
                    };
                }
            },
        };
        let has_moved = game.position().side_to_move() != color;
        clock.charge_move(color, elapsed, has_moved);
        let micros = elapsed.as_micros() as u64;
        totals[color.index()].add(micros, &info);
        elapsed_us.push(micros);
        if config.recording.analysis != Analysis::Off {
            let mut info = info;
            if config.recording.analysis == Analysis::Compact {
                info.pv = None;
            }
            let remaining_ms = clock.remaining(color).map(|time| time.as_millis() as u64);
            decisions.push(DecisionRecord {
                position_hash,
                remaining_ms,
                info,
            });
        }
        if let Some(ending) = ending {
            break ending;
        }
    };

    let side = |color: Color| SideRecord {
        engine: agents[color.index()].name().to_owned(),
        fingerprint: setup.fingerprints[color.index()].to_owned(),
        seed: seeds[color.index()],
        remaining_ms: clock.remaining(color).map(|time| time.as_millis() as u64),
        totals: totals[color.index()],
    };
    let moves: Vec<String> = game
        .moves()
        .skip(opening_plies)
        .map(|mv| mv.to_string())
        .collect();
    let record = GameRecord {
        schema_version: RECORD_SCHEMA_VERSION,
        experiment_id: setup.experiment_id.to_owned(),
        game_id: scheduled.id.clone(),
        pair_id: scheduled.pair_id.clone(),
        round: scheduled.round,
        opening_id: scheduled.opening_id.clone(),
        started_at,
        white: side(Color::White),
        black: side(Color::Black),
        initial_fen: setup.opening.initial_fen().to_owned(),
        opening_moves: setup
            .opening
            .moves
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" "),
        plies: moves.len() as u32,
        moves: moves.join(" "),
        result: ending.result,
        reason: ending.reason,
        claim: ending.claim,
        failure: ending.failure,
        duration_us: start.elapsed().as_micros() as u64,
        elapsed_us,
        analysis: (config.recording.analysis != Analysis::Off).then(|| AnalysisRecord {
            perspective: "side-to-move".to_owned(),
            decisions,
        }),
    };
    Played::Finished {
        record: Box::new(record),
        diagnostics,
    }
}

/// Ends the game if that does not depend on the next decision.
fn ending_before_move(
    game: &mut Game,
    opening_plies: usize,
    config: &ExperimentConfig,
) -> Option<Ending> {
    if let Some(ending) = Ending::by_rules(game) {
        return Some(ending);
    }
    if config.tournament.draw_policy == DrawPolicy::AutoClaim {
        for claim in CLAIMS {
            if game.claim_draw(claim).is_ok() {
                return Ending::by_claim(game, "arena".to_owned(), None);
            }
        }
    }
    let plies = game.moves().len() - opening_plies;
    config
        .tournament
        .max_plies
        .is_some_and(|limit| plies >= limit as usize)
        .then(|| Ending::new(GameResult::Unfinished, EndReason::MaxPlies))
}

/// Carries out a decision that was made in time. Returns how it ended the game,
/// unless that follows from the new position.
fn act(game: &mut Game, action: Action, policy: DrawPolicy) -> Option<Ending> {
    let color = game.position().side_to_move();
    let is_strict = policy == DrawPolicy::Strict;
    let violation = |message: String| {
        let result = GameResult::win(!color);
        let kind = Some(FailureKind::IllegalMove);
        Some(Ending::failed(
            result,
            EndReason::IllegalMove,
            color,
            kind,
            &message,
        ))
    };
    match action {
        // Automatic claims concern positions on the board. Declaring a move
        // then means playing it: the claim follows, for either player alike.
        Action::ClaimDrawWith(_, mv) if !is_strict => act(game, Action::Play(mv), policy),
        Action::Play(mv) => match game.play(mv) {
            Ok(()) => None,
            Err(error) => violation(format!("{mv}: {error}")),
        },
        Action::ClaimDraw(claim) => match game.claim_draw(claim) {
            Ok(()) => Ending::by_claim(game, color.to_string(), None),
            Err(error) => violation(format!("unjustified claim: {error}")),
        },
        Action::ClaimDrawWith(claim, mv) => match game.claim_draw_with(claim, mv) {
            Ok(()) => Ending::by_claim(game, color.to_string(), Some(mv)),
            Err(error) => violation(format!("unjustified claim with {mv}: {error}")),
        },
        Action::Resign => Some(Ending::new(GameResult::win(!color), EndReason::Resignation)),
    }
}

fn late(game: &Game, color: Color, elapsed: std::time::Duration) -> Ending {
    let message = format!("the decision took {} ms", elapsed.as_millis());
    let result = time_forfeit_result(game, color);
    Ending::failed(result, EndReason::TimeForfeit, color, None, &message)
}

/// Determines the consequence of an agent's failure. Returns an error if the
/// agent is not to blame.
fn failure(game: &Game, color: Color, error: &AgentError, is_late: bool) -> Result<Ending, ()> {
    let reason = match error.kind {
        // The engine works, but was too slow for its clock.
        FailureKind::SearchTimeout if is_late => EndReason::TimeForfeit,
        FailureKind::SearchTimeout => EndReason::SearchTimeout,
        FailureKind::Unresponsive => EndReason::Unresponsive,
        FailureKind::Crash => EndReason::EngineCrash,
        FailureKind::Protocol => EndReason::ProtocolFailure,
        FailureKind::IllegalMove => EndReason::IllegalMove,
        FailureKind::Startup | FailureKind::Internal | FailureKind::Cancelled => return Err(()),
    };
    let result = match reason {
        EndReason::TimeForfeit => time_forfeit_result(game, color),
        _ => GameResult::win(!color),
    };
    Ok(Ending::failed(
        result,
        reason,
        color,
        Some(error.kind),
        &error.message,
    ))
}

/// Limits text of unknown origin that ends up in records.
pub(crate) fn bounded(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(500)
        .collect()
}
