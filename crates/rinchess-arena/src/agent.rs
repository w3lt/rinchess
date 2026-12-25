//! The interface between the arena and whatever chooses moves.

use rinchess_core::{Color, DrawClaim, Game, Move};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

/// A participant in one game at a time.
///
/// An agent belongs to one worker thread and is never shared, so it may keep
/// any state it likes between the moves of a game. [`new_game`](Self::new_game)
/// must reset everything that could affect the next game.
///
/// Agents only propose. The arena validates every move and claim, keeps the
/// clock, and decides how games end.
pub trait Agent {
    /// Returns the participant's name.
    fn name(&self) -> &str;

    /// Prepares for a new game. Not counted as playing time.
    ///
    /// # Errors
    ///
    /// Any failure here makes the game void instead of lost, because it has not
    /// begun.
    fn new_game(&mut self, context: &GameContext<'_>) -> Result<(), AgentError>;

    /// Decides what to do for the side to move. The clock runs from the call to
    /// the return of this function.
    ///
    /// # Errors
    ///
    /// Any failure here ends the game.
    fn decide(&mut self, game: &Game, limits: &MoveLimits) -> Result<AgentDecision, AgentError>;

    /// Returns recent communication or other help for investigating a failure.
    fn diagnostics(&self) -> String {
        String::new()
    }
}

/// What an agent learns about a game before it starts.
#[derive(Clone, Copy, Debug)]
pub struct GameContext<'a> {
    /// The identifier in the schedule.
    pub game_id: &'a str,
    /// The color the agent plays.
    pub color: Color,
    /// The seed for all random choices.
    pub seed: u64,
    /// The position before the first move of the game, or `None` for the
    /// initial position. The opening moves are part of the [`Game`].
    pub initial_fen: Option<&'a str>,
}

/// The constraints for one decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveLimits {
    /// What the agent may use.
    pub budget: Budget,
    /// When an agent counts as hanging. Always later than the time budget.
    pub watchdog: Duration,
}

/// What an agent may use for one decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
    /// A search depth.
    Depth(u32),
    /// A number of nodes.
    Nodes(u64),
    /// A time for this move.
    Movetime(Duration),
    /// A game clock.
    Clock {
        /// The clock of the side to move.
        own: ClockState,
        /// The opponent's clock, unless it has another kind of budget.
        opponent: Option<ClockState>,
    },
}

/// The clock of one player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockState {
    /// The time left.
    pub remaining: Duration,
    /// The time added after each completed move.
    pub increment: Duration,
}

/// What an agent wants to do, and what it knows about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentDecision {
    /// The action.
    pub action: Action,
    /// Optional information for the record.
    pub info: MoveInfo,
}

/// An action of the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Play a move.
    Play(Move),
    /// Claim a draw in the current position.
    ClaimDraw(DrawClaim),
    /// Claim a draw by declaring a move.
    ClaimDrawWith(DrawClaim, Move),
    /// Give up.
    Resign,
}

/// What an agent reports about a decision. Everything it does not report is
/// `None`, never a guess.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveInfo {
    /// The value from the point of view of the side to move.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluation: Option<Evaluation>,
    /// The last depth with a result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<u32>,
    /// The greatest depth reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selective_depth: Option<u32>,
    /// Nodes as counted by the engine. For UCI engines, this is the last number
    /// they sent, which may not include the end of the search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nodes: Option<u64>,
    /// The part of `nodes` visited by quiescence search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quiescence_nodes: Option<u64>,
    /// The search time according to the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_time_ms: Option<u64>,
    /// Nodes per second according to the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nps: Option<u64>,
    /// The occupancy of the transposition table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_permille: Option<u32>,
    /// The expected line in UCI notation, separated by spaces.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pv: Option<String>,
    /// Other values that some engines report, such as `wdl`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, String>,
}

/// The value of a position for the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evaluation {
    /// The value.
    #[serde(flatten)]
    pub value: EvaluationValue,
    /// Set if the search only proved a bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<Bound>,
}

/// The unit of an evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvaluationValue {
    /// Centipawns, on the engine's own scale.
    #[serde(rename = "cp")]
    Centipawns(i32),
    /// Moves until mate, negative if the side to move is mated.
    #[serde(rename = "mate")]
    Mate(i32),
}

/// Which side of a value the truth is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Bound {
    /// The true value is at least the given one.
    Lower,
    /// The true value is at most the given one.
    Upper,
}

/// Why an agent could not decide.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentError {
    /// The kind of failure, which determines the consequences.
    pub kind: FailureKind,
    /// An explanation for people.
    pub message: String,
}

/// The kinds of failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FailureKind {
    /// The engine could not be started or configured.
    Startup,
    /// The process ended or closed its output.
    Crash,
    /// The engine sent something that is not valid in its protocol.
    Protocol,
    /// The engine named a move that is well formed but not legal.
    IllegalMove,
    /// The engine only answered when it was told to stop.
    SearchTimeout,
    /// The engine did not answer at all.
    Unresponsive,
    /// A fault in the arena itself.
    Internal,
    /// The experiment is being interrupted.
    Cancelled,
}

impl AgentError {
    /// Creates an error.
    pub fn new(kind: FailureKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for AgentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AgentError {}
