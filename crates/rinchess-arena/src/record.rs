//! Game records: the authoritative result of an experiment.

use crate::agent::{FailureKind, MoveInfo};
use crate::openings::Opening;
use rinchess_core::{Color, DrawClaim, Game, Outcome};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The version of the record format.
pub const RECORD_SCHEMA_VERSION: u32 = 1;

/// The result in the notation of PGN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameResult {
    /// White won.
    #[serde(rename = "1-0")]
    WhiteWins,
    /// Black won.
    #[serde(rename = "0-1")]
    BlackWins,
    /// A draw under the rules of chess.
    #[serde(rename = "1/2-1/2")]
    Draw,
    /// No result, because the game was cut off.
    #[serde(rename = "*")]
    Unfinished,
}

impl GameResult {
    /// Returns the result of a game won by one color.
    pub const fn win(color: Color) -> Self {
        match color {
            Color::White => Self::WhiteWins,
            Color::Black => Self::BlackWins,
        }
    }

    /// Returns the PGN notation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WhiteWins => "1-0",
            Self::BlackWins => "0-1",
            Self::Draw => "1/2-1/2",
            Self::Unfinished => "*",
        }
    }
}

impl From<Outcome> for GameResult {
    fn from(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Win(color) => Self::win(color),
            Outcome::Draw => Self::Draw,
        }
    }
}

impl fmt::Display for GameResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Why a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EndReason {
    /// Checkmate.
    Checkmate,
    /// Stalemate.
    Stalemate,
    /// Neither side can checkmate.
    DeadPosition,
    /// Automatic draw.
    FivefoldRepetition,
    /// Automatic draw.
    SeventyFiveMoveRule,
    /// Claimed draw.
    ThreefoldRepetition,
    /// Claimed draw.
    FiftyMoveRule,
    /// A player gave up.
    Resignation,
    /// A player exceeded the time budget.
    TimeForfeit,
    /// A player made an illegal move or an unjustified claim.
    IllegalMove,
    /// An engine process ended during the game.
    EngineCrash,
    /// An engine violated its protocol.
    ProtocolFailure,
    /// An engine without a time budget searched too long, but obeyed `stop`.
    SearchTimeout,
    /// An engine did not react any more.
    Unresponsive,
    /// The configured maximum length was reached.
    MaxPlies,
}

/// What kind of result a game has, which decides how statistics treat it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EndClass {
    /// Decided by the rules of chess, including resignation.
    Regular,
    /// Lost by breaking the rules of the competition.
    Forfeit,
    /// Lost by a technical failure of an engine.
    EngineFailure,
    /// Cut off without a result.
    CutOff,
}

impl EndReason {
    /// All reasons.
    pub const ALL: [Self; 15] = [
        Self::Checkmate,
        Self::Stalemate,
        Self::DeadPosition,
        Self::FivefoldRepetition,
        Self::SeventyFiveMoveRule,
        Self::ThreefoldRepetition,
        Self::FiftyMoveRule,
        Self::Resignation,
        Self::TimeForfeit,
        Self::IllegalMove,
        Self::EngineCrash,
        Self::ProtocolFailure,
        Self::SearchTimeout,
        Self::Unresponsive,
        Self::MaxPlies,
    ];

    /// Returns the kind of result.
    pub const fn class(self) -> EndClass {
        match self {
            Self::TimeForfeit | Self::IllegalMove => EndClass::Forfeit,
            Self::EngineCrash
            | Self::ProtocolFailure
            | Self::SearchTimeout
            | Self::Unresponsive => EndClass::EngineFailure,
            Self::MaxPlies => EndClass::CutOff,
            _ => EndClass::Regular,
        }
    }

    /// Returns the name used in records.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checkmate => "checkmate",
            Self::Stalemate => "stalemate",
            Self::DeadPosition => "dead-position",
            Self::FivefoldRepetition => "fivefold-repetition",
            Self::SeventyFiveMoveRule => "seventy-five-move-rule",
            Self::ThreefoldRepetition => "threefold-repetition",
            Self::FiftyMoveRule => "fifty-move-rule",
            Self::Resignation => "resignation",
            Self::TimeForfeit => "time-forfeit",
            Self::IllegalMove => "illegal-move",
            Self::EngineCrash => "engine-crash",
            Self::ProtocolFailure => "protocol-failure",
            Self::SearchTimeout => "search-timeout",
            Self::Unresponsive => "unresponsive",
            Self::MaxPlies => "max-plies",
        }
    }
}

impl From<rinchess_core::Termination> for EndReason {
    fn from(termination: rinchess_core::Termination) -> Self {
        use rinchess_core::Termination;
        match termination {
            Termination::Checkmate { .. } => Self::Checkmate,
            Termination::Stalemate => Self::Stalemate,
            Termination::DeadPosition => Self::DeadPosition,
            Termination::FivefoldRepetition => Self::FivefoldRepetition,
            Termination::SeventyFiveMoveRule => Self::SeventyFiveMoveRule,
            Termination::ThreefoldRepetition => Self::ThreefoldRepetition,
            Termination::FiftyMoveRule => Self::FiftyMoveRule,
        }
    }
}

impl fmt::Display for EndReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A completed game. Contains everything needed to replay it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameRecord {
    /// The version of the record format.
    pub schema_version: u32,
    /// The experiment that the game belongs to.
    pub experiment_id: String,
    /// The identifier in the schedule.
    pub game_id: String,
    /// The identifier shared by both games of an opening pair.
    pub pair_id: Option<String>,
    /// The round, from 1.
    pub round: u32,
    /// The opening's identifier in the suite.
    pub opening_id: String,
    /// When the game started, in UTC.
    pub started_at: String,
    /// The player of the white pieces.
    pub white: SideRecord,
    /// The player of the black pieces.
    pub black: SideRecord,
    /// The position before the first opening move.
    pub initial_fen: String,
    /// The opening moves in UCI notation, separated by spaces.
    pub opening_moves: String,
    /// The moves played by the engines, likewise.
    pub moves: String,
    /// The number of moves played by the engines.
    pub plies: u32,
    /// The result.
    pub result: GameResult,
    /// Why the game ended.
    pub reason: EndReason,
    /// The draw claim that ended the game.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim: Option<ClaimRecord>,
    /// What went wrong, unless the game ended regularly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<FailureRecord>,
    /// The duration of the game without its preparation, in microseconds.
    pub duration_us: u64,
    /// The time of every decision in microseconds, as measured by the arena. If
    /// a decision ended the game without a move, there is one more than moves.
    pub elapsed_us: Vec<u64>,
    /// What the engines reported about each decision, if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<AnalysisRecord>,
}

/// One player in a record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SideRecord {
    /// The participant's name.
    pub engine: String,
    /// The fingerprint of the engine's identity, whose details are in the
    /// manifest.
    pub fingerprint: String,
    /// The random seed.
    pub seed: u64,
    /// The time left on the clock, if there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_ms: Option<u64>,
    /// Sums over all decisions.
    pub totals: SideTotals,
}

/// Sums over the decisions of one player. A sum only covers decisions for which
/// the engine reported a value, so its count may be smaller than `decisions`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SideTotals {
    /// The number of decisions.
    pub decisions: u32,
    /// The time used, as measured by the arena.
    pub time_us: u64,
    /// The decisions with a node count.
    pub node_reports: u32,
    /// The sum of these node counts.
    pub nodes: u64,
    /// The decisions with a depth.
    pub depth_reports: u32,
    /// The sum of these depths.
    pub depth_sum: u64,
}

impl SideTotals {
    /// Adds one decision.
    pub fn add(&mut self, elapsed_us: u64, info: &MoveInfo) {
        self.decisions += 1;
        self.time_us += elapsed_us;
        if let Some(nodes) = info.nodes {
            self.node_reports += 1;
            self.nodes = self.nodes.saturating_add(nodes);
        }
        if let Some(depth) = info.depth {
            self.depth_reports += 1;
            self.depth_sum += u64::from(depth);
        }
    }

    /// Adds the sums of another game.
    pub fn merge(&mut self, other: &Self) {
        self.decisions += other.decisions;
        self.time_us += other.time_us;
        self.node_reports += other.node_reports;
        self.nodes = self.nodes.saturating_add(other.nodes);
        self.depth_reports += other.depth_reports;
        self.depth_sum += other.depth_sum;
    }
}

/// A draw claim that ended a game.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaimRecord {
    /// `white`, `black`, or `arena`.
    pub by: String,
    /// The move that was declared but not played.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intended_move: Option<String>,
}

/// What went wrong in a game.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailureRecord {
    /// `white` or `black`.
    pub side: String,
    /// The kind of failure, if the agent reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<FailureKind>,
    /// An explanation for people.
    pub message: String,
}

/// What the engines reported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnalysisRecord {
    /// Always `side-to-move`: evaluations are from the point of view of the
    /// engine that made the decision.
    pub perspective: String,
    /// One entry per decision.
    pub decisions: Vec<DecisionRecord>,
}

/// What an engine reported about one decision.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionRecord {
    /// The Zobrist hash of the position in hexadecimal.
    pub position_hash: String,
    /// The time left after the decision, if there is a clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_ms: Option<u64>,
    /// The reported information.
    #[serde(flatten)]
    pub info: MoveInfo,
}

impl GameRecord {
    /// Returns the player of a color.
    pub const fn side(&self, color: Color) -> &SideRecord {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }

    /// Returns the start of the game.
    pub fn opening(&self) -> Opening {
        Opening {
            id: self.opening_id.clone(),
            name: self.opening_id.clone(),
            category: None,
            fen: Some(self.initial_fen.clone()),
            moves: self.opening_moves.clone(),
        }
    }

    /// Plays the game again and verifies that it could end as recorded.
    ///
    /// # Errors
    ///
    /// Describes the first inconsistency.
    pub fn replay(&self) -> Result<Game, String> {
        let mut game = self.opening().game()?;
        for text in self.moves.split_whitespace() {
            game.play_uci(text)
                .map_err(|error| format!("{text}: {error}"))?;
        }
        let plies = self.moves.split_whitespace().count();
        if plies != self.plies as usize {
            return Err(format!("{plies} moves, but {} plies", self.plies));
        }
        let decisions = self.white.totals.decisions + self.black.totals.decisions;
        if self.elapsed_us.len() != decisions as usize
            || !(plies..=plies + 1).contains(&self.elapsed_us.len())
        {
            return Err("the number of decisions does not match the moves".to_owned());
        }
        if let Some(analysis) = &self.analysis
            && analysis.decisions.len() != self.elapsed_us.len()
        {
            return Err("the analysis does not match the moves".to_owned());
        }
        let claim = match self.reason {
            EndReason::ThreefoldRepetition => Some(DrawClaim::ThreefoldRepetition),
            EndReason::FiftyMoveRule => Some(DrawClaim::FiftyMoveRule),
            _ => None,
        };
        if claim.is_some() != self.claim.is_some() {
            return Err("the claim does not match the reason".to_owned());
        }
        if let (Some(claim), Some(record)) = (claim, &self.claim) {
            match &record.intended_move {
                Some(text) => {
                    let mv = game
                        .position()
                        .parse_uci(text)
                        .map_err(|error| error.to_string())?;
                    game.claim_draw_with(claim, mv)
                }
                None => game.claim_draw(claim),
            }
            .map_err(|error| error.to_string())?;
        }
        let mover = game.position().side_to_move();
        let expected = match (game.termination(), self.reason) {
            (Some(termination), reason) if EndReason::from(termination) == reason => {
                termination.outcome().into()
            }
            (Some(termination), reason) => {
                return Err(format!("{termination}, but recorded as {reason}"));
            }
            (None, EndReason::MaxPlies) => GameResult::Unfinished,
            (None, EndReason::TimeForfeit) => time_forfeit_result(&game, mover),
            (None, reason)
                if reason.class() != EndClass::Regular || reason == EndReason::Resignation =>
            {
                GameResult::win(!mover)
            }
            (None, reason) => return Err(format!("the final position is not {reason}")),
        };
        if expected != self.result {
            return Err(format!(
                "the result should be {expected}, not {}",
                self.result
            ));
        }
        Ok(game)
    }
}

/// Returns the result if a player has exceeded the time. The opponent does not
/// win with a bare king, which can never checkmate (FIDE Laws, article 6.9).
pub fn time_forfeit_result(game: &Game, loser: Color) -> GameResult {
    if game.position().occupied_by(!loser).count() == 1 {
        GameResult::Draw
    } else {
        GameResult::win(!loser)
    }
}
