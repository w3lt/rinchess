//! One episode: a game with a defined start, end, and reward.
//!
//! [`rinchess_core::Game`] decides what is legal and how a game ends. This
//! module only adds what an episode needs beyond that: a policy for draws that
//! must be claimed, an optional limit of the length, and rewards.

use crate::encode::{Board, MAX_HISTORY, board};
use crate::record::MoveCode;
use rinchess_core::{
    ClaimError, Color, DrawClaim, Game, Move, Outcome, PlayError, Position, Termination,
};
use std::collections::VecDeque;
use std::fmt;

/// The order in which claims are tried, the same as in the arena.
pub const CLAIMS: [DrawClaim; 2] = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule];

/// What happens with draws that a player has to claim.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DrawPolicy {
    /// The environment claims as soon as the position on the board allows it,
    /// like `auto-claim` in the arena. Moves that would only allow a claim are
    /// not anticipated.
    #[default]
    AutoClaim,
    /// Claims are separate actions of the player to move, like `strict` in the
    /// arena.
    ExplicitClaim,
}

/// The rules of an episode beyond those of chess.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpisodeRules {
    /// How draws are claimed.
    pub draw_policy: DrawPolicy,
    /// The number of moves after which an unfinished episode is truncated. Moves
    /// before the start of the episode do not count.
    pub max_plies: Option<u32>,
}

/// An action of the player to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpisodeAction {
    /// Play a move.
    Play(Move),
    /// Claim a draw in the current position.
    Claim(DrawClaim),
    /// Claim a draw by declaring a move, which is not played.
    ClaimWith(DrawClaim, Move),
}

impl fmt::Display for EpisodeAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = |claim: &DrawClaim| match claim {
            DrawClaim::ThreefoldRepetition => "threefold-repetition",
            DrawClaim::FiftyMoveRule => "fifty-move-rule",
        };
        match self {
            Self::Play(mv) => write!(f, "{mv}"),
            Self::Claim(claim) => write!(f, "claim:{}", name(claim)),
            Self::ClaimWith(claim, mv) => write!(f, "claim:{}:{mv}", name(claim)),
        }
    }
}

/// Why an episode ended. The numbers are part of the tensor contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum EndReason {
    /// Checkmate.
    Checkmate = 1,
    /// Stalemate.
    Stalemate = 2,
    /// Neither side can checkmate, as far as material shows it.
    DeadPosition = 3,
    /// Automatic draw.
    FivefoldRepetition = 4,
    /// Automatic draw.
    SeventyFiveMoveRule = 5,
    /// Claimed draw.
    ThreefoldRepetition = 6,
    /// Claimed draw.
    FiftyMoveRule = 7,
    /// The limit of the length was reached. Not a result of the game.
    MaxPlies = 8,
}

impl EndReason {
    /// All reasons, in the order of their numbers, which begin with 1.
    pub const ALL: [Self; 8] = [
        Self::Checkmate,
        Self::Stalemate,
        Self::DeadPosition,
        Self::FivefoldRepetition,
        Self::SeventyFiveMoveRule,
        Self::ThreefoldRepetition,
        Self::FiftyMoveRule,
        Self::MaxPlies,
    ];

    /// Returns the name, the same as in the records of the arena.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Checkmate => "checkmate",
            Self::Stalemate => "stalemate",
            Self::DeadPosition => "dead-position",
            Self::FivefoldRepetition => "fivefold-repetition",
            Self::SeventyFiveMoveRule => "seventy-five-move-rule",
            Self::ThreefoldRepetition => "threefold-repetition",
            Self::FiftyMoveRule => "fifty-move-rule",
            Self::MaxPlies => "max-plies",
        }
    }
}

impl From<Termination> for EndReason {
    fn from(termination: Termination) -> Self {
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

/// The state of an episode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The player to move has to act.
    Active,
    /// The game is over. There is no next state.
    Terminated(EndReason),
    /// The episode was cut off. The game could go on, so the final state has a
    /// value that must be estimated, and it keeps its legal actions.
    Truncated,
}

impl Status {
    /// Returns why the episode ended.
    pub const fn reason(self) -> Option<EndReason> {
        match self {
            Self::Active => None,
            Self::Terminated(reason) => Some(reason),
            Self::Truncated => Some(EndReason::MaxPlies),
        }
    }
}

/// What an action led to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    /// The player who acted, and whom the reward belongs to.
    pub actor: Color,
    /// 1 if the actor won with this action, otherwise 0. See [`reward`].
    pub reward: f32,
    /// The state of the episode afterwards.
    pub status: Status,
}

/// Returns the reward of a result for one player: 1, 0, or -1.
///
/// Nobody loses by an own legal action, so -1 never occurs in a [`Transition`].
/// The loser of a checkmate has no action any more. A learner sees the loss
/// through the opponent's reward: `r - γ · V(next)` with the opponent to move.
pub fn reward(outcome: Option<Outcome>, player: Color) -> f32 {
    match outcome {
        Some(Outcome::Win(winner)) if winner == player => 1.0,
        Some(Outcome::Win(_)) => -1.0,
        Some(Outcome::Draw) | None => 0.0,
    }
}

/// Why an episode cannot start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartError {
    /// The position is not valid.
    Position(String),
    /// A move of the prefix is not legal.
    Move {
        /// Its place, from 0.
        ply: usize,
        /// What is wrong.
        problem: String,
    },
    /// The game is already over, so there is nothing to decide.
    Terminal(EndReason),
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Position(problem) => write!(f, "invalid position: {problem}"),
            Self::Move { ply, problem } => write!(f, "move {ply} of the prefix: {problem}"),
            Self::Terminal(reason) => write!(f, "the start is terminal: {reason}"),
        }
    }
}

impl std::error::Error for StartError {}

/// Why an action was rejected. The episode is unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActError {
    /// The episode has ended.
    Ended(EndReason),
    /// The move is illegal.
    Play(PlayError),
    /// The claim is not justified.
    Claim(ClaimError),
    /// Claims are made by the environment.
    ClaimsAreAutomatic,
}

impl fmt::Display for ActError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ended(reason) => write!(f, "the episode has ended: {reason}"),
            Self::Play(error) => error.fmt(f),
            Self::Claim(error) => error.fmt(f),
            Self::ClaimsAreAutomatic => f.write_str("draws are claimed automatically"),
        }
    }
}

impl std::error::Error for ActError {}

/// Where an episode starts: a position and the moves that were played from it.
///
/// The moves belong to the history. They count for repetitions and appear in
/// history frames, but not in the length of the episode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EpisodeStart {
    /// The position before the first move of the prefix.
    pub position: Position,
    /// The prefix.
    pub moves: Vec<Move>,
}

impl EpisodeStart {
    /// Returns the start of an ordinary game.
    pub fn standard() -> Self {
        Self {
            position: Position::startpos(),
            moves: Vec::new(),
        }
    }

    /// Reads a FEN, or the standard position if there is none, and moves in UCI
    /// notation separated by spaces.
    ///
    /// # Errors
    ///
    /// Fails if the FEN is invalid, a move is illegal, or the prefix goes on
    /// after the end of the game.
    pub fn parse(fen: Option<&str>, moves: &str) -> Result<Self, StartError> {
        let position = match fen {
            Some(fen) => {
                Position::from_fen(fen).map_err(|error| StartError::Position(error.to_string()))?
            }
            None => Position::startpos(),
        };
        let mut game = Game::from_position(position.clone());
        for (ply, text) in moves.split_whitespace().enumerate() {
            game.play_uci(text).map_err(|error| StartError::Move {
                ply,
                problem: format!("{text}: {error}"),
            })?;
        }
        Ok(Self {
            position,
            moves: game.moves().collect(),
        })
    }
}

/// A game being played as an episode.
#[derive(Clone, Debug)]
pub struct Episode {
    game: Game,
    initial: Position,
    rules: EpisodeRules,
    prefix: usize,
    /// The latest positions, newest first.
    frames: VecDeque<Board>,
    status: Status,
}

impl Episode {
    /// Starts an episode.
    ///
    /// # Errors
    ///
    /// Fails if the prefix is illegal, or if the start is already terminal under
    /// the rules, including a draw that would be claimed at once.
    pub fn new(start: &EpisodeStart, rules: EpisodeRules) -> Result<Self, StartError> {
        let episode = Self::new_unchecked(start, rules)?;
        match episode.status {
            Status::Terminated(reason) => Err(StartError::Terminal(reason)),
            _ => Ok(episode),
        }
    }

    /// Starts an episode that may already be over. Useful for debugging: a
    /// terminal episode accepts no action.
    ///
    /// # Errors
    ///
    /// Fails if the prefix is illegal.
    pub fn new_unchecked(start: &EpisodeStart, rules: EpisodeRules) -> Result<Self, StartError> {
        let play =
            |ply: usize, game: &mut Game| game.play(start.moves[ply]).map_err(|e| e.to_string());
        Self::build(start.position.clone(), start.moves.len(), play, rules)
    }

    /// Starts an episode after some moves from the initial position of chess.
    ///
    /// # Errors
    ///
    /// Fails if a move is illegal, or if the start is already terminal under the
    /// rules, including a draw that would be claimed at once.
    pub fn from_codes(moves: &[MoveCode], rules: EpisodeRules) -> Result<Self, StartError> {
        let play = |ply: usize, game: &mut Game| {
            let mv = moves[ply]
                .find(game.position())
                .ok_or("the move is not legal")?;
            game.play(mv).map_err(|error| error.to_string())
        };
        let episode = Self::build(Position::startpos(), moves.len(), play, rules)?;
        match episode.status {
            Status::Terminated(reason) => Err(StartError::Terminal(reason)),
            _ => Ok(episode),
        }
    }

    /// Plays the moves of a prefix with a function and starts an episode there.
    fn build(
        initial: Position,
        prefix: usize,
        mut play: impl FnMut(usize, &mut Game) -> Result<(), String>,
        rules: EpisodeRules,
    ) -> Result<Self, StartError> {
        let mut game = Game::from_position(initial.clone());
        let mut frames = VecDeque::with_capacity(MAX_HISTORY);
        frames.push_front(board(game.position()));
        for ply in 0..prefix {
            play(ply, &mut game).map_err(|problem| StartError::Move { ply, problem })?;
            // Older positions cannot appear in an observation.
            if prefix - ply <= MAX_HISTORY {
                remember(&mut frames, game.position());
            }
        }
        let mut episode = Self {
            game,
            initial,
            rules,
            prefix,
            frames,
            status: Status::Active,
        };
        episode.status = episode.resolve();
        Ok(episode)
    }

    /// Returns the game with its complete history.
    pub fn game(&self) -> &Game {
        &self.game
    }

    /// Returns the position before the first move of the prefix.
    pub fn initial_position(&self) -> &Position {
        &self.initial
    }

    /// Returns the rules.
    pub fn rules(&self) -> EpisodeRules {
        self.rules
    }

    /// Returns the state of the episode.
    pub fn status(&self) -> Status {
        self.status
    }

    /// Returns the number of moves since the start of the episode.
    pub fn plies(&self) -> usize {
        self.game.moves().len() - self.prefix
    }

    /// Returns the number of moves before the start of the episode.
    pub fn prefix_plies(&self) -> usize {
        self.prefix
    }

    /// Returns up to [`MAX_HISTORY`] positions, newest first.
    pub fn frames(&self) -> impl ExactSizeIterator<Item = &Board> {
        self.frames.iter()
    }

    /// Performs an action.
    ///
    /// # Errors
    ///
    /// Fails without changing anything if the episode is over or the action is
    /// not possible.
    pub fn act(&mut self, action: EpisodeAction) -> Result<Transition, ActError> {
        if let Some(reason) = self.status.reason() {
            return Err(ActError::Ended(reason));
        }
        let actor = self.game.position().side_to_move();
        let is_explicit = self.rules.draw_policy == DrawPolicy::ExplicitClaim;
        match action {
            EpisodeAction::Play(mv) => {
                self.game.play(mv).map_err(ActError::Play)?;
                remember(&mut self.frames, self.game.position());
            }
            _ if !is_explicit => return Err(ActError::ClaimsAreAutomatic),
            EpisodeAction::Claim(claim) => {
                self.game.claim_draw(claim).map_err(ActError::Claim)?;
            }
            EpisodeAction::ClaimWith(claim, mv) => {
                self.game
                    .claim_draw_with(claim, mv)
                    .map_err(ActError::Claim)?;
            }
        }
        self.status = self.resolve();
        Ok(Transition {
            actor,
            reward: reward(self.game.outcome(), actor),
            status: self.status,
        })
    }

    /// Determines the state in the same order as the arena: first the rules of
    /// chess, then automatic claims, then the limit of the length.
    fn resolve(&mut self) -> Status {
        if self.game.termination().is_none() && self.rules.draw_policy == DrawPolicy::AutoClaim {
            for claim in CLAIMS {
                if self.game.claim_draw(claim).is_ok() {
                    break;
                }
            }
        }
        if let Some(termination) = self.game.termination() {
            return Status::Terminated(termination.into());
        }
        // An episode always allows at least one action.
        match self.rules.max_plies {
            Some(limit) if self.plies() >= limit.max(1) as usize => Status::Truncated,
            _ => Status::Active,
        }
    }
}

/// Returns whether an episode without a limit goes on here, like
/// [`Episode::status`] after the same moves.
pub(crate) fn is_playable(game: &Game, policy: DrawPolicy) -> bool {
    let is_claimed = || CLAIMS.iter().any(|&claim| game.can_claim_draw(claim));
    game.termination().is_none() && !(policy == DrawPolicy::AutoClaim && is_claimed())
}

fn remember(frames: &mut VecDeque<Board>, position: &Position) {
    frames.truncate(MAX_HISTORY - 1);
    frames.push_front(board(position));
}
