//! Complete games: history, draw rules, and termination.

use crate::{ClaimError, Color, Move, PlayError, Position, RepetitionKey, Undo};
use std::fmt;

/// Plies without a pawn move or capture that allow a fifty-move claim.
const FIFTY_MOVE_PLIES: u32 = 100;
/// Plies without a pawn move or capture that end the game.
const SEVENTY_FIVE_MOVE_PLIES: u32 = 150;

/// The result of a finished game, independent of any numerical reward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Outcome {
    /// The given color won.
    Win(Color),
    /// The game was drawn.
    Draw,
}

/// Why a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Termination {
    /// Automatic: the side to move is checkmated.
    Checkmate {
        /// The side that delivered mate.
        winner: Color,
    },
    /// Automatic: the side to move is not in check but has no legal move.
    Stalemate,
    /// Automatic: neither side can possibly checkmate. See
    /// [`Position::has_dead_material`] for the cases detected.
    DeadPosition,
    /// Automatic: the position occurred at least five times.
    FivefoldRepetition,
    /// Automatic: both sides made at least 75 moves without a pawn move or
    /// capture, and the last one did not checkmate.
    SeventyFiveMoveRule,
    /// Claimed: the position occurred at least three times.
    ThreefoldRepetition,
    /// Claimed: both sides made at least 50 moves without a pawn move or
    /// capture.
    FiftyMoveRule,
}

impl Termination {
    /// Returns the result of a game that ended this way.
    pub const fn outcome(self) -> Outcome {
        match self {
            Self::Checkmate { winner } => Outcome::Win(winner),
            _ => Outcome::Draw,
        }
    }
}

impl fmt::Display for Termination {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Checkmate { winner } => write!(f, "{winner} won by checkmate"),
            Self::Stalemate => f.write_str("draw by stalemate"),
            Self::DeadPosition => f.write_str("draw by dead position"),
            Self::FivefoldRepetition => f.write_str("draw by fivefold repetition"),
            Self::SeventyFiveMoveRule => f.write_str("draw by the seventy-five-move rule"),
            Self::ThreefoldRepetition => f.write_str("draw claimed by threefold repetition"),
            Self::FiftyMoveRule => f.write_str("draw claimed by the fifty-move rule"),
        }
    }
}

/// A draw that takes effect only when the player to move claims it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DrawClaim {
    /// The position has occurred at least three times.
    ThreefoldRepetition,
    /// Both sides made at least 50 moves without a pawn move or capture.
    FiftyMoveRule,
}

impl DrawClaim {
    /// Both claims, in the order in which everything in this project tries them.
    pub const ALL: [Self; 2] = [Self::ThreefoldRepetition, Self::FiftyMoveRule];

    const fn termination(self) -> Termination {
        match self {
            Self::ThreefoldRepetition => Termination::ThreefoldRepetition,
            Self::FiftyMoveRule => Termination::FiftyMoveRule,
        }
    }
}

impl fmt::Display for DrawClaim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ThreefoldRepetition => "threefold repetition",
            Self::FiftyMoveRule => "the fifty-move rule",
        })
    }
}

/// A game of chess: a position together with everything that led to it.
///
/// `Game` applies the rules that need history. A tree search should not carry
/// one per node; it can work on a clone of [`position`](Self::position) with
/// [`Position::make_legal_move`] and [`Position::unmake_move`].
///
/// | Question                                | Needs history | Answered by |
/// |-----------------------------------------|---------------|-------------|
/// | legal moves, check, mate, stalemate     | no            | `Position`  |
/// | dead position                           | no            | `Position`  |
/// | fifty- and seventy-five-move conditions | only the clock stored in the position | `Game` |
/// | repetition                              | yes           | `Game`      |
/// | draw claims, termination, undo          | yes           | `Game`      |
///
/// # Automatic and claimable draws
///
/// A game ends by itself on checkmate, stalemate, dead position, fivefold
/// repetition, and the seventy-five-move rule. If several apply, the first in
/// that order is reported, so checkmate always takes precedence.
///
/// Threefold repetition and the fifty-move rule only end the game through
/// [`claim_draw`](Self::claim_draw) or
/// [`claim_draw_with`](Self::claim_draw_with).
///
/// # Games starting from a FEN
///
/// A FEN records the halfmove clock but not earlier positions. The clock
/// therefore counts from its given value, while repetitions are counted from
/// the initial position of the `Game`.
#[derive(Clone, Debug)]
pub struct Game {
    position: Position,
    /// Moves played with the information to undo them.
    moves: Vec<(Move, Undo)>,
    /// The identity of every position before the current one, oldest first.
    previous: Vec<RepetitionKey>,
    termination: Option<Termination>,
}

impl Game {
    /// Starts a game from the standard starting position.
    pub fn new() -> Self {
        Self::from_position(Position::startpos())
    }

    /// Starts a game from any position, which may already be terminal.
    pub fn from_position(position: Position) -> Self {
        let mut game = Self {
            position,
            moves: Vec::new(),
            previous: Vec::new(),
            termination: None,
        };
        game.termination = game.automatic_termination();
        game
    }

    /// Returns the current position.
    pub fn position(&self) -> &Position {
        &self.position
    }

    /// Returns the moves played so far, oldest first.
    pub fn moves(&self) -> impl ExactSizeIterator<Item = Move> + DoubleEndedIterator {
        self.moves.iter().map(|&(mv, _)| mv)
    }

    /// Returns the result, or `None` while the game is in progress.
    pub fn outcome(&self) -> Option<Outcome> {
        self.termination.map(Termination::outcome)
    }

    /// Returns why the game ended, or `None` while it is in progress.
    pub fn termination(&self) -> Option<Termination> {
        self.termination
    }

    /// Plays a move.
    ///
    /// # Errors
    ///
    /// Fails without changing the game if it is over or the move is illegal.
    pub fn play(&mut self, mv: Move) -> Result<(), PlayError> {
        if let Some(reason) = self.termination {
            return Err(PlayError::GameOver(reason));
        }
        let key = self.position.repetition_key();
        let undo = self.position.make_move(mv)?;
        self.previous.push(key);
        self.moves.push((mv, undo));
        self.termination = self.automatic_termination();
        Ok(())
    }

    /// Plays a move given in UCI notation and returns it.
    ///
    /// # Errors
    ///
    /// Fails without changing the game if it is over or the text is not a legal
    /// move. See [`Position::parse_uci`].
    pub fn play_uci(&mut self, text: &str) -> Result<Move, PlayError> {
        if let Some(reason) = self.termination {
            return Err(PlayError::GameOver(reason));
        }
        let mv = self.position.parse_uci(text)?;
        self.play(mv)?;
        Ok(mv)
    }

    /// Takes back the last move and returns it.
    ///
    /// A draw claim made after that move is withdrawn with it. If no move has
    /// been played, this returns `None` but still withdraws a claim. An
    /// automatic termination of the initial position remains.
    pub fn undo(&mut self) -> Option<Move> {
        let last = self.moves.pop().map(|(mv, undo)| {
            self.position.unmake_move(mv, undo);
            self.previous.pop();
            mv
        });
        self.termination = self.automatic_termination();
        last
    }

    /// Returns how often the current position has occurred in this game,
    /// including now.
    ///
    /// Occurrences are compared exactly by [`RepetitionKey`], not by hash.
    pub fn repetition_count(&self) -> usize {
        count_occurrences(&self.position, &self.previous)
    }

    /// Returns whether the player to move could claim a draw in the current
    /// position.
    pub fn can_claim_draw(&self, claim: DrawClaim) -> bool {
        self.termination.is_none() && is_claimable(claim, &self.position, &self.previous)
    }

    /// Returns whether the player to move could claim a draw by declaring the
    /// intention to play `mv`. The claim concerns the position after the move.
    ///
    /// Returns `false` if the move is illegal.
    pub fn can_claim_draw_with(&self, claim: DrawClaim, mv: Move) -> bool {
        self.check_claim_with(claim, mv).is_ok()
    }

    /// Claims a draw in the current position, ending the game.
    ///
    /// # Errors
    ///
    /// Fails without changing the game if it is over or the claim is not
    /// justified.
    pub fn claim_draw(&mut self, claim: DrawClaim) -> Result<(), ClaimError> {
        if let Some(reason) = self.termination {
            return Err(ClaimError::GameOver(reason));
        }
        if !self.can_claim_draw(claim) {
            return Err(ClaimError::NotClaimable(claim));
        }
        self.termination = Some(claim.termination());
        Ok(())
    }

    /// Claims a draw by declaring an intended move, ending the game.
    ///
    /// A successful claim ends the game immediately, so the move is not played
    /// and does not appear in [`moves`](Self::moves). After a rejected claim,
    /// the FIDE Laws oblige the player to make the declared move; enforcing
    /// that is up to the caller.
    ///
    /// # Errors
    ///
    /// Fails without changing the game if it is over, the move is illegal, or
    /// the claim is not justified.
    pub fn claim_draw_with(&mut self, claim: DrawClaim, mv: Move) -> Result<(), ClaimError> {
        self.check_claim_with(claim, mv)?;
        self.termination = Some(claim.termination());
        Ok(())
    }

    fn check_claim_with(&self, claim: DrawClaim, mv: Move) -> Result<(), ClaimError> {
        if let Some(reason) = self.termination {
            return Err(ClaimError::GameOver(reason));
        }
        let mut next = self.position.clone();
        if next.make_move(mv).is_err() {
            return Err(ClaimError::IllegalMove);
        }
        // The current position is missing from `previous`, but it cannot equal
        // `next` because the other side is to move.
        if is_claimable(claim, &next, &self.previous) {
            Ok(())
        } else {
            Err(ClaimError::NotClaimable(claim))
        }
    }

    fn automatic_termination(&self) -> Option<Termination> {
        let position = &self.position;
        if !position.has_legal_moves() {
            return Some(if position.is_check() {
                Termination::Checkmate {
                    winner: !position.side_to_move(),
                }
            } else {
                Termination::Stalemate
            });
        }
        if position.has_dead_material() {
            Some(Termination::DeadPosition)
        } else if self.repetition_count() >= 5 {
            Some(Termination::FivefoldRepetition)
        } else if position.halfmove_clock() >= SEVENTY_FIVE_MOVE_PLIES {
            Some(Termination::SeventyFiveMoveRule)
        } else {
            None
        }
    }
}

impl Default for Game {
    fn default() -> Self {
        Self::new()
    }
}

fn is_claimable(claim: DrawClaim, position: &Position, previous: &[RepetitionKey]) -> bool {
    match claim {
        DrawClaim::ThreefoldRepetition => count_occurrences(position, previous) >= 3,
        DrawClaim::FiftyMoveRule => position.halfmove_clock() >= FIFTY_MOVE_PLIES,
    }
}

/// Counts a position's occurrences: itself plus equal ones in `previous`.
fn count_occurrences(position: &Position, previous: &[RepetitionKey]) -> usize {
    let key = position.repetition_key();
    // No position before the last pawn move or capture can recur.
    let reversible = position.halfmove_clock() as usize;
    let earlier = previous.iter().rev().take(reversible);
    1 + earlier.filter(|&other| *other == key).count()
}
