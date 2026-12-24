//! Structured errors returned by the public API.

use crate::{CastlingSide, Color, DrawClaim, Move, Rank, Square, Termination};
use std::error::Error;
use std::fmt;

/// A string was not a square name between `a1` and `h8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseSquareError;

impl fmt::Display for ParseSquareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected a square name between a1 and h8")
    }
}

impl Error for ParseSquareError {}

/// A position violates a structural requirement of chess.
///
/// See [`Position`](crate::Position) for the full list of invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionError {
    /// The color does not have exactly one king.
    WrongKingCount(Color),
    /// The color has more pawns and promoted pieces than eight pawns allow.
    ImpossibleMaterial(Color),
    /// A pawn stands on the first or eighth rank.
    PawnOnBackRank(Square),
    /// The side that is not to move is in check.
    OpponentInCheck,
    /// A castling right is claimed although its king or rook is not at home.
    InvalidCastlingRight(Color, CastlingSide),
    /// No double pawn push could have produced this en passant target.
    InvalidEnPassantTarget(Square),
}

impl fmt::Display for PositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongKingCount(color) => write!(f, "{color} must have exactly one king"),
            Self::ImpossibleMaterial(color) => {
                write!(f, "{color} has more material than promotions allow")
            }
            Self::PawnOnBackRank(square) => write!(f, "pawn on back-rank square {square}"),
            Self::OpponentInCheck => f.write_str("the side not to move is in check"),
            Self::InvalidCastlingRight(color, side) => {
                let side = match side {
                    CastlingSide::Kingside => "kingside",
                    CastlingSide::Queenside => "queenside",
                };
                write!(
                    f,
                    "{color} has a {side} castling right without king and rook at home"
                )
            }
            Self::InvalidEnPassantTarget(square) => {
                write!(f, "no double pawn push could have passed over {square}")
            }
        }
    }
}

impl Error for PositionError {}

/// A FEN string is malformed or describes an invalid position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenError {
    /// The string does not have six fields. Holds the number found.
    WrongFieldCount(usize),
    /// The board field does not have eight ranks. Holds the number found.
    WrongRankCount(usize),
    /// A rank does not describe exactly eight squares.
    WrongRankLength(Rank),
    /// A rank contains two consecutive digits.
    AdjacentDigits(Rank),
    /// The board field contains a character that is not a piece, `1`-`8`, or
    /// `/`.
    InvalidBoardCharacter(char),
    /// The side to move is neither `w` nor `b`.
    InvalidSideToMove,
    /// The castling field is neither `-` nor distinct letters from `KQkq`.
    InvalidCastlingField,
    /// The en passant field is neither `-` nor a square.
    InvalidEnPassantField,
    /// The halfmove clock is not a number that fits in 32 bits.
    InvalidHalfmoveClock,
    /// The full move number is not a positive number that fits in 32 bits.
    InvalidFullmoveNumber,
    /// The fields are well formed, but the position is not valid.
    InvalidPosition(PositionError),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongFieldCount(count) => write!(f, "expected 6 FEN fields, found {count}"),
            Self::WrongRankCount(count) => write!(f, "expected 8 ranks, found {count}"),
            Self::WrongRankLength(rank) => write!(f, "rank {rank} does not have 8 squares"),
            Self::AdjacentDigits(rank) => write!(f, "rank {rank} has consecutive digits"),
            Self::InvalidBoardCharacter(c) => write!(f, "unexpected character {c:?} in board"),
            Self::InvalidSideToMove => f.write_str("side to move must be `w` or `b`"),
            Self::InvalidCastlingField => {
                f.write_str("castling must be `-` or distinct letters from `KQkq`")
            }
            Self::InvalidEnPassantField => f.write_str("en passant must be `-` or a square"),
            Self::InvalidHalfmoveClock => f.write_str("invalid halfmove clock"),
            Self::InvalidFullmoveNumber => f.write_str("invalid full move number"),
            Self::InvalidPosition(error) => write!(f, "invalid position: {error}"),
        }
    }
}

impl Error for FenError {}

/// A move is not legal in the position it was applied to. Holds the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IllegalMove(pub Move);

impl fmt::Display for IllegalMove {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "illegal move {}", self.0)
    }
}

impl Error for IllegalMove {}

/// A string is not a legal move in UCI notation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseMoveError {
    /// The text is not a move in UCI notation.
    Malformed,
    /// The text is well formed but matches no legal move.
    Illegal,
}

impl fmt::Display for ParseMoveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Malformed => "malformed UCI move",
            Self::Illegal => "illegal move",
        })
    }
}

impl Error for ParseMoveError {}

/// A move could not be played in a [`Game`](crate::Game).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayError {
    /// The game has already ended.
    GameOver(Termination),
    /// The text is not a move in UCI notation.
    MalformedMove,
    /// The move is not legal in the current position.
    IllegalMove,
}

impl fmt::Display for PlayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GameOver(reason) => write!(f, "the game is over: {reason}"),
            Self::MalformedMove => f.write_str("malformed UCI move"),
            Self::IllegalMove => f.write_str("illegal move"),
        }
    }
}

impl Error for PlayError {}

impl From<ParseMoveError> for PlayError {
    fn from(error: ParseMoveError) -> Self {
        match error {
            ParseMoveError::Malformed => Self::MalformedMove,
            ParseMoveError::Illegal => Self::IllegalMove,
        }
    }
}

impl From<IllegalMove> for PlayError {
    fn from(_: IllegalMove) -> Self {
        Self::IllegalMove
    }
}

/// A draw claim was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimError {
    /// The game has already ended.
    GameOver(Termination),
    /// The intended move is not legal in the current position.
    IllegalMove,
    /// The conditions of the claimed rule are not met.
    NotClaimable(DrawClaim),
}

impl fmt::Display for ClaimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GameOver(reason) => write!(f, "the game is over: {reason}"),
            Self::IllegalMove => f.write_str("the intended move is illegal"),
            Self::NotClaimable(claim) => write!(f, "no draw by {claim} can be claimed"),
        }
    }
}

impl Error for ClaimError {}
