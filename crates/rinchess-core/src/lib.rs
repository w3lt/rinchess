//! The chess environment shared by all RinChess experiments.
//!
//! This crate implements the rules of standard chess: positions, legal moves,
//! games, and their notation. It deliberately knows nothing about evaluation,
//! search, or learning, so that different approaches can be compared on
//! exactly the same rules. It is deterministic, uses no `unsafe` code, and has
//! no runtime dependencies.
//!
//! # Positions
//!
//! A [`Position`] is a small value that is modified in place. Moves are made
//! and unmade without copying it or allocating:
//!
//! ```
//! use rinchess_core::{MoveList, Position};
//!
//! let mut position = Position::startpos();
//! let mut moves = MoveList::new();
//! position.legal_moves_into(&mut moves);
//! assert_eq!(moves.len(), 20);
//!
//! for &mv in &moves {
//!     // Moves from the generator need no further checking.
//!     let undo = position.make_legal_move(mv);
//!     position.unmake_move(mv, undo);
//! }
//! assert_eq!(position, Position::startpos());
//! ```
//!
//! Moves of unknown origin go through the checked functions:
//!
//! ```
//! # use rinchess_core::Position;
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut position = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")?;
//! let mv = position.parse_uci("a7a8q")?;
//! let undo = position.make_move(mv)?;
//! assert!(position.is_check());
//! assert_eq!(position.to_fen(), "Q3k3/8/8/8/8/8/8/4K3 b - - 0 1");
//! position.unmake_move(mv, undo);
//! # Ok(())
//! # }
//! ```
//!
//! # Games
//!
//! A [`Game`] adds the history needed for repetition, draw claims, and
//! termination:
//!
//! ```
//! # use rinchess_core::{Color, Game, Outcome};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut game = Game::new();
//! for mv in ["f2f3", "e7e5", "g2g4", "d8h4"] {
//!     game.play_uci(mv)?;
//! }
//! assert_eq!(game.outcome(), Some(Outcome::Win(Color::Black)));
//! game.undo();
//! assert_eq!(game.outcome(), None);
//! # Ok(())
//! # }
//! ```
//!
//! The design is described in `ARCHITECTURE.md` next to this crate.

pub mod attacks;
mod bitboard;
mod castling;
mod chess_move;
mod error;
mod game;
mod move_list;
mod notation;
pub mod perft;
mod piece;
mod position;
mod square;
mod zobrist;

pub use bitboard::{Bitboard, Squares};
pub use castling::{CastlingRights, CastlingSide};
pub use chess_move::{Move, MoveKind};
pub use error::{
    ClaimError, FenError, IllegalMove, ParseMoveError, ParseSquareError, PlayError, PositionError,
};
pub use game::{DrawClaim, Game, Outcome, Termination};
pub use move_list::MoveList;
pub use notation::san;
pub use piece::{Color, Piece, PieceType, PromotionPiece};
pub use position::{Position, RepetitionKey, Undo};
pub use square::{File, Rank, Square};

/// Compiles and runs the examples in the repository's README.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeExamples;
