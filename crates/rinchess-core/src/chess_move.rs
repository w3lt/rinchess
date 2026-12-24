//! Compact move representation.

use crate::{PromotionPiece, Square};
use std::fmt;

/// What a move does beyond relocating a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MoveKind {
    /// A non-capturing move with no special effect, including single pawn
    /// pushes that do not promote.
    Quiet,
    /// A pawn advance of two squares.
    DoublePawnPush,
    /// Castling with the H-file rook. The move is the king's.
    KingsideCastle,
    /// Castling with the A-file rook. The move is the king's.
    QueensideCastle,
    /// An ordinary capture on the destination square.
    Capture,
    /// An en passant capture. The captured pawn is not on the destination.
    EnPassant,
    /// A non-capturing promotion.
    Promotion(PromotionPiece),
    /// A promotion that captures on the destination square.
    PromotionCapture(PromotionPiece),
}

/// A chess move packed into 16 bits.
///
/// | Bits  | Contents                      |
/// |-------|-------------------------------|
/// | 0-5   | origin square                 |
/// | 6-11  | destination square            |
/// | 12-15 | move kind                     |
///
/// Kind codes are: 0 quiet, 1 double pawn push, 2 kingside castle, 3 queenside
/// castle, 4 capture, 5 en passant, 8-11 promotion to N/B/R/Q, and 12-15
/// promotion capture to N/B/R/Q. Bit 14 therefore marks every capture and bit
/// 15 every promotion. Codes 6 and 7 are never produced.
///
/// A `Move` is only meaningful together with the position it belongs to;
/// constructing one says nothing about its legality.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Move(u16);

const CAPTURE_BIT: u16 = 1 << 14;
const PROMOTION_BIT: u16 = 1 << 15;

impl Move {
    /// Filler for unused buffer slots. Never exposed.
    pub(crate) const PLACEHOLDER: Self = Self(0);

    /// Creates a move. Legality is not checked.
    #[inline]
    pub const fn new(from: Square, to: Square, kind: MoveKind) -> Self {
        let code = match kind {
            MoveKind::Quiet => 0,
            MoveKind::DoublePawnPush => 1,
            MoveKind::KingsideCastle => 2,
            MoveKind::QueensideCastle => 3,
            MoveKind::Capture => 4,
            MoveKind::EnPassant => 5,
            MoveKind::Promotion(piece) => 8 + piece as u16,
            MoveKind::PromotionCapture(piece) => 12 + piece as u16,
        };
        Self(from as u16 | (to as u16) << 6 | code << 12)
    }

    /// Returns the origin square.
    #[inline]
    pub const fn from(self) -> Square {
        Square::from_low_bits(self.0 as u8)
    }

    /// Returns the destination square. For castling, this is the king's.
    #[inline]
    pub const fn to(self) -> Square {
        Square::from_low_bits((self.0 >> 6) as u8)
    }

    /// Returns the move kind.
    #[inline]
    pub const fn kind(self) -> MoveKind {
        let piece = PromotionPiece::ALL[(self.0 >> 12 & 3) as usize];
        match self.0 >> 12 {
            0 => MoveKind::Quiet,
            1 => MoveKind::DoublePawnPush,
            2 => MoveKind::KingsideCastle,
            3 => MoveKind::QueensideCastle,
            4 => MoveKind::Capture,
            5 => MoveKind::EnPassant,
            8..=11 => MoveKind::Promotion(piece),
            12..=15 => MoveKind::PromotionCapture(piece),
            _ => unreachable!(),
        }
    }

    /// Returns whether the move captures, including en passant.
    #[inline]
    pub const fn is_capture(self) -> bool {
        self.0 & CAPTURE_BIT != 0
    }

    /// Returns whether the move castles.
    #[inline]
    pub const fn is_castling(self) -> bool {
        matches!(self.0 >> 12, 2 | 3)
    }

    /// Returns the promotion piece, if the move promotes.
    #[inline]
    pub const fn promotion(self) -> Option<PromotionPiece> {
        if self.0 & PROMOTION_BIT != 0 {
            Some(PromotionPiece::ALL[(self.0 >> 12 & 3) as usize])
        } else {
            None
        }
    }
}

/// Formats the move in UCI notation, for example `e2e4` or `a7a8q`.
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from(), self.to())?;
        if let Some(piece) = self.promotion() {
            write!(f, "{}", piece.piece_type().to_char())?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Move({self}, {:?})", self.kind())
    }
}
