//! Castling rights.

use crate::Color;
use std::fmt;

/// A castling direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
#[allow(missing_docs)]
pub enum CastlingSide {
    Kingside,
    Queenside,
}

impl CastlingSide {
    /// Both sides, kingside first.
    pub const ALL: [Self; 2] = [Self::Kingside, Self::Queenside];
}

/// The set of castling rights still held by both players.
///
/// A right means that the king and the relevant rook have not moved. It does
/// not mean that castling is currently legal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CastlingRights(u8);

impl CastlingRights {
    /// No rights.
    pub const NONE: Self = Self(0);
    /// All four rights, as in the starting position.
    pub const ALL: Self = Self(0b1111);

    const fn bit(color: Color, side: CastlingSide) -> u8 {
        1 << (color as u8 * 2 + side as u8)
    }

    /// Returns whether `color` may still castle on `side`.
    #[inline]
    pub const fn has(self, color: Color, side: CastlingSide) -> bool {
        self.0 & Self::bit(color, side) != 0
    }

    /// Returns these rights with one right added.
    #[inline]
    #[must_use]
    pub const fn with(self, color: Color, side: CastlingSide) -> Self {
        Self(self.0 | Self::bit(color, side))
    }

    /// Returns these rights with one right removed.
    #[inline]
    #[must_use]
    pub const fn without(self, color: Color, side: CastlingSide) -> Self {
        Self(self.0 & !Self::bit(color, side))
    }

    /// Returns the rights present in both sets.
    #[inline]
    pub(crate) const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Returns a dense index below 16.
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Formats the FEN castling field: a subset of `KQkq`, or `-`.
impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::NONE {
            return f.write_str("-");
        }
        for color in Color::ALL {
            for side in CastlingSide::ALL {
                if self.has(color, side) {
                    f.write_str(match (color, side) {
                        (Color::White, CastlingSide::Kingside) => "K",
                        (Color::White, CastlingSide::Queenside) => "Q",
                        (Color::Black, CastlingSide::Kingside) => "k",
                        (Color::Black, CastlingSide::Queenside) => "q",
                    })?;
                }
            }
        }
        Ok(())
    }
}
