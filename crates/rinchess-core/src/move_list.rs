//! Stack-allocated move buffer.

use crate::Move;
use std::fmt;
use std::ops::Deref;

/// A fixed-capacity, stack-allocated list of moves.
///
/// The buffer is reusable: generation functions clear it before writing.
///
/// # Capacity
///
/// [`MoveList::CAPACITY`] is an upper bound on the number of legal moves in
/// *every* [`Position`](crate::Position), not only reachable ones. Position
/// validation limits each side to one king and at most eight pawns plus
/// promoted pieces, so counting moves as if the board were empty gives at most:
///
/// | Pieces                          | Moves each | Total |
/// |---------------------------------|-----------:|------:|
/// | 9 queens (8 of them promoted)   |         27 |   243 |
/// | 2 rooks                         |         14 |    28 |
/// | 2 bishops                       |         13 |    26 |
/// | 2 knights                       |          8 |    16 |
/// | 1 king (castling included)      |          8 |     8 |
/// | **Sum**                         |            | **321** |
///
/// A pawn has at most 12 moves (three destinations, four promotion pieces),
/// fewer than the queen that could replace it. A king that may castle stands on
/// the edge, where it has at most five ordinary moves.
#[derive(Clone)]
pub struct MoveList {
    len: usize,
    moves: [Move; Self::CAPACITY],
}

impl MoveList {
    /// The maximum number of moves the list can hold.
    pub const CAPACITY: usize = 321;

    /// Creates an empty list.
    #[inline]
    pub const fn new() -> Self {
        Self {
            len: 0,
            moves: [Move::PLACEHOLDER; Self::CAPACITY],
        }
    }

    /// Appends a move.
    ///
    /// # Panics
    ///
    /// Panics if the list is full. Move generation never reaches this.
    #[inline]
    pub fn push(&mut self, mv: Move) {
        self.moves[self.len] = mv;
        self.len += 1;
    }

    /// Removes all moves.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns the moves as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl Deref for MoveList {
    type Target = [Move];

    #[inline]
    fn deref(&self) -> &[Move] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Compares contents and order.
impl PartialEq for MoveList {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for MoveList {}

impl fmt::Debug for MoveList {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self).finish()
    }
}
