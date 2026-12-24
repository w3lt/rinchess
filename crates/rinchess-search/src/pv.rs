//! Principal variations.

use crate::MAX_PLY;
use rinchess_core::{Move, MoveKind, Square};
use std::fmt;
use std::ops::Deref;

/// The line of play a search expects, starting with its best move.
///
/// The moves are legal in sequence from the searched position. The line ends
/// early where the game does, including with a draw that a player can claim.
/// With quiescence search it includes the captures leading to the evaluated
/// position.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrincipalVariation(Vec<Move>);

impl PrincipalVariation {
    pub(crate) fn new(moves: &[Move]) -> Self {
        Self(moves.to_vec())
    }
}

impl Deref for PrincipalVariation {
    type Target = [Move];

    fn deref(&self) -> &[Move] {
        &self.0
    }
}

/// Writes the moves in UCI notation, separated by spaces.
impl fmt::Display for PrincipalVariation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut separator = "";
        for mv in &self.0 {
            write!(f, "{separator}{mv}")?;
            separator = " ";
        }
        Ok(())
    }
}

const ROWS: usize = MAX_PLY + 1;
const UNUSED: Move = Move::new(Square::A1, Square::A1, MoveKind::Quiet);

/// Collects principal variations while the tree is searched.
///
/// Row `p` holds the best line found so far from the current node at ply `p`.
/// When a move improves a node, its line becomes that move followed by the line
/// of the child, which is in the next row.
#[derive(Debug)]
pub(crate) struct PvTable {
    moves: Vec<Move>,
    lengths: [usize; ROWS],
}

impl PvTable {
    pub(crate) fn new() -> Self {
        Self {
            moves: vec![UNUSED; ROWS * ROWS],
            lengths: [0; ROWS],
        }
    }

    /// Starts a node without a line. Every node must do this first, or its
    /// parent could pick up the line of a sibling.
    #[inline]
    pub(crate) fn clear(&mut self, ply: usize) {
        self.lengths[ply] = 0;
    }

    /// Makes `mv` and the line of the child just searched the line at `ply`.
    #[inline]
    pub(crate) fn extend(&mut self, ply: usize, mv: Move) {
        let row = ply * ROWS;
        let child = row + ROWS;
        let length = self.lengths[ply + 1];
        self.moves[row] = mv;
        self.moves.copy_within(child..child + length, row + 1);
        self.lengths[ply] = length + 1;
    }

    /// Returns the line from the root.
    pub(crate) fn root(&self) -> &[Move] {
        &self.moves[..self.lengths[0]]
    }
}
