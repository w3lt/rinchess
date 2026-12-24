//! Material counting.

use super::Evaluator;
use crate::Score;
use rinchess_core::{Color, PieceType, Position};
use std::fmt;

/// Centipawn values of the pieces. The king has none, since it is never
/// captured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(missing_docs)]
pub struct MaterialValues {
    pub pawn: i32,
    pub knight: i32,
    pub bishop: i32,
    pub rook: i32,
    pub queen: i32,
}

impl MaterialValues {
    /// Conventional values.
    pub const CONVENTIONAL: Self = Self {
        pawn: 100,
        knight: 320,
        bishop: 330,
        rook: 500,
        queen: 900,
    };

    /// Returns White's material minus Black's.
    #[inline]
    pub fn balance(&self, position: &Position) -> i32 {
        let difference = |piece_type| {
            position.pieces(Color::White, piece_type).count() as i32
                - position.pieces(Color::Black, piece_type).count() as i32
        };
        self.pawn * difference(PieceType::Pawn)
            + self.knight * difference(PieceType::Knight)
            + self.bishop * difference(PieceType::Bishop)
            + self.rook * difference(PieceType::Rook)
            + self.queen * difference(PieceType::Queen)
    }
}

impl Default for MaterialValues {
    fn default() -> Self {
        Self::CONVENTIONAL
    }
}

/// Evaluates a position by material alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaterialEvaluator {
    /// The value of each piece.
    pub values: MaterialValues,
}

impl Evaluator for MaterialEvaluator {
    #[inline]
    fn evaluate(&self, position: &Position) -> Score {
        let balance = self.values.balance(position);
        Score::centipawns(match position.side_to_move() {
            Color::White => balance,
            Color::Black => -balance,
        })
    }
}

impl fmt::Display for MaterialEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let MaterialValues {
            pawn,
            knight,
            bishop,
            rook,
            queen,
        } = self.values;
        write!(
            f,
            "material(p={pawn} n={knight} b={bishop} r={rook} q={queen})"
        )
    }
}
