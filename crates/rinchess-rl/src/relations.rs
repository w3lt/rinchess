//! Relations between squares.
//!
//! Relations are features, never masks: a pair without an attack is an ordinary
//! pair. They are computed from piece codes alone, so that a learner can store
//! compact states and expand them when it builds a batch.
//!
//! The first index `i` is always the source and the second index `j` the target.
//! In the actor's perspective both are canonical squares, so the static geometry
//! is the same table for both players.

use crate::encode::Board;
use rayon::prelude::*;
use rinchess_core::{Bitboard, Color, PieceType, Square, attacks};
use std::fmt;
use std::sync::LazyLock;

/// The number of ordered pairs of squares.
pub const PAIRS: usize = 64 * 64;
/// The value of `between` for pairs that share no rank, file, or diagonal, and
/// for a square with itself. Aligned pairs have 0 to 6.
pub const NOT_ALIGNED: u8 = 7;

/// The names of the static relations, in the order of [`geometry`].
pub const GEOMETRY_FIELDS: [&str; 12] = [
    "file_delta",
    "rank_delta",
    "file_distance",
    "rank_distance",
    "same_rank",
    "same_file",
    "same_diagonal",
    "manhattan",
    "chebyshev",
    "knight",
    "king",
    "is_self",
];

/// Returns the static relations as one table of 64 × 64 values per field, in the
/// order of [`GEOMETRY_FIELDS`].
///
/// Deltas are target minus source. For a square with itself, `is_self` is 1 and
/// everything else 0, including the three `same_` relations, which are meant
/// between different squares.
pub fn geometry() -> Vec<[i8; PAIRS]> {
    let mut tables = vec![[0; PAIRS]; GEOMETRY_FIELDS.len()];
    for source in 0..64_usize {
        for target in 0..64_usize {
            let file = (target % 8) as i8 - (source % 8) as i8;
            let rank = (target / 8) as i8 - (source / 8) as i8;
            let (files, ranks) = (file.abs(), rank.abs());
            let is_self = source == target;
            let between = |condition: bool| i8::from(condition && !is_self);
            let values = [
                file,
                rank,
                files,
                ranks,
                between(rank == 0),
                between(file == 0),
                between(files == ranks),
                files + ranks,
                files.max(ranks),
                between(files * ranks == 2),
                between(files.max(ranks) == 1),
                i8::from(is_self),
            ];
            for (table, value) in tables.iter_mut().zip(values) {
                table[source * 64 + target] = value;
            }
        }
    }
    tables
}

/// The squares strictly between two aligned squares.
struct Lines {
    between: Vec<u64>,
    is_aligned: Vec<bool>,
}

static LINES: LazyLock<Lines> = LazyLock::new(|| {
    let mut between = vec![0; PAIRS];
    let mut is_aligned = vec![false; PAIRS];
    for source in 0..64_i32 {
        for (file, rank) in [
            (0, 1),
            (1, 1),
            (1, 0),
            (1, -1),
            (0, -1),
            (-1, -1),
            (-1, 0),
            (-1, 1),
        ] {
            let mut squares = 0_u64;
            let (mut f, mut r) = (source % 8 + file, source / 8 + rank);
            while (0..8).contains(&f) && (0..8).contains(&r) {
                let target = r * 8 + f;
                let pair = (source * 64 + target) as usize;
                between[pair] = squares;
                is_aligned[pair] = true;
                squares |= 1 << target;
                f += file;
                r += rank;
            }
        }
    }
    Lines {
        between,
        is_aligned,
    }
});

/// A number that is no piece code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidPiece {
    /// The board in the batch.
    pub board: usize,
    /// The square.
    pub square: usize,
    /// The number.
    pub code: u8,
}

impl fmt::Display for InvalidPiece {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            board,
            square,
            code,
        } = self;
        write!(
            f,
            "board {board}, square {square}: {code} is not a piece code"
        )
    }
}

impl std::error::Error for InvalidPiece {}

/// The dynamic relations of a batch of boards, 64 × 64 values per board.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relations {
    /// Whether the piece on the source attacks the target: it could capture there
    /// if an enemy stood there. Includes defended pieces and empty squares, and
    /// ignores pins and checks.
    pub attacks: Vec<bool>,
    /// The number of occupied squares strictly between an aligned pair, or
    /// [`NOT_ALIGNED`].
    pub between: Vec<u8>,
}

/// Computes the dynamic relations of boards whose pieces 1 to 6 move up the
/// board. This holds in both perspectives.
///
/// The work is spread over the current pool of `rayon`.
///
/// # Errors
///
/// Fails if a number is not a piece code.
///
/// # Panics
///
/// Panics if the length is not a multiple of 64.
pub fn relations(pieces: &[u8]) -> Result<Relations, InvalidPiece> {
    let (boards, rest) = pieces.as_chunks::<64>();
    assert!(rest.is_empty(), "every board has 64 squares");
    if let Some(index) = pieces.iter().position(|&code| code > 12) {
        return Err(InvalidPiece {
            board: index / 64,
            square: index % 64,
            code: pieces[index],
        });
    }
    let mut result = Relations {
        attacks: vec![false; boards.len() * PAIRS],
        between: vec![0; boards.len() * PAIRS],
    };
    boards
        .par_iter()
        .zip(result.attacks.par_chunks_exact_mut(PAIRS))
        .zip(result.between.par_chunks_exact_mut(PAIRS))
        .with_min_len(16)
        .for_each(|((board, attacks), between)| expand(board, attacks, between));
    Ok(result)
}

fn expand(board: &Board, attacks: &mut [bool], between: &mut [u8]) {
    let occupied: Bitboard = Square::ALL
        .into_iter()
        .filter(|square| board[square.index()] != 0)
        .collect();
    for (square, row) in Square::ALL.into_iter().zip(attacks.as_chunks_mut::<64>().0) {
        for target in attacks_from(board[square.index()], square, occupied) {
            row[target.index()] = true;
        }
    }
    let lines = &*LINES;
    for ((count, &squares), &is_aligned) in between
        .iter_mut()
        .zip(&lines.between)
        .zip(&lines.is_aligned)
    {
        *count = if is_aligned {
            (squares & occupied.bits()).count_ones() as u8
        } else {
            NOT_ALIGNED
        };
    }
}

fn attacks_from(code: u8, square: Square, occupied: Bitboard) -> Bitboard {
    if code == 0 {
        return Bitboard::EMPTY;
    }
    // Pieces 1 to 6 belong to the side at the bottom, whose pawns move like
    // White's.
    let color = if code <= 6 {
        Color::White
    } else {
        Color::Black
    };
    match PieceType::ALL[usize::from((code - 1) % 6)] {
        PieceType::Pawn => attacks::pawn_attacks(color, square),
        PieceType::Knight => attacks::knight_attacks(square),
        PieceType::Bishop => attacks::bishop_attacks(square, occupied),
        PieceType::Rook => attacks::rook_attacks(square, occupied),
        PieceType::Queen => attacks::queen_attacks(square, occupied),
        PieceType::King => attacks::king_attacks(square),
    }
}
