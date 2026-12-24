//! Attack generation.
//!
//! An *attacked* square is one a piece could capture on if an enemy piece
//! stood there. Attack sets therefore include squares occupied by either
//! color, exclude pawn pushes, and ignore pins and checks. They are not legal
//! destinations; those come from [`Position::legal_moves`].
//!
//! [`Position::legal_moves`]: crate::Position::legal_moves
//!
//! # Technique
//!
//! Pawn, knight, and king attacks are table lookups. Files and diagonals use
//! *Hyperbola Quintessence*: subtracting the slider from the occupancy of its
//! line borrows through the empty squares up to the first blocker, and doing
//! the same on the byte-swapped board handles the opposite direction. That
//! works because consecutive squares of a file or diagonal lie on different
//! ranks. Ranks do not have this property, so they use a 512-byte table
//! indexed by the slider's file and the six inner occupancy bits.
//!
//! All tables are built at compile time, so there is no initialization step.

use crate::{Bitboard, Color, Square};

#[cfg(test)]
#[path = "attacks_tests.rs"]
mod tests;

/// Line masks through a square, excluding the square itself.
#[derive(Clone, Copy)]
struct LineMasks {
    file: u64,
    diagonal: u64,
    anti_diagonal: u64,
}

const KNIGHT_OFFSETS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

/// Ordered so that direction `i + 4` is the opposite of direction `i`.
const DIRECTIONS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

static PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    leaper_table(&[(-1, 1), (1, 1)]),
    leaper_table(&[(-1, -1), (1, -1)]),
];
static KNIGHT_ATTACKS: [Bitboard; 64] = leaper_table(&KNIGHT_OFFSETS);
static KING_ATTACKS: [Bitboard; 64] = leaper_table(&DIRECTIONS);
static LINE_MASKS: [LineMasks; 64] = line_masks();
static RANK_ATTACKS: [[u8; 64]; 8] = rank_attack_table();
static BETWEEN: [[Bitboard; 64]; 64] = between_table();
static LINE: [[Bitboard; 64]; 64] = line_table();

/// Returns the square at an offset, or `None` beyond the board edge.
const fn offset(square: Square, (df, dr): (i8, i8)) -> Option<Square> {
    let file = square as i8 % 8 + df;
    let rank = square as i8 / 8 + dr;
    if file >= 0 && file < 8 && rank >= 0 && rank < 8 {
        Square::from_index((rank * 8 + file) as usize)
    } else {
        None
    }
}

const fn leaper_table(offsets: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut index = 0;
    while index < 64 {
        let mut i = 0;
        while i < offsets.len() {
            if let Some(target) = offset(Square::ALL[index], offsets[i]) {
                table[index].insert(target);
            }
            i += 1;
        }
        index += 1;
    }
    table
}

/// Returns every square in one direction from `square` on an empty board.
const fn ray(square: Square, direction: (i8, i8)) -> u64 {
    let mut squares = Bitboard::EMPTY;
    let mut current = square;
    while let Some(next) = offset(current, direction) {
        squares.insert(next);
        current = next;
    }
    squares.bits()
}

const fn line_masks() -> [LineMasks; 64] {
    let mut table = [LineMasks {
        file: 0,
        diagonal: 0,
        anti_diagonal: 0,
    }; 64];
    let mut index = 0;
    while index < 64 {
        let square = Square::ALL[index];
        table[index] = LineMasks {
            file: ray(square, (0, 1)) | ray(square, (0, -1)),
            diagonal: ray(square, (1, 1)) | ray(square, (-1, -1)),
            anti_diagonal: ray(square, (-1, 1)) | ray(square, (1, -1)),
        };
        index += 1;
    }
    table
}

/// `table[file][inner]` holds the attacks along a rank, where `inner` is the
/// occupancy of files B through G. The edge files never block anything.
const fn rank_attack_table() -> [[u8; 64]; 8] {
    let mut table = [[0; 64]; 8];
    let mut file = 0;
    while file < 8 {
        let mut inner = 0;
        while inner < 64 {
            let occupied = (inner as u8) << 1;
            let mut attacks = 0;
            let mut target = file + 1;
            while target < 8 {
                attacks |= 1 << target;
                if occupied & 1 << target != 0 {
                    break;
                }
                target += 1;
            }
            let mut target = file;
            while target > 0 {
                target -= 1;
                attacks |= 1 << target;
                if occupied & 1 << target != 0 {
                    break;
                }
            }
            table[file][inner] = attacks;
            inner += 1;
        }
        file += 1;
    }
    table
}

const fn between_table() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let mut d = 0;
        while d < 8 {
            let mut passed = Bitboard::EMPTY;
            let mut current = Square::ALL[a];
            while let Some(next) = offset(current, DIRECTIONS[d]) {
                table[a][next.index()] = passed;
                passed.insert(next);
                current = next;
            }
            d += 1;
        }
        a += 1;
    }
    table
}

const fn line_table() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut a = 0;
    while a < 64 {
        let square = Square::ALL[a];
        let mut d = 0;
        while d < 8 {
            let backward = ray(square, DIRECTIONS[(d + 4) % 8]);
            let full = 1 << a | ray(square, DIRECTIONS[d]) | backward;
            let mut current = square;
            while let Some(next) = offset(current, DIRECTIONS[d]) {
                table[a][next.index()] = Bitboard::from_bits(full);
                current = next;
            }
            d += 1;
        }
        a += 1;
    }
    table
}

/// Sliding attacks along one file or diagonal. `mask` excludes the slider.
#[inline]
const fn hyperbola(slider: u64, occupied: u64, mask: u64) -> u64 {
    let blockers = occupied & mask;
    let forward = blockers.wrapping_sub(slider);
    let backward = blockers
        .swap_bytes()
        .wrapping_sub(slider.swap_bytes())
        .swap_bytes();
    (forward ^ backward) & mask
}

/// Returns the squares attacked by a pawn of the given color.
#[inline]
pub fn pawn_attacks(color: Color, square: Square) -> Bitboard {
    PAWN_ATTACKS[color.index()][square.index()]
}

/// Returns the squares attacked by a knight.
#[inline]
pub fn knight_attacks(square: Square) -> Bitboard {
    KNIGHT_ATTACKS[square.index()]
}

/// Returns the squares attacked by a king.
#[inline]
pub fn king_attacks(square: Square) -> Bitboard {
    KING_ATTACKS[square.index()]
}

/// Returns the squares attacked by a bishop, up to and including the first
/// occupied square in each direction.
#[inline]
pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    let masks = &LINE_MASKS[square.index()];
    let slider = Bitboard::from_square(square).bits();
    let occupied = occupied.bits();
    Bitboard::from_bits(
        hyperbola(slider, occupied, masks.diagonal)
            | hyperbola(slider, occupied, masks.anti_diagonal),
    )
}

/// Returns the squares attacked by a rook, up to and including the first
/// occupied square in each direction.
#[inline]
pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    let slider = Bitboard::from_square(square).bits();
    let occupied = occupied.bits();
    let rank_shift = square as u32 & 56;
    let inner = (occupied >> rank_shift >> 1 & 63) as usize;
    let rank = u64::from(RANK_ATTACKS[square as usize & 7][inner]) << rank_shift;
    let file = hyperbola(slider, occupied, LINE_MASKS[square.index()].file);
    Bitboard::from_bits(rank | file)
}

/// Returns the squares attacked by a queen, up to and including the first
/// occupied square in each direction.
#[inline]
pub fn queen_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    bishop_attacks(square, occupied) | rook_attacks(square, occupied)
}

/// Returns the squares strictly between two squares sharing a rank, file, or
/// diagonal, and the empty set for any other pair.
#[inline]
pub(crate) fn between(a: Square, b: Square) -> Bitboard {
    BETWEEN[a.index()][b.index()]
}

/// Returns the full board line through two distinct squares sharing a rank,
/// file, or diagonal, and the empty set for any other pair.
#[inline]
pub(crate) fn line(a: Square, b: Square) -> Bitboard {
    LINE[a.index()][b.index()]
}
