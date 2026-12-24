//! Zobrist keys.
//!
//! Keys come from SplitMix64 with a fixed seed and are generated at compile
//! time, so hashes are identical across runs, builds, and architectures.
//! Changing the seed or the generation order changes every hash.

use crate::{CastlingRights, Color, File, PieceType, Square};

struct Keys {
    pieces: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    en_passant: [u64; 8],
    black_to_move: u64,
}

const SEED: u64 = 0x5249_4e43_4845_5353; // "RINCHESS"

static KEYS: Keys = generate();

/// Advances a SplitMix64 state and returns its next output.
const fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

const fn generate() -> Keys {
    let mut state = SEED;
    let mut keys = Keys {
        pieces: [[[0; 64]; 6]; 2],
        castling: [0; 16],
        en_passant: [0; 8],
        black_to_move: 0,
    };
    let mut i = 0;
    while i < 2 * 6 * 64 {
        keys.pieces[i / (6 * 64)][i / 64 % 6][i % 64] = next(&mut state);
        i += 1;
    }
    let mut i = 0;
    while i < 16 {
        keys.castling[i] = next(&mut state);
        i += 1;
    }
    let mut i = 0;
    while i < 8 {
        keys.en_passant[i] = next(&mut state);
        i += 1;
    }
    keys.black_to_move = next(&mut state);
    keys
}

#[inline]
pub(crate) fn piece(color: Color, piece_type: PieceType, square: Square) -> u64 {
    KEYS.pieces[color.index()][piece_type.index()][square.index()]
}

#[inline]
pub(crate) fn castling(rights: CastlingRights) -> u64 {
    KEYS.castling[rights.index()]
}

#[inline]
pub(crate) fn en_passant(file: File) -> u64 {
    KEYS.en_passant[file.index()]
}

#[inline]
pub(crate) fn black_to_move() -> u64 {
    KEYS.black_to_move
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn keys_are_nonzero_and_distinct() {
        let mut keys: HashSet<u64> = KEYS.pieces.iter().flatten().flatten().copied().collect();
        keys.extend(KEYS.castling);
        keys.extend(KEYS.en_passant);
        keys.insert(KEYS.black_to_move);
        assert_eq!(keys.len(), 2 * 6 * 64 + 16 + 8 + 1);
        assert!(!keys.contains(&0));
    }

    #[test]
    fn generator_matches_the_published_splitmix64_sequence() {
        let mut state = 1_234_567;
        assert_eq!(next(&mut state), 6_457_827_717_110_365_317);
        assert_eq!(next(&mut state), 3_203_168_211_198_807_973);
    }
}
