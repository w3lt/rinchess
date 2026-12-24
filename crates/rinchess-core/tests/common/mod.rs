//! Helpers shared by the integration tests.
#![allow(dead_code)] // Each test binary uses a different subset.

use rinchess_core::{Color, PieceType, Position};

pub const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
pub const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
pub const POSITION_3: &str = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
pub const POSITION_4: &str = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
pub const POSITION_4_MIRRORED: &str =
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1";
pub const POSITION_5: &str = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
pub const POSITION_6: &str =
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";

/// Positions chosen to reach special rules quickly.
pub const SEEDS: &[&str] = &[
    START,
    KIWIPETE,
    POSITION_3,
    POSITION_4,
    POSITION_4_MIRRORED,
    POSITION_5,
    POSITION_6,
    // Castling with little in the way.
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/1b4bq/8/8/8/8/7B/R3K2R b KQkq - 0 1",
    // Promotions on both sides.
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "8/Pk6/8/8/8/8/6Kp/8 w - - 0 1",
    // En passant with pins along ranks, files, and diagonals.
    "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
    "4k3/2p1p3/8/KP1P3r/8/8/2p1p3/4R3 b - - 0 1",
    "8/6bb/8/8/R1pP2k1/4P3/P7/K7 b - d3 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/p1p1p1p1/8/1P1P1P1P/1p1p1p1p/8/P1P1P1P1/K6k w - - 0 1",
    // Many legal moves.
    "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
    // Sparse endgames, which repeat and reach dead positions.
    "8/8/4k3/8/8/3K4/3R4/8 w - - 0 1",
    "8/8/4k3/2n5/8/3KB3/8/8 w - - 0 1",
    "8/5k2/8/2p5/3B4/3K4/8/8 b - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/8/2b1k3/8/8/3KB3/7p/8 b - - 0 1",
];

pub fn position(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"))
}

/// Returns the legal moves in UCI notation, sorted.
pub fn uci_moves(position: &Position) -> Vec<String> {
    let mut moves: Vec<_> = position
        .legal_moves()
        .iter()
        .map(|mv| mv.to_string())
        .collect();
    moves.sort();
    moves
}

/// Returns the sorted legal moves leaving one square.
pub fn moves_from(fen: &str, from: &str) -> Vec<String> {
    let mut moves = uci_moves(&position(fen));
    moves.retain(|mv| mv.starts_with(from));
    moves
}

/// Checks that every redundant representation agrees.
pub fn assert_consistent(position: &Position) {
    let mut occupied = rinchess_core::Bitboard::EMPTY;
    for color in Color::ALL {
        let mut own = rinchess_core::Bitboard::EMPTY;
        for piece_type in PieceType::ALL {
            let pieces = position.pieces(color, piece_type);
            assert!((pieces & occupied).is_empty(), "overlap in {position:?}");
            occupied |= pieces;
            own |= pieces;
            for square in pieces {
                let piece = position.piece_at(square).expect("mailbox misses a piece");
                assert_eq!((piece.color, piece.piece_type), (color, piece_type));
            }
        }
        assert_eq!(own, position.occupied_by(color));
        assert!(
            position
                .pieces(color, PieceType::King)
                .contains(position.king_square(color))
        );
        assert_eq!(position.pieces(color, PieceType::King).count(), 1);
    }
    assert_eq!(occupied, position.occupied());
    assert_eq!(!occupied, position.empty_squares());
    for square in position.empty_squares() {
        assert_eq!(position.piece_at(square), None);
    }
    assert_eq!(
        position.zobrist_hash(),
        position.compute_zobrist_hash(),
        "{position:?}"
    );
}

/// SplitMix64: small, portable, and reproducible from its seed.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a value below `bound`. The modulo bias is irrelevant here.
    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}
