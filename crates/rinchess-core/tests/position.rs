//! Position accessors, attack queries, and hashing.

use rinchess_core::{Bitboard, CastlingRights, Color, Piece, PieceType, Position, Square};
use std::collections::HashSet;

fn position(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"))
}

fn squares(names: &str) -> Bitboard {
    names
        .split_whitespace()
        .map(|name| name.parse::<Square>().unwrap())
        .collect()
}

#[test]
fn starting_position_accessors() {
    let position = Position::startpos();
    assert_eq!(position.side_to_move(), Color::White);
    assert_eq!(position.castling_rights(), CastlingRights::ALL);
    assert_eq!(position.en_passant_target(), None);
    assert_eq!(position.halfmove_clock(), 0);
    assert_eq!(position.fullmove_number(), 1);
    assert_eq!(position.king_square(Color::White), Square::E1);
    assert_eq!(position.king_square(Color::Black), Square::E8);
    assert_eq!(position.occupied_by(Color::White).bits(), 0xffff);
    assert_eq!(position.occupied_by(Color::Black).bits(), 0xffff << 48);
    assert_eq!(position.occupied().bits(), 0xffff_0000_0000_ffff);
    assert_eq!(position.empty_squares(), !position.occupied());
    assert_eq!(
        position.pieces_of_type(PieceType::Knight),
        squares("b1 g1 b8 g8")
    );
    assert_eq!(
        position.pieces(Color::Black, PieceType::Queen),
        squares("d8")
    );
    assert_eq!(
        position.piece_at(Square::D8),
        Some(Piece::new(Color::Black, PieceType::Queen))
    );
    assert_eq!(position.piece_at(Square::E4), None);
}

#[test]
fn board_display_is_readable() {
    let text = Position::startpos().to_string();
    let expected = "\
8 r n b q k b n r
7 p p p p p p p p
6 . . . . . . . .
5 . . . . . . . .
4 . . . . . . . .
3 . . . . . . . .
2 P P P P P P P P
1 R N B Q K B N R
  a b c d e f g h
";
    assert_eq!(text, expected);
}

#[test]
fn debug_output_contains_the_fen() {
    let position = Position::startpos();
    assert!(format!("{position:?}").contains(&position.to_fen()));
}

#[test]
fn attackers_cover_every_piece_type() {
    // Every white piece type attacks d5, and the black pawn on e6 does too.
    let position = position("k7/8/3KpN2/1Q6/2P1B3/8/8/3R4 b - - 0 1");
    // d6 shields nothing: the d1 rook sees d5 along the open file.
    assert_eq!(
        position.attackers_to(Square::D5, Color::White),
        squares("b5 c4 d1 d6 e4 f6")
    );
    assert_eq!(
        position.attackers_to(Square::D5, Color::Black),
        squares("e6")
    );
    assert!(position.is_attacked_by(Square::D5, Color::Black));
    assert!(!position.is_attacked_by(Square::H8, Color::Black));
}

#[test]
fn attacks_stop_at_blockers_and_include_defended_pieces() {
    let position = position("4k3/8/8/8/8/8/R1P4p/4K3 w - - 0 1");
    assert!(position.is_attacked_by(Square::C2, Color::White));
    assert!(!position.is_attacked_by(Square::D2, Color::Black));
    // Pushing is not attacking.
    assert!(!position.is_attacked_by(Square::C3, Color::White));
    assert!(position.is_attacked_by(Square::G1, Color::Black));
    // The rook is blocked by its own pawn; only the king attacks d2.
    assert_eq!(
        position.attackers_to(Square::D2, Color::White),
        squares("e1")
    );
}

#[test]
fn checkers_are_reported_for_the_side_to_move() {
    assert!(!Position::startpos().is_check());
    assert_eq!(Position::startpos().checkers(), Bitboard::EMPTY);
    let double = position("4k3/8/3N4/8/8/8/8/4RK2 b - - 0 1");
    assert!(double.is_check());
    assert_eq!(double.checkers(), squares("d6 e1"));
}

#[test]
fn pins_require_exactly_one_friendly_blocker() {
    // c3 is pinned by b4 and e4 by e8. d1 is a neighbour, not a blocker.
    let one_blocker = position("4r2k/8/8/8/1b2B3/2N5/8/R2NK3 w - - 0 1");
    assert_eq!(one_blocker.pinned(Color::White), squares("c3 e4"));
    assert_eq!(one_blocker.pinned(Color::Black), Bitboard::EMPTY);
    // Two friendly blockers, or one of each color, pin nothing.
    let two_blockers = position("4r2k/4n3/8/8/1b2B3/2N5/3P4/R3K3 w - - 0 1");
    assert_eq!(two_blockers.pinned(Color::White), Bitboard::EMPTY);
    // A slider only pins along lines it can move on.
    let wrong_slider = position("4b2k/8/8/8/1r2B3/2N5/8/R3K3 w - - 0 1");
    assert_eq!(wrong_slider.pinned(Color::White), Bitboard::EMPTY);
}

#[test]
fn incremental_hash_field_matches_recomputation_after_parsing() {
    let position = Position::startpos();
    assert_eq!(position.zobrist_hash(), position.compute_zobrist_hash());
}

#[test]
fn hash_distinguishes_every_identity_component() {
    let fens = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w Kkq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQq - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K1R1 w Qkq - 0 1",
        "4k3/8/8/2pPp3/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/2pPp3/8/8/8/4K3 w - c6 0 1",
        "4k3/8/8/2pPp3/8/8/8/4K3 w - e6 0 1",
    ];
    let hashes: HashSet<u64> = fens
        .iter()
        .map(|fen| position(fen).zobrist_hash())
        .collect();
    let keys: HashSet<_> = fens
        .iter()
        .map(|fen| position(fen).repetition_key())
        .collect();
    assert_eq!(hashes.len(), fens.len());
    assert_eq!(keys.len(), fens.len());
}

#[test]
fn clocks_do_not_affect_identity() {
    let a = position("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1");
    let b = position("4k3/8/8/8/8/8/8/R3K3 w Q - 37 90");
    assert_ne!(a, b);
    assert_eq!(a.zobrist_hash(), b.zobrist_hash());
    assert_eq!(a.repetition_key(), b.repetition_key());
}

/// Each position has a raw target that no *legal* capture can use.
#[test]
fn unusable_en_passant_targets_do_not_affect_identity() {
    for (reason, with, without) in [
        (
            "no adjacent pawn",
            "4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1",
            "4k3/8/8/8/4P3/8/8/4K3 b - - 0 1",
        ),
        (
            "capturing pawn pinned on its file",
            "3r3k/8/8/3Pp3/8/8/8/3K4 w - e6 0 1",
            "3r3k/8/8/3Pp3/8/8/8/3K4 w - - 0 1",
        ),
        (
            "both pawns leave the king's rank",
            "7k/8/8/K2Pp2r/8/8/8/8 w - e6 0 1",
            "7k/8/8/K2Pp2r/8/8/8/8 w - - 0 1",
        ),
        (
            "unrelated check is not resolved",
            "k3r3/8/8/2Pp4/8/8/8/4K3 w - d6 0 1",
            "k3r3/8/8/2Pp4/8/8/8/4K3 w - - 0 1",
        ),
        (
            "wrong-colored neighbour",
            "4k3/8/8/8/3PP3/8/8/4K3 b - e3 0 1",
            "4k3/8/8/8/3PP3/8/8/4K3 b - - 0 1",
        ),
    ] {
        let (with, without) = (position(with), position(without));
        assert_eq!(with.legal_en_passant_target(), None, "{reason}");
        assert_eq!(with.zobrist_hash(), without.zobrist_hash(), "{reason}");
        assert_eq!(with.repetition_key(), without.repetition_key(), "{reason}");
        assert_ne!(with, without, "{reason}: the raw FEN state still differs");
    }
}

#[test]
fn usable_en_passant_targets_affect_identity() {
    for (with, without) in [
        (
            "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1",
            "4k3/8/8/3Pp3/8/8/8/4K3 w - - 0 1",
        ),
        // The capture removes the checking pawn.
        (
            "7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1",
            "7k/8/8/3pP3/4K3/8/8/8 w - - 0 1",
        ),
        // The same rule applies to Black.
        (
            "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1",
            "4k3/8/8/8/3pP3/8/8/4K3 b - - 0 1",
        ),
    ] {
        let (with, without) = (position(with), position(without));
        assert_eq!(with.legal_en_passant_target(), with.en_passant_target());
        assert!(with.legal_en_passant_target().is_some());
        assert_ne!(with.zobrist_hash(), without.zobrist_hash());
        assert_ne!(with.repetition_key(), without.repetition_key());
    }
}

/// Pinning concrete values guards reproducibility across builds and targets.
/// They were computed with an independent implementation of the key schedule.
#[test]
fn hashes_are_stable_across_platforms_and_releases() {
    for (fen, hash) in [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            0x32b8_b509_b707_e008_u64,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            0xf1e0_da61_9ae9_8e9b,
        ),
        ("4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 1", 0xe2b9_4c42_bb69_940c),
    ] {
        assert_eq!(position(fen).zobrist_hash(), hash, "{fen}");
    }
}
