//! Incremental state updates and their exact reversal.

mod common;

use common::{assert_consistent, position};
use rinchess_core::{Color, Move, MoveKind, Position, Square, Undo};

/// Plays a move, checks the resulting FEN, and checks exact restoration.
fn check(before: &str, uci: &str, after: &str) {
    let mut position = position(before);
    let original = position.clone();
    let mv = position
        .parse_uci(uci)
        .unwrap_or_else(|error| panic!("{before} {uci}: {error}"));
    let undo = position.make_move(mv).unwrap();
    assert_eq!(position.to_fen(), after, "{before} {uci}");
    assert_eq!(position, common::position(after));
    assert_consistent(&position);
    position.unmake_move(mv, undo);
    assert_eq!(position, original, "{before} {uci}");
    assert_consistent(&position);
}

#[test]
fn quiet_moves_and_double_pushes() {
    check(
        common::START,
        "g1f3",
        "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1",
    );
    check(
        common::START,
        "e2e4",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    );
    check(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "g8f6",
        "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",
    );
}

#[test]
fn captures_reset_the_halfmove_clock() {
    check(
        "4k3/8/8/3p4/8/2N5/8/4K3 w - - 17 30",
        "c3d5",
        "4k3/8/8/3N4/8/8/8/4K3 b - - 0 30",
    );
    check(
        "4k3/8/8/8/8/8/4P3/4K3 w - - 17 30",
        "e2e3",
        "4k3/8/8/8/8/4P3/8/4K3 b - - 0 30",
    );
}

#[test]
fn en_passant_removes_the_passed_pawn() {
    check(
        "4k3/8/8/3Pp3/8/8/8/4K3 w - e6 0 9",
        "d5e6",
        "4k3/8/4P3/8/8/8/8/4K3 b - - 0 9",
    );
    check(
        "4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 9",
        "d4e3",
        "4k3/8/8/8/8/4p3/8/4K3 w - - 0 10",
    );
}

#[test]
fn castling_moves_both_pieces() {
    let white = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 4 9";
    let black = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 4 9";
    check(white, "e1g1", "r3k2r/8/8/8/8/8/8/R4RK1 b kq - 5 9");
    check(white, "e1c1", "r3k2r/8/8/8/8/8/8/2KR3R b kq - 5 9");
    check(black, "e8g8", "r4rk1/8/8/8/8/8/8/R3K2R w KQ - 5 10");
    check(black, "e8c8", "2kr3r/8/8/8/8/8/8/R3K2R w KQ - 5 10");
}

#[test]
fn castling_rights_are_lost_by_moving_or_capturing() {
    let white = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
    check(white, "e1e2", "r3k2r/8/8/8/8/8/4K3/R6R b kq - 1 1");
    check(white, "a1b1", "r3k2r/8/8/8/8/8/8/1R2K2R b Kkq - 1 1");
    check(white, "h1g1", "r3k2r/8/8/8/8/8/8/R3K1R1 b Qkq - 1 1");
    // Capturing a rook from a rook's home square costs both sides a right.
    check(white, "a1a8", "R3k2r/8/8/8/8/8/8/4K2R b Kk - 0 1");
    check(white, "h1h8", "r3k2R/8/8/8/8/8/8/R3K3 b Qq - 0 1");
    check(
        "r3k2r/8/8/3b4/8/8/8/R3K2R b KQkq - 0 1",
        "d5h1",
        "r3k2r/8/8/8/8/8/8/R3K2b w Qkq - 0 2",
    );
    // Capture by promotion removes the right as well.
    check(
        "r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1",
        "b7a8n",
        "N3k3/8/8/8/8/8/8/4K3 b - - 0 1",
    );
}

#[test]
fn promotions_replace_the_pawn() {
    for (uci, piece) in [
        ("a7a8q", 'Q'),
        ("a7a8r", 'R'),
        ("a7a8b", 'B'),
        ("a7a8n", 'N'),
    ] {
        check(
            "8/P6k/8/8/8/8/8/K7 w - - 3 1",
            uci,
            &format!("{piece}7/7k/8/8/8/8/8/K7 b - - 0 1"),
        );
    }
    check(
        "7k/8/8/8/8/8/p6K/1N6 b - - 3 1",
        "a2b1q",
        "7k/8/8/8/8/8/7K/1q6 w - - 0 2",
    );
}

#[test]
fn counters_saturate_and_are_restored_exactly() {
    check(
        "4k3/8/8/8/8/8/8/4K3 b - - 4294967295 4294967295",
        "e8e7",
        "8/4k3/8/8/8/8/8/4K3 w - - 4294967295 4294967295",
    );
}

#[test]
fn illegal_moves_leave_the_position_unchanged() {
    for fen in common::SEEDS {
        let mut position = position(fen);
        let original = position.clone();
        for from in Square::ALL {
            for to in Square::ALL {
                for kind in [MoveKind::Quiet, MoveKind::Capture, MoveKind::KingsideCastle] {
                    let mv = Move::new(from, to, kind);
                    if original.is_legal(mv) {
                        continue;
                    }
                    let error = position.make_move(mv).unwrap_err();
                    assert_eq!(error.0, mv);
                    assert_eq!(position, original);
                }
            }
        }
    }
}

/// Visits every legal line to a fixed depth, checking all invariants.
fn walk(position: &mut Position, depth: u32) {
    assert_consistent(position);
    if depth == 0 {
        return;
    }
    let original = position.clone();
    for &mv in &position.legal_moves() {
        let mover = position.side_to_move();
        let undo: Undo = position.make_legal_move(mv);
        assert!(!position.is_attacked_by(position.king_square(mover), !mover));
        assert_eq!(position.side_to_move(), !mover);
        // An independently parsed position must agree on everything.
        assert_eq!(common::position(&position.to_fen()), *position);
        walk(position, depth - 1);
        position.unmake_move(mv, undo);
        assert_eq!(*position, original, "{mv:?}");
    }
}

#[test]
fn every_line_to_depth_two_is_exactly_reversible() {
    for fen in common::SEEDS {
        walk(&mut position(fen), 2);
    }
}

#[test]
fn state_types_stay_compact() {
    assert_eq!(size_of::<Position>(), 152);
    assert_eq!(size_of::<Undo>(), 24);
    assert_eq!(size_of::<Move>(), 2);
    assert_eq!(size_of::<Color>(), 1);
}
