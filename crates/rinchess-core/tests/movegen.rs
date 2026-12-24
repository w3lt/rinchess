//! Legal move generation, rule by rule.

mod common;

use common::{moves_from, position, uci_moves};
use rinchess_core::{Move, MoveKind, MoveList, Position, PromotionPiece, Square};

#[test]
fn starting_position_has_twenty_moves() {
    let moves = uci_moves(&Position::startpos());
    assert_eq!(moves.len(), 20);
    assert_eq!(moves_from(common::START, "e2"), ["e2e3", "e2e4"]);
    assert_eq!(moves_from(common::START, "g1"), ["g1f3", "g1h3"]);
}

#[test]
fn pinned_pieces_move_only_along_the_pin() {
    // e2 rook pinned on the e-file, c3 knight and d2 bishop on diagonals.
    let fen = "4r1k1/8/8/b7/8/2N5/4R3/4K3 w - - 0 1";
    assert!(moves_from(fen, "c3").is_empty());
    assert_eq!(
        moves_from(fen, "e2"),
        ["e2e3", "e2e4", "e2e5", "e2e6", "e2e7", "e2e8"]
    );
    let diagonal = "6k1/8/8/b7/8/2B5/8/4K3 w - - 0 1";
    assert_eq!(moves_from(diagonal, "c3"), ["c3a5", "c3b4", "c3d2"]);
}

#[test]
fn pinned_pawns_may_push_on_the_file_or_capture_the_pinner() {
    let file = "4r1k1/8/8/8/8/3p4/4P3/4K3 w - - 0 1";
    assert_eq!(moves_from(file, "e2"), ["e2e3", "e2e4"]);
    let diagonal = "6k1/8/8/8/8/6b1/5P2/4K3 w - - 0 1";
    assert_eq!(moves_from(diagonal, "f2"), ["f2g3"]);
    let rank = "6k1/8/8/8/8/8/r3P1K1/8 w - - 0 1";
    assert!(moves_from(rank, "e2").is_empty());
}

#[test]
fn single_check_allows_evasion_block_and_capture() {
    let fen = "4k3/8/8/8/4r3/8/3P1P2/R2QK2N w - - 0 1";
    // Blocks on e2/e3 or king steps; nothing can capture on e4.
    assert_eq!(uci_moves(&position(fen)), ["d1e2", "e1f1"]);
    let capture = "4k3/8/8/8/4r3/8/2B5/3QKR2 w - - 0 1";
    assert!(uci_moves(&position(capture)).contains(&"c2e4".to_owned()));
}

#[test]
fn double_check_allows_only_king_moves() {
    let position = position("4k3/8/3N4/8/8/q7/3p4/4RK2 b - - 0 1");
    assert_eq!(position.checkers().count(), 2);
    assert_eq!(uci_moves(&position), ["e8d7", "e8d8", "e8f8"]);
}

#[test]
fn king_cannot_retreat_along_the_checking_ray() {
    // e3 is shielded by the king itself until it steps there.
    assert_eq!(
        uci_moves(&position("4k3/8/8/8/8/8/4K3/4r3 w - - 0 1")),
        ["e2d2", "e2d3", "e2e1", "e2f2", "e2f3"]
    );
}

#[test]
fn king_cannot_capture_defended_pieces_or_approach_the_other_king() {
    let moves = uci_moves(&position("8/8/8/8/3k4/2p5/3p4/3K4 w - - 0 1"));
    assert_eq!(moves, ["d1c2", "d1e2"]);
}

#[test]
fn castling_requires_a_clear_and_safe_path() {
    let castles = |fen: &str| {
        let king = if fen.contains(" w ") { "e1" } else { "e8" };
        let mut moves: Vec<String> = position(fen)
            .legal_moves()
            .iter()
            .filter(|mv| mv.is_castling())
            .map(|mv| mv.to_string())
            .collect();
        assert!(moves.iter().all(|mv| mv.starts_with(king)));
        moves.sort();
        moves
    };
    let none: [&str; 0] = [];
    assert_eq!(
        castles("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
        ["e1c1", "e1g1"]
    );
    assert_eq!(
        castles("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"),
        ["e8c8", "e8g8"]
    );
    // Missing rights.
    assert_eq!(castles("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1"), ["e1c1"]);
    // In check.
    assert_eq!(castles("4k3/8/8/8/4r3/8/8/R3K2R w KQ - 0 1"), none);
    // Through f1 and d1.
    assert_eq!(castles("4k3/8/8/8/5r2/8/8/R3K2R w KQ - 0 1"), ["e1c1"]);
    assert_eq!(castles("4k3/8/8/8/3r4/8/8/R3K2R w KQ - 0 1"), ["e1g1"]);
    // Into g1 and c1.
    assert_eq!(castles("4k3/8/8/8/6r1/8/8/R3K2R w KQ - 0 1"), ["e1c1"]);
    assert_eq!(castles("4k3/8/8/8/2r5/8/8/R3K2R w KQ - 0 1"), ["e1g1"]);
    // Only the rook passes an attacked square, which is allowed.
    assert_eq!(
        castles("4k3/8/8/8/1r6/8/8/R3K2R w KQ - 0 1"),
        ["e1c1", "e1g1"]
    );
    assert_eq!(castles("4k3/8/8/8/8/8/6p1/R3K3 w Q - 0 1"), ["e1c1"]);
    // Blocked, including the b-file square only the rook crosses.
    assert_eq!(castles("4k3/8/8/8/8/8/8/RN2K1NR w KQ - 0 1"), none);
    assert_eq!(castles("4k3/8/8/8/8/8/8/Rn2Kn1R w KQ - 0 1"), none);
}

#[test]
fn en_passant_is_generated_only_on_the_target() {
    let fen = "4k3/8/8/2pPp3/8/8/8/4K3 w - c6 0 1";
    assert_eq!(moves_from(fen, "d5"), ["d5c6", "d5d6"]);
    let mv = position(fen).parse_uci("d5c6").unwrap();
    assert_eq!(mv.kind(), MoveKind::EnPassant);
    let two = "4k3/8/8/2PpP3/8/8/8/4K3 w - d6 0 1";
    assert_eq!(moves_from(two, "c5"), ["c5c6", "c5d6"]);
    assert_eq!(moves_from(two, "e5"), ["e5d6", "e5e6"]);
}

#[test]
fn en_passant_must_not_expose_the_king() {
    // Both pawns leave the fifth rank.
    assert_eq!(
        moves_from("7k/8/8/K2Pp2r/8/8/8/8 w - e6 0 1", "d5"),
        ["d5d6"]
    );
    // The captured pawn shielded a diagonal.
    assert_eq!(
        moves_from("6bk/8/8/3pP3/8/1K6/8/8 w - d6 0 1", "e5"),
        ["e5e6"]
    );
    // The capturing pawn is pinned on a file, or moves along its diagonal pin.
    assert_eq!(
        moves_from("3r3k/8/8/3Pp3/8/8/8/3K4 w - e6 0 1", "d5"),
        ["d5d6"]
    );
    assert_eq!(
        moves_from("7k/5b2/8/3Pp3/2K5/8/8/8 w - e6 0 1", "d5"),
        ["d5e6"]
    );
}

#[test]
fn en_passant_can_evade_check() {
    // Capturing the checking pawn.
    let moves = uci_moves(&position("7k/8/8/3pP3/4K3/8/8/8 w - d6 0 1"));
    assert!(moves.contains(&"e5d6".to_owned()));
    // Interposing on the target square. No game produces this check, but the
    // position is structurally valid.
    let moves = moves_from("2b4k/8/8/3Pp3/6K1/8/8/8 w - e6 0 1", "d5");
    assert_eq!(moves, ["d5e6"]);
    // It must not be allowed when it resolves nothing.
    let moves = moves_from("k3r3/8/8/2Pp4/8/8/8/4K3 w - d6 0 1", "c5");
    assert!(moves.is_empty());
}

#[test]
fn promotions_offer_all_four_pieces() {
    let fen = "1n5k/P7/8/8/8/8/8/K7 w - - 0 1";
    assert_eq!(
        moves_from(fen, "a7"),
        [
            "a7a8b", "a7a8n", "a7a8q", "a7a8r", "a7b8b", "a7b8n", "a7b8q", "a7b8r"
        ]
    );
    let position = position(fen);
    assert_eq!(
        position.parse_uci("a7a8n").unwrap().kind(),
        MoveKind::Promotion(PromotionPiece::Knight)
    );
    assert_eq!(
        position.parse_uci("a7b8r").unwrap().kind(),
        MoveKind::PromotionCapture(PromotionPiece::Rook)
    );
}

#[test]
fn captures_and_quiets_partition_the_legal_moves() {
    for fen in common::SEEDS {
        let position = position(fen);
        let captures = position.legal_captures();
        let quiets = position.legal_quiets();
        assert!(captures.iter().all(|mv| mv.is_capture()), "{fen}");
        assert!(quiets.iter().all(|mv| !mv.is_capture()), "{fen}");
        let mut union: Vec<_> = captures
            .iter()
            .chain(&quiets)
            .map(Move::to_string)
            .collect();
        union.sort();
        assert_eq!(union, uci_moves(&position), "{fen}");
    }
}

#[test]
fn quiet_promotions_and_castling_are_quiets_not_captures() {
    let position = position("1n5k/P7/8/8/8/8/8/R3K3 w Q - 0 1");
    let captures = position.legal_captures();
    let quiets = position.legal_quiets();
    let promotion = position.parse_uci("a7a8q").unwrap();
    let promotion_capture = position.parse_uci("a7b8q").unwrap();
    let castle = position.parse_uci("e1c1").unwrap();
    assert!(quiets.contains(&promotion) && quiets.contains(&castle));
    assert!(captures.contains(&promotion_capture));
    assert_eq!(captures.len(), 4);
}

#[test]
fn buffers_are_cleared_before_reuse() {
    let mut buffer = MoveList::new();
    position(common::KIWIPETE).legal_moves_into(&mut buffer);
    assert_eq!(buffer.len(), 48);
    Position::startpos().legal_moves_into(&mut buffer);
    assert_eq!(buffer, Position::startpos().legal_moves());
    Position::startpos().legal_captures_into(&mut buffer);
    assert!(buffer.is_empty());
    Position::startpos().legal_quiets_into(&mut buffer);
    assert_eq!(buffer.len(), 20);
}

#[test]
fn count_and_existence_agree_with_the_list() {
    for fen in common::SEEDS {
        let position = position(fen);
        assert_eq!(
            position.legal_move_count(),
            position.legal_moves().len(),
            "{fen}"
        );
        assert_eq!(
            position.has_legal_moves(),
            !position.legal_moves().is_empty()
        );
    }
}

#[test]
fn existence_is_found_whichever_piece_can_move() {
    for (fen, expected) in [
        ("k7/8/8/8/8/6q1/P7/7K w - - 0 1", &["a2a3", "a2a4"][..]),
        // The only move is an en passant capture.
        ("k7/8/4p3/3pP3/8/6q1/8/7K w - d6 0 1", &["e5d6"]),
        // Only the bishop can move; the king is boxed in and g2 is defended.
        (
            "k7/8/8/8/8/6q1/6r1/5B1K w - - 0 1",
            &["f1a6", "f1b5", "f1c4", "f1d3", "f1e2", "f1g2"],
        ),
        ("k7/8/8/8/8/6q1/8/7K w - - 0 1", &[]),
    ] {
        let position = position(fen);
        assert_eq!(uci_moves(&position), expected, "{fen}");
        assert_eq!(position.has_legal_moves(), !expected.is_empty(), "{fen}");
        assert_eq!(position.legal_move_count(), expected.len(), "{fen}");
    }
}

/// Every representable move must be judged exactly as the generator does.
#[test]
fn is_legal_agrees_with_generation_for_every_encodable_move() {
    let mut kinds = vec![
        MoveKind::Quiet,
        MoveKind::DoublePawnPush,
        MoveKind::KingsideCastle,
        MoveKind::QueensideCastle,
        MoveKind::Capture,
        MoveKind::EnPassant,
    ];
    for piece in PromotionPiece::ALL {
        kinds.extend([
            MoveKind::Promotion(piece),
            MoveKind::PromotionCapture(piece),
        ]);
    }
    for fen in common::SEEDS {
        let position = position(fen);
        let legal = position.legal_moves();
        for from in Square::ALL {
            for to in Square::ALL {
                for &kind in &kinds {
                    let mv = Move::new(from, to, kind);
                    assert_eq!(position.is_legal(mv), legal.contains(&mv), "{fen} {mv:?}");
                }
            }
        }
    }
}

#[test]
fn checkmate_and_stalemate_are_distinguished() {
    let mate = position("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3");
    assert!(mate.is_checkmate() && !mate.is_stalemate());
    let smothered = position("6rk/5Npp/8/8/8/8/8/6K1 b - - 0 1");
    assert!(smothered.is_checkmate());
    let stalemate = position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    assert!(stalemate.is_stalemate() && !stalemate.is_checkmate());
    let neither = Position::startpos();
    assert!(!neither.is_checkmate() && !neither.is_stalemate());
}

#[test]
fn en_passant_can_be_the_only_answer_to_check() {
    // Ignoring en passant would turn 1. d2-d4+ into mate.
    let position = position("2N5/8/2p5/1pk5/2pP4/2P5/6B1/6K1 b - d3 0 1");
    assert!(position.is_check() && !position.is_checkmate());
    assert_eq!(uci_moves(&position), ["c4d3"]);
}

/// The highest known mobility of any reachable position.
#[test]
fn positions_with_many_moves_fit_the_buffer() {
    let record = position("R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1");
    assert_eq!(record.legal_moves().len(), 218);
}

#[test]
fn uci_parsing_validates_against_the_position() {
    use rinchess_core::ParseMoveError::{Illegal, Malformed};
    let start = Position::startpos();
    assert_eq!(
        start.parse_uci("e2e4").unwrap().kind(),
        MoveKind::DoublePawnPush
    );
    for text in [
        "", "e2", "e2e", "e2e44", "E2E4", "e2e4qq", "e2-e4", "0000", "é2e4", "e7e8k", "e7e8p",
        "e7e8Q", " e2e4",
    ] {
        assert_eq!(start.parse_uci(text), Err(Malformed), "{text:?}");
    }
    for text in ["e2e5", "e7e5", "e4e5", "e2e4q", "e1g1", "e1e1"] {
        assert_eq!(start.parse_uci(text), Err(Illegal), "{text:?}");
    }
    // A promotion must name its piece.
    let promotion = position("7k/P7/8/8/8/8/8/K7 w - - 0 1");
    assert_eq!(promotion.parse_uci("a7a8"), Err(Illegal));
    // Castling is the king's two-square move, not king takes rook.
    let castling = position("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
    assert_eq!(
        castling.parse_uci("e1g1").unwrap().kind(),
        MoveKind::KingsideCastle
    );
    assert_eq!(castling.parse_uci("e1h1"), Err(Illegal));
}
