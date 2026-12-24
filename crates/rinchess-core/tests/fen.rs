//! FEN parsing, validation, and serialization.

use rinchess_core::{
    CastlingRights, CastlingSide, Color, FenError, Piece, Position, PositionError, Rank, Square,
};

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

fn error(fen: &str) -> FenError {
    match Position::from_fen(fen) {
        Ok(_) => panic!("{fen:?} was accepted"),
        Err(error) => {
            assert!(!error.to_string().is_empty());
            error
        }
    }
}

fn position_error(fen: &str) -> PositionError {
    match error(fen) {
        FenError::InvalidPosition(error) => error,
        other => panic!("{fen:?} failed with {other:?}"),
    }
}

#[test]
fn starting_position_matches_its_fen() {
    let position = Position::from_fen(START).unwrap();
    assert_eq!(position, Position::startpos());
    assert_eq!(position, Position::default());
    assert_eq!(position.to_fen(), START);
    assert_eq!(START.parse(), Ok(position));
}

#[test]
fn all_six_fields_are_read() {
    let position = Position::from_fen("r3k2r/8/8/8/3pP3/8/8/R3K2R b Kq e3 0 42").unwrap();
    assert_eq!(position.side_to_move(), Color::Black);
    assert_eq!(
        position.castling_rights(),
        CastlingRights::NONE
            .with(Color::White, CastlingSide::Kingside)
            .with(Color::Black, CastlingSide::Queenside)
    );
    assert_eq!(position.en_passant_target(), Some(Square::E3));
    assert_eq!(position.halfmove_clock(), 0);
    assert_eq!(position.fullmove_number(), 42);
    assert_eq!(position.piece_at(Square::D4), Piece::from_char('p'));
    assert_eq!(position.piece_at(Square::A1), Piece::from_char('R'));
    assert_eq!(position.piece_at(Square::D5), None);
}

#[test]
fn valid_fens_round_trip_exactly() {
    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 13 57",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
        "4k3/8/8/8/8/8/8/4K3 b - - 4294967295 4294967295",
    ] {
        assert_eq!(Position::from_fen(fen).unwrap().to_fen(), fen);
    }
}

#[test]
fn castling_letters_are_accepted_in_any_order_and_normalized() {
    let position = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w qKkQ - 0 1").unwrap();
    assert_eq!(position.to_fen(), "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
}

#[test]
fn field_count_must_be_six() {
    assert_eq!(error(""), FenError::WrongFieldCount(0));
    assert_eq!(error("8/8/8/8/8/8/8/8 w - -"), FenError::WrongFieldCount(4));
    assert_eq!(
        error(&format!("{START} extra")),
        FenError::WrongFieldCount(7)
    );
}

#[test]
fn malformed_boards_are_rejected() {
    let board = |board: &str| error(&format!("{board} w - - 0 1"));
    assert_eq!(board("8/8/8/8/8/8/8"), FenError::WrongRankCount(7));
    assert_eq!(board("8/8/8/8/8/8/8/8/8"), FenError::WrongRankCount(9));
    assert_eq!(
        board("k6/8/8/8/8/8/8/K7"),
        FenError::WrongRankLength(Rank::Eighth)
    );
    assert_eq!(
        board("k7/8/8/8/8/8/8/K8"),
        FenError::WrongRankLength(Rank::First)
    );
    assert_eq!(
        board("k7/ppppppppp/8/8/8/8/8/K7"),
        FenError::WrongRankLength(Rank::Seventh)
    );
    assert_eq!(
        board("k7//8/8/8/8/8/K7"),
        FenError::WrongRankLength(Rank::Seventh)
    );
    assert_eq!(
        board("k7/44/8/8/8/8/8/K7"),
        FenError::AdjacentDigits(Rank::Seventh)
    );
    assert_eq!(
        board("k7/9/8/8/8/8/8/K7"),
        FenError::InvalidBoardCharacter('9')
    );
    assert_eq!(
        board("k7/08/8/8/8/8/8/K7"),
        FenError::InvalidBoardCharacter('0')
    );
    assert_eq!(
        board("k7/x7/8/8/8/8/8/K7"),
        FenError::InvalidBoardCharacter('x')
    );
    assert_eq!(
        board("k7/é7/8/8/8/8/8/K7"),
        FenError::InvalidBoardCharacter('é')
    );
}

#[test]
fn malformed_scalar_fields_are_rejected() {
    let fields = |rest: &str| error(&format!("r3k2r/8/8/8/8/8/8/R3K2R {rest}"));
    for side in ["W", "white", "-", "é"] {
        assert_eq!(
            fields(&format!("{side} - - 0 1")),
            FenError::InvalidSideToMove
        );
    }
    for rights in ["KK", "KQkqK", "X", "K-", "--", "HAha", "é"] {
        assert_eq!(
            fields(&format!("w {rights} - 0 1")),
            FenError::InvalidCastlingField
        );
    }
    for square in ["e9", "E3", "e", "--", "e33", "é"] {
        assert_eq!(
            fields(&format!("w - {square} 0 1")),
            FenError::InvalidEnPassantField
        );
    }
    for number in ["-1", "+1", "x", "1.0", "4294967296", "١"] {
        assert_eq!(
            fields(&format!("w - - {number} 1")),
            FenError::InvalidHalfmoveClock
        );
        assert_eq!(
            fields(&format!("w - - 0 {number}")),
            FenError::InvalidFullmoveNumber
        );
    }
    assert_eq!(fields("w - - 0 0"), FenError::InvalidFullmoveNumber);
}

#[test]
fn each_side_needs_exactly_one_king() {
    assert_eq!(
        position_error("8/8/8/8/8/8/8/4K3 w - - 0 1"),
        PositionError::WrongKingCount(Color::Black)
    );
    assert_eq!(
        position_error("4k3/8/8/8/8/8/8/K3K3 w - - 0 1"),
        PositionError::WrongKingCount(Color::White)
    );
}

#[test]
fn pawns_cannot_stand_on_the_back_ranks() {
    assert_eq!(
        position_error("P3k3/8/8/8/8/8/8/4K3 w - - 0 1"),
        PositionError::PawnOnBackRank(Square::A8)
    );
    assert_eq!(
        position_error("4k3/8/8/8/8/8/8/4K2p w - - 0 1"),
        PositionError::PawnOnBackRank(Square::H1)
    );
}

#[test]
fn material_must_be_obtainable_by_promotion() {
    // Nine pawns.
    assert_eq!(
        position_error("4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1"),
        PositionError::ImpossibleMaterial(Color::White)
    );
    // Two queens need one missing pawn.
    assert_eq!(
        position_error("3qkq2/pppppppp/8/8/8/8/8/4K3 b - - 0 1"),
        PositionError::ImpossibleMaterial(Color::Black)
    );
    // Nine queens and no pawns are the limit.
    let nine = "k7/8/8/8/8/8/QQQQ4/QQQQQ2K b - - 0 1";
    assert!(Position::from_fen(nine).is_ok());
    assert_eq!(
        position_error("k7/8/8/8/8/7Q/QQQQ4/QQQQQ2K b - - 0 1"),
        PositionError::ImpossibleMaterial(Color::White)
    );
}

#[test]
fn the_side_that_just_moved_cannot_be_in_check() {
    assert_eq!(
        position_error("4k3/8/8/8/8/8/8/4RK2 w - - 0 1"),
        PositionError::OpponentInCheck
    );
    assert!(Position::from_fen("4k3/8/8/8/8/8/8/4RK2 b - - 0 1").is_ok());
    assert_eq!(
        position_error("8/8/8/3kK3/8/8/8/8 w - - 0 1"),
        PositionError::OpponentInCheck
    );
}

#[test]
fn castling_rights_require_king_and_rook_at_home() {
    for (fen, color, side) in [
        (
            "r3k2r/8/8/8/8/8/8/R3K3 w K - 0 1",
            Color::White,
            CastlingSide::Kingside,
        ),
        (
            "r3k2r/8/8/8/8/8/8/4K2R w Q - 0 1",
            Color::White,
            CastlingSide::Queenside,
        ),
        (
            "r2k3r/8/8/8/8/8/8/R3K2R w k - 0 1",
            Color::Black,
            CastlingSide::Kingside,
        ),
        (
            "R3k2r/8/8/8/8/8/8/4K3 b q - 0 1",
            Color::Black,
            CastlingSide::Queenside,
        ),
    ] {
        assert_eq!(
            position_error(fen),
            PositionError::InvalidCastlingRight(color, side),
            "{fen}"
        );
    }
}

#[test]
fn en_passant_target_must_follow_a_double_push() {
    for fen in [
        // Wrong rank for the side to move.
        "4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1",
        // No pawn that could have advanced.
        "4k3/8/8/8/8/8/8/4K3 b - e3 0 1",
        // The pawn belongs to the side to move.
        "4k3/8/8/8/4p3/8/8/4K3 b - e3 0 1",
        // The target square is occupied.
        "4k3/8/8/8/4P3/4N3/8/4K3 b - e3 0 1",
        // The origin square is occupied.
        "4k3/8/8/8/4P3/8/4N3/4K3 b - e3 0 1",
    ] {
        assert!(
            matches!(
                position_error(fen),
                PositionError::InvalidEnPassantTarget(_)
            ),
            "{fen}"
        );
    }
}

#[test]
fn raw_en_passant_target_survives_even_when_no_capture_exists() {
    let fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1";
    let position = Position::from_fen(fen).unwrap();
    assert_eq!(position.en_passant_target(), Some(Square::E3));
    assert_eq!(position.legal_en_passant_target(), None);
    assert_eq!(position.to_fen(), fen);
}
