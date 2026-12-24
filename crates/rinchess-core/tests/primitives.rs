//! Behavior of the fundamental value types.

use rinchess_core::{
    Bitboard, CastlingRights, CastlingSide, Color, File, Move, MoveKind, MoveList, Piece,
    PieceType, PromotionPiece, Rank, Square,
};
use std::collections::HashSet;

#[test]
fn squares_use_little_endian_rank_file_mapping() {
    for (square, index) in [
        (Square::A1, 0),
        (Square::B1, 1),
        (Square::H1, 7),
        (Square::A2, 8),
        (Square::H8, 63),
    ] {
        assert_eq!(square.index(), index);
        assert_eq!(Square::from_index(index), Some(square));
    }
    assert_eq!(Square::from_index(64), None);
    assert_eq!(Square::from_index(usize::MAX), None);
}

#[test]
fn square_coordinates_round_trip() {
    assert_eq!(Square::ALL.len(), 64);
    for (index, square) in Square::ALL.into_iter().enumerate() {
        assert_eq!(square.index(), index);
        assert_eq!(square.file().index(), index % 8);
        assert_eq!(square.rank().index(), index / 8);
        assert_eq!(Square::new(square.file(), square.rank()), square);
        assert_eq!(square.to_string().parse(), Ok(square));
    }
    assert_eq!(Square::new(File::E, Rank::Fourth), Square::E4);
    assert_eq!(Square::E4.to_string(), "e4");
}

#[test]
fn malformed_square_names_are_rejected() {
    for text in ["", "e", "e9", "i1", "E4", "e44", "4e", "é", "e0", " e4"] {
        assert!(text.parse::<Square>().is_err(), "{text:?} was accepted");
    }
}

#[test]
fn files_and_ranks_convert_from_indices() {
    for index in 0..8 {
        assert_eq!(File::from_index(index).unwrap().index(), index);
        assert_eq!(Rank::from_index(index).unwrap().index(), index);
    }
    assert_eq!(File::from_index(8), None);
    assert_eq!(Rank::from_index(8), None);
}

#[test]
fn color_opposite_is_an_involution() {
    assert_eq!(Color::White.opposite(), Color::Black);
    assert_eq!(!Color::Black, Color::White);
}

#[test]
fn pieces_round_trip_through_fen_letters() {
    let letters = "PNBRQKpnbrqk";
    let mut seen = HashSet::new();
    for letter in letters.chars() {
        let piece = Piece::from_char(letter).unwrap();
        assert_eq!(piece.to_char(), letter);
        assert_eq!(piece.color == Color::White, letter.is_ascii_uppercase());
        seen.insert(piece);
    }
    assert_eq!(seen.len(), 12);
    assert_eq!(
        Piece::from_char('n'),
        Some(Piece::new(Color::Black, PieceType::Knight))
    );
    assert_eq!(Piece::from_char('x'), None);
    assert_eq!(Piece::from_char('♔'), None);
}

#[test]
fn bitboard_set_operations() {
    let mut board = Bitboard::EMPTY;
    assert!(board.is_empty());
    assert_eq!(board.first(), None);
    board.insert(Square::H8);
    board.insert(Square::A1);
    board.insert(Square::A1);
    assert_eq!(board.bits(), 1 | 1 << 63);
    assert_eq!(board.count(), 2);
    assert!(board.contains(Square::A1) && !board.contains(Square::B1));
    assert!(board.has_multiple());
    assert_eq!(board.first(), Some(Square::A1));
    board.remove(Square::A1);
    board.remove(Square::A1);
    assert_eq!(board, Bitboard::from(Square::H8));
    assert!(!board.has_multiple());

    let a = Bitboard::from_bits(0b1100);
    let b = Bitboard::from_bits(0b1010);
    assert_eq!((a & b).bits(), 0b1000);
    assert_eq!((a | b).bits(), 0b1110);
    assert_eq!((a ^ b).bits(), 0b0110);
    assert_eq!((a - b).bits(), 0b0100);
    assert_eq!((!Bitboard::EMPTY), Bitboard::FULL);
}

#[test]
fn bitboard_iterates_in_ascending_square_order() {
    let squares = [Square::C1, Square::A4, Square::D5, Square::H8];
    let board: Bitboard = squares.into_iter().rev().collect();
    let iter = board.into_iter();
    assert_eq!(iter.len(), 4);
    assert_eq!(iter.collect::<Vec<_>>(), squares);
}

#[test]
fn bitboard_files_and_ranks_partition_the_board() {
    for square in Square::ALL {
        for file in File::ALL {
            assert_eq!(Bitboard::file(file).contains(square), square.file() == file);
        }
        for rank in Rank::ALL {
            assert_eq!(Bitboard::rank(rank).contains(square), square.rank() == rank);
        }
    }
}

#[test]
fn bitboard_display_puts_rank_eight_on_top() {
    let text = Bitboard::from(Square::A8).to_string();
    assert!(text.starts_with("X . . . . . . ."), "{text}");
    assert_eq!(text.lines().count(), 8);
}

#[test]
fn castling_rights_track_each_side_independently() {
    let mut rights = CastlingRights::NONE;
    assert_eq!(rights.to_string(), "-");
    rights = rights.with(Color::Black, CastlingSide::Queenside);
    rights = rights.with(Color::White, CastlingSide::Kingside);
    assert_eq!(rights.to_string(), "Kq");
    assert!(rights.has(Color::White, CastlingSide::Kingside));
    assert!(!rights.has(Color::White, CastlingSide::Queenside));
    assert!(!rights.has(Color::Black, CastlingSide::Kingside));
    assert!(rights.has(Color::Black, CastlingSide::Queenside));
    rights = rights.without(Color::White, CastlingSide::Kingside);
    assert_eq!(rights.to_string(), "q");
    assert_eq!(CastlingRights::ALL.to_string(), "KQkq");
}

fn all_move_kinds() -> Vec<MoveKind> {
    let mut kinds = vec![
        MoveKind::Quiet,
        MoveKind::DoublePawnPush,
        MoveKind::KingsideCastle,
        MoveKind::QueensideCastle,
        MoveKind::Capture,
        MoveKind::EnPassant,
    ];
    for piece in PromotionPiece::ALL {
        kinds.push(MoveKind::Promotion(piece));
        kinds.push(MoveKind::PromotionCapture(piece));
    }
    kinds
}

#[test]
fn moves_encode_every_component_losslessly() {
    let mut seen = HashSet::new();
    for from in Square::ALL {
        for to in Square::ALL {
            for kind in all_move_kinds() {
                let mv = Move::new(from, to, kind);
                assert_eq!((mv.from(), mv.to(), mv.kind()), (from, to, kind));
                assert!(seen.insert(mv));
            }
        }
    }
    assert_eq!(size_of::<Move>(), 2);
}

#[test]
fn move_predicates_follow_the_kind() {
    for kind in all_move_kinds() {
        let mv = Move::new(Square::E2, Square::E4, kind);
        let capture = matches!(
            kind,
            MoveKind::Capture | MoveKind::EnPassant | MoveKind::PromotionCapture(_)
        );
        let castle = matches!(kind, MoveKind::KingsideCastle | MoveKind::QueensideCastle);
        let promotion = match kind {
            MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) => Some(p),
            _ => None,
        };
        assert_eq!(mv.is_capture(), capture, "{kind:?}");
        assert_eq!(mv.is_castling(), castle, "{kind:?}");
        assert_eq!(mv.promotion(), promotion, "{kind:?}");
    }
}

#[test]
fn moves_format_as_uci() {
    let quiet = Move::new(Square::E2, Square::E4, MoveKind::DoublePawnPush);
    assert_eq!(quiet.to_string(), "e2e4");
    let castle = Move::new(Square::E1, Square::G1, MoveKind::KingsideCastle);
    assert_eq!(castle.to_string(), "e1g1");
    for (piece, suffix) in PromotionPiece::ALL.into_iter().zip(["n", "b", "r", "q"]) {
        let mv = Move::new(Square::A7, Square::B8, MoveKind::PromotionCapture(piece));
        assert_eq!(mv.to_string(), format!("a7b8{suffix}"));
    }
}

#[test]
fn move_list_behaves_like_a_slice() {
    let mut list = MoveList::new();
    assert!(list.is_empty());
    let a = Move::new(Square::E2, Square::E4, MoveKind::DoublePawnPush);
    let b = Move::new(Square::G1, Square::F3, MoveKind::Quiet);
    list.push(a);
    list.push(b);
    assert_eq!(list.as_slice(), &[a, b]);
    assert_eq!(list[1], b);
    assert_eq!(list.iter().copied().collect::<Vec<_>>(), vec![a, b]);
    assert_eq!((&list).into_iter().count(), 2);
    assert_eq!(list.clone(), list);
    list.clear();
    assert_eq!(list.len(), 0);
    assert_ne!(list, {
        let mut other = MoveList::new();
        other.push(a);
        other
    });
}

#[test]
#[should_panic]
fn move_list_overflow_is_loud_rather_than_silent() {
    let mut list = MoveList::new();
    for _ in 0..=MoveList::CAPACITY {
        list.push(Move::new(Square::E2, Square::E4, MoveKind::Quiet));
    }
}
