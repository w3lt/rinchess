//! Standard Algebraic Notation.

use crate::{Move, PieceType, Position, Square};
use std::fmt::Write as _;

/// Returns a legal move in Standard Algebraic Notation.
///
/// Which moves are legal, and thus which need to be told apart, comes from the
/// move generator of the core.
pub fn san(position: &Position, mv: Move) -> String {
    let mut text = String::new();
    let piece = position.piece_at(mv.from()).map(|piece| piece.piece_type);
    if mv.is_castling() {
        text += if mv.to().file() > mv.from().file() {
            "O-O"
        } else {
            "O-O-O"
        };
    } else {
        match piece {
            Some(PieceType::Pawn) | None => {
                if mv.is_capture() {
                    let _ = write!(text, "{}", mv.from().file());
                }
            }
            Some(piece) => {
                text.push(piece.to_char().to_ascii_uppercase());
                text += &disambiguation(position, mv, piece);
            }
        }
        if mv.is_capture() {
            text.push('x');
        }
        let _ = write!(text, "{}", mv.to());
        if let Some(promotion) = mv.promotion() {
            text.push('=');
            text.push(promotion.piece_type().to_char().to_ascii_uppercase());
        }
    }
    let mut next = position.clone();
    let _ = next.make_legal_move(mv);
    if next.is_checkmate() {
        text.push('#');
    } else if next.is_check() {
        text.push('+');
    }
    text
}

/// Returns the file, the rank, or both of the origin, whichever is needed first
/// to exclude all other pieces of the same kind.
fn disambiguation(position: &Position, mv: Move, piece: PieceType) -> String {
    let moves = position.legal_moves();
    let others: Vec<Square> = moves
        .iter()
        .filter(|other| other.to() == mv.to() && other.from() != mv.from())
        .map(|other| other.from())
        .filter(|&from| {
            position
                .piece_at(from)
                .is_some_and(|other| other.piece_type == piece)
        })
        .collect();
    let from = mv.from();
    if others.is_empty() {
        String::new()
    } else if others.iter().all(|other| other.file() != from.file()) {
        from.file().to_string()
    } else if others.iter().all(|other| other.rank() != from.rank()) {
        from.rank().to_string()
    } else {
        from.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    fn notation(fen: &str, uci: &str) -> String {
        let position = Position::from_fen(fen).unwrap();
        san(&position, position.parse_uci(uci).unwrap())
    }

    #[test]
    fn moves_are_written_correctly() {
        for (fen, uci, expected) in [
            (START, "e2e4", "e4"),
            (START, "g1f3", "Nf3"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1", "O-O"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1c1", "O-O-O"),
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "O-O+"),
            (
                "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
                "e5f6",
                "exf6",
            ),
            ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", "axb8=Q+"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n", "a8=N"),
            ("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8", "Ra8#"),
            // Two knights on different files, on one file, and three of them.
            ("4k3/8/8/8/8/8/8/1N1K1N2 w - - 0 1", "b1d2", "Nbd2"),
            ("4k3/8/8/1N6/8/8/8/1N1K4 w - - 0 1", "b1a3", "N1a3"),
            ("4k3/8/8/8/1N3N2/8/8/1N1K4 w - - 0 1", "b4d3", "Nbd3"),
            ("6k1/8/8/8/Q6Q/8/8/K6Q w - - 0 1", "h4e4", "Qh4e4"),
            // The other knight is pinned and cannot go there.
            ("4k3/8/8/8/1b6/2N5/8/4K1N1 w - - 0 1", "g1e2", "Ne2"),
        ] {
            assert_eq!(notation(fen, uci), expected, "{fen} {uci}");
        }
    }
}
