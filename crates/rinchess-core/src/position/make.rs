//! Applying and reverting moves in place.

use super::{Position, castling_home};
use crate::{
    CastlingRights, CastlingSide, Color, IllegalMove, Move, MoveKind, PieceType, Square, zobrist,
};

/// The state that a move destroys and that cannot be derived from the move.
///
/// The capture square is not stored because the move determines it: the
/// destination, or the square behind it for en passant.
///
/// An `Undo` is only meaningful for the position and move that produced it. It
/// is not `Copy`, and unmaking consumes it, so that it is hard to use twice.
#[derive(Clone, Debug, PartialEq, Eq)]
#[must_use = "a move can only be unmade with its undo information"]
pub struct Undo {
    hash: u64,
    halfmove_clock: u32,
    fullmove_number: u32,
    castling_rights: CastlingRights,
    en_passant: Option<Square>,
    captured: Option<PieceType>,
}

/// `RETAINED_RIGHTS[square]` holds the rights that survive a move from or to a
/// square. Moving or capturing a king or rook at home clears its rights.
static RETAINED_RIGHTS: [CastlingRights; 64] = {
    let mut table = [CastlingRights::ALL; 64];
    let mut i = 0;
    while i < 4 {
        let color = Color::ALL[i / 2];
        let side = CastlingSide::ALL[i % 2];
        let (king, rook) = castling_home(color, side);
        table[king.index()] = table[king.index()].without(color, side);
        table[rook.index()] = table[rook.index()].without(color, side);
        i += 1;
    }
    table
};

/// Returns the rook's origin and destination for a castling move.
#[inline]
fn castling_rook(color: Color, side: CastlingSide) -> (Square, Square) {
    let (_, from) = castling_home(color, side);
    let to = match (color, side) {
        (Color::White, CastlingSide::Kingside) => Square::F1,
        (Color::White, CastlingSide::Queenside) => Square::D1,
        (Color::Black, CastlingSide::Kingside) => Square::F8,
        (Color::Black, CastlingSide::Queenside) => Square::D8,
    };
    (from, to)
}

/// Returns the square of the pawn captured en passant on `target`.
#[inline]
fn en_passant_victim(target: Square) -> Square {
    // One rank toward the board's center: 6th to 5th, or 3rd to 4th.
    Square::from_low_bits(target as u8 ^ 8)
}

impl Position {
    /// Makes a move after checking that it is legal.
    ///
    /// Use this for moves of unknown origin. For moves that legal move
    /// generation just produced, [`make_legal_move`](Self::make_legal_move)
    /// avoids the check.
    ///
    /// # Errors
    ///
    /// Returns [`IllegalMove`] and leaves the position unchanged if the move is
    /// not legal.
    #[inline]
    pub fn make_move(&mut self, mv: Move) -> Result<Undo, IllegalMove> {
        if self.is_legal(mv) {
            Ok(self.make_legal_move(mv))
        } else {
            Err(IllegalMove(mv))
        }
    }

    /// Makes a move that is known to be legal.
    ///
    /// # Precondition
    ///
    /// `mv` must be legal in the current position, for example because
    /// [`legal_moves`](Self::legal_moves) returned it for this very state.
    /// Debug builds check this and panic. In release builds an illegal move
    /// may panic or leave the position in a meaningless state, but it never
    /// causes undefined behavior.
    #[inline]
    pub fn make_legal_move(&mut self, mv: Move) -> Undo {
        debug_assert!(self.is_legal(mv), "{mv:?} is not legal in {self:?}");
        let us = self.side_to_move;
        let (from, to, kind) = (mv.from(), mv.to(), mv.kind());
        let piece_type = self.piece_types[from.index()].expect("a legal move has a moving piece");
        let mut undo = Undo {
            hash: self.hash,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            castling_rights: self.castling_rights,
            en_passant: self.en_passant,
            captured: None,
        };

        let mut hash = self.hash ^ zobrist::black_to_move();
        if let Some(target) = self.legal_en_passant_target() {
            hash ^= zobrist::en_passant(target.file());
        }

        if mv.is_capture() {
            let square = match kind {
                MoveKind::EnPassant => en_passant_victim(to),
                _ => to,
            };
            undo.captured = self.piece_types[square.index()];
            let captured = undo.captured.expect("a legal capture has a victim");
            self.remove(!us, captured, square);
            hash ^= zobrist::piece(!us, captured, square);
        }

        let placed = mv
            .promotion()
            .map_or(piece_type, |piece| piece.piece_type());
        self.remove(us, piece_type, from);
        self.place(us, placed, to);
        hash ^= zobrist::piece(us, piece_type, from) ^ zobrist::piece(us, placed, to);

        if let Some(side) = castling_side(kind) {
            let (rook_from, rook_to) = castling_rook(us, side);
            self.remove(us, PieceType::Rook, rook_from);
            self.place(us, PieceType::Rook, rook_to);
            hash ^= zobrist::piece(us, PieceType::Rook, rook_from)
                ^ zobrist::piece(us, PieceType::Rook, rook_to);
        }

        let rights = self
            .castling_rights
            .intersection(RETAINED_RIGHTS[from.index()])
            .intersection(RETAINED_RIGHTS[to.index()]);
        hash ^= zobrist::castling(self.castling_rights) ^ zobrist::castling(rights);
        self.castling_rights = rights;

        self.halfmove_clock = if piece_type == PieceType::Pawn || mv.is_capture() {
            0
        } else {
            self.halfmove_clock.saturating_add(1)
        };
        if us == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side_to_move = !us;

        self.en_passant = None;
        if kind == MoveKind::DoublePawnPush {
            self.en_passant = Some(en_passant_target(from, to));
            if let Some(target) = self.legal_en_passant_target() {
                hash ^= zobrist::en_passant(target.file());
            }
        }
        self.hash = hash;
        undo
    }

    /// Reverts a move, restoring the exact previous state.
    ///
    /// # Precondition
    ///
    /// `mv` must be the last move made on this position that has not been
    /// unmade, and `undo` must be the value returned when it was made.
    /// Otherwise this may panic or leave the position in a meaningless state,
    /// but it never causes undefined behavior.
    #[inline]
    pub fn unmake_move(&mut self, mv: Move, undo: Undo) {
        let us = !self.side_to_move;
        let (from, to, kind) = (mv.from(), mv.to(), mv.kind());
        let placed = self.piece_types[to.index()].expect("the moved piece is on its destination");
        let piece_type = match mv.promotion() {
            Some(_) => PieceType::Pawn,
            None => placed,
        };

        if let Some(side) = castling_side(kind) {
            let (rook_from, rook_to) = castling_rook(us, side);
            self.remove(us, PieceType::Rook, rook_to);
            self.place(us, PieceType::Rook, rook_from);
        }
        self.remove(us, placed, to);
        self.place(us, piece_type, from);
        if let Some(captured) = undo.captured {
            let square = match kind {
                MoveKind::EnPassant => en_passant_victim(to),
                _ => to,
            };
            self.place(!us, captured, square);
        }

        self.side_to_move = us;
        self.hash = undo.hash;
        self.halfmove_clock = undo.halfmove_clock;
        self.fullmove_number = undo.fullmove_number;
        self.castling_rights = undo.castling_rights;
        self.en_passant = undo.en_passant;
    }

    /// Puts a piece on an empty square, updating both representations.
    #[inline]
    fn place(&mut self, color: Color, piece_type: PieceType, square: Square) {
        self.by_type[piece_type.index()].insert(square);
        self.by_color[color.index()].insert(square);
        self.piece_types[square.index()] = Some(piece_type);
    }

    /// Removes a piece from its square, updating both representations.
    #[inline]
    fn remove(&mut self, color: Color, piece_type: PieceType, square: Square) {
        self.by_type[piece_type.index()].remove(square);
        self.by_color[color.index()].remove(square);
        self.piece_types[square.index()] = None;
    }
}

#[inline]
fn castling_side(kind: MoveKind) -> Option<CastlingSide> {
    match kind {
        MoveKind::KingsideCastle => Some(CastlingSide::Kingside),
        MoveKind::QueensideCastle => Some(CastlingSide::Queenside),
        _ => None,
    }
}

/// Returns the square a double push passes over.
#[inline]
fn en_passant_target(from: Square, to: Square) -> Square {
    Square::from_low_bits((from as u8 + to as u8) / 2)
}
