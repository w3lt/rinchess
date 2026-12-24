//! Chess positions.

mod fen;
mod make;
mod movegen;

pub use make::Undo;

use crate::attacks::{
    between, bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
};
use crate::{
    Bitboard, CastlingRights, CastlingSide, Color, File, Piece, PieceType, PositionError, Rank,
    Square, zobrist,
};
use std::fmt;

/// A chess position: piece placement, side to move, castling rights, en
/// passant target, and move counters.
///
/// A `Position` knows nothing about the moves that led to it. Rules needing
/// history, such as repetition, belong to [`Game`](crate::Game).
///
/// # Representation
///
/// Placement is stored twice: as one bitboard per piece type plus one per
/// color, for set-wise operations, and as an array giving the piece type on
/// each square, for constant-time lookup.
///
/// # Invariants
///
/// Every `Position` satisfies the following, because construction validates
/// them and only legal moves are applied:
///
/// - Both placement representations agree, the piece-type sets are disjoint,
///   and the two color sets partition their union.
/// - Each side has exactly one king, and at most eight pawns plus pieces that
///   must have come from promotions.
/// - No pawn stands on the first or eighth rank.
/// - The side that is not to move is not in check.
/// - A castling right implies that its king and rook are on their home squares.
/// - An en passant target lies directly behind an enemy pawn, and it and the
///   pawn's origin square are empty.
/// - The stored hash equals [`compute_zobrist_hash`](Self::compute_zobrist_hash).
///
/// `==` compares the complete state, counters and raw en passant target
/// included. Use [`repetition_key`](Self::repetition_key) to compare positions
/// as the repetition rules do.
#[derive(Clone, PartialEq, Eq)]
pub struct Position {
    by_type: [Bitboard; 6],
    by_color: [Bitboard; 2],
    piece_types: [Option<PieceType>; 64],
    hash: u64,
    halfmove_clock: u32,
    fullmove_number: u32,
    side_to_move: Color,
    castling_rights: CastlingRights,
    /// The square passed over by the last move if it was a double push,
    /// whether or not a capture is possible.
    en_passant: Option<Square>,
}

/// The identity of a position under the repetition rules.
///
/// Two keys are equal exactly when the positions have the same placement, side
/// to move, castling rights, and *legal* en passant capture possibility. The
/// comparison is exact; the embedded hash only makes mismatches cheap.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RepetitionKey {
    // Compared first by the derived `PartialEq`.
    hash: u64,
    by_type: [Bitboard; 6],
    by_color: [Bitboard; 2],
    side_to_move: Color,
    castling_rights: CastlingRights,
    en_passant: Option<Square>,
}

/// Unvalidated position state.
struct Parts {
    board: [Option<Piece>; 64],
    side_to_move: Color,
    castling_rights: CastlingRights,
    en_passant: Option<Square>,
    halfmove_clock: u32,
    fullmove_number: u32,
}

/// Returns the home squares of the king and rook involved in castling.
const fn castling_home(color: Color, side: CastlingSide) -> (Square, Square) {
    match (color, side) {
        (Color::White, CastlingSide::Kingside) => (Square::E1, Square::H1),
        (Color::White, CastlingSide::Queenside) => (Square::E1, Square::A1),
        (Color::Black, CastlingSide::Kingside) => (Square::E8, Square::H8),
        (Color::Black, CastlingSide::Queenside) => (Square::E8, Square::A8),
    }
}

impl Position {
    /// Returns the standard starting position.
    pub fn startpos() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("the starting position is valid")
    }

    /// Builds a position, checking the invariants listed on [`Position`].
    fn from_parts(parts: Parts) -> Result<Self, PositionError> {
        let mut position = Self {
            by_type: [Bitboard::EMPTY; 6],
            by_color: [Bitboard::EMPTY; 2],
            piece_types: [None; 64],
            hash: 0,
            halfmove_clock: parts.halfmove_clock,
            fullmove_number: parts.fullmove_number,
            side_to_move: parts.side_to_move,
            castling_rights: parts.castling_rights,
            en_passant: parts.en_passant,
        };
        for square in Square::ALL {
            if let Some(piece) = parts.board[square.index()] {
                position.by_type[piece.piece_type.index()].insert(square);
                position.by_color[piece.color.index()].insert(square);
                position.piece_types[square.index()] = Some(piece.piece_type);
            }
        }
        position.validate()?;
        position.hash = position.compute_zobrist_hash();
        Ok(position)
    }

    fn validate(&self) -> Result<(), PositionError> {
        for color in Color::ALL {
            let count = |piece_type| self.pieces(color, piece_type).count();
            if count(PieceType::King) != 1 {
                return Err(PositionError::WrongKingCount(color));
            }
            let promoted = count(PieceType::Queen).saturating_sub(1)
                + count(PieceType::Rook).saturating_sub(2)
                + count(PieceType::Bishop).saturating_sub(2)
                + count(PieceType::Knight).saturating_sub(2);
            if count(PieceType::Pawn) + promoted > 8 {
                return Err(PositionError::ImpossibleMaterial(color));
            }
        }

        let back_ranks = Bitboard::rank(Rank::First) | Bitboard::rank(Rank::Eighth);
        if let Some(square) = (self.pieces_of_type(PieceType::Pawn) & back_ranks).first() {
            return Err(PositionError::PawnOnBackRank(square));
        }

        let us = self.side_to_move;
        if self.is_attacked_by(self.king_square(!us), us) {
            return Err(PositionError::OpponentInCheck);
        }

        for color in Color::ALL {
            for side in CastlingSide::ALL {
                let (king, rook) = castling_home(color, side);
                if self.castling_rights.has(color, side)
                    && !(self.pieces(color, PieceType::King).contains(king)
                        && self.pieces(color, PieceType::Rook).contains(rook))
                {
                    return Err(PositionError::InvalidCastlingRight(color, side));
                }
            }
        }

        if let Some(target) = self.en_passant {
            let rank = match us {
                Color::White => Rank::Sixth,
                Color::Black => Rank::Third,
            };
            let origin = Bitboard::from(target).forward(us);
            let pawn = Bitboard::from(target).forward(!us);
            if target.rank() != rank
                || !((origin | target.into()) & self.occupied()).is_empty()
                || (pawn & self.pieces(!us, PieceType::Pawn)).is_empty()
            {
                return Err(PositionError::InvalidEnPassantTarget(target));
            }
        }
        Ok(())
    }

    /// Returns the pieces of one color and type.
    #[inline]
    pub fn pieces(&self, color: Color, piece_type: PieceType) -> Bitboard {
        self.by_color[color.index()] & self.by_type[piece_type.index()]
    }

    /// Returns the pieces of one type, of both colors.
    #[inline]
    pub fn pieces_of_type(&self, piece_type: PieceType) -> Bitboard {
        self.by_type[piece_type.index()]
    }

    /// Returns the squares occupied by one color.
    #[inline]
    pub fn occupied_by(&self, color: Color) -> Bitboard {
        self.by_color[color.index()]
    }

    /// Returns all occupied squares.
    #[inline]
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    /// Returns all empty squares.
    #[inline]
    pub fn empty_squares(&self) -> Bitboard {
        !self.occupied()
    }

    /// Returns the piece on a square, if any.
    #[inline]
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        let piece_type = self.piece_types[square.index()]?;
        let color = if self.by_color[Color::White.index()].contains(square) {
            Color::White
        } else {
            Color::Black
        };
        Some(Piece::new(color, piece_type))
    }

    /// Returns the location of a king.
    #[inline]
    pub fn king_square(&self, color: Color) -> Square {
        // Exactly one king exists, so the set is never empty.
        let king = self.pieces(color, PieceType::King);
        Square::from_low_bits(king.bits().trailing_zeros() as u8)
    }

    /// Returns the side to move.
    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    /// Returns the castling rights of both sides.
    #[inline]
    pub fn castling_rights(&self) -> CastlingRights {
        self.castling_rights
    }

    /// Returns the raw FEN en passant target: the square passed over by the
    /// last move if that was a double pawn push, whether or not any pawn can
    /// capture there.
    #[inline]
    pub fn en_passant_target(&self) -> Option<Square> {
        self.en_passant
    }

    /// Returns the en passant target if at least one *legal* en passant capture
    /// exists. This is the form relevant to repetition.
    #[inline]
    pub fn legal_en_passant_target(&self) -> Option<Square> {
        let target = self.en_passant?;
        self.en_passant_candidates(target)
            .into_iter()
            .any(|from| self.en_passant_is_safe(from, target))
            .then_some(target)
    }

    /// Returns the number of plies since the last pawn move or capture.
    #[inline]
    pub fn halfmove_clock(&self) -> u32 {
        self.halfmove_clock
    }

    /// Returns the number of the current full move. It starts at 1 and
    /// increases after each move by Black.
    #[inline]
    pub fn fullmove_number(&self) -> u32 {
        self.fullmove_number
    }

    /// Returns the incrementally maintained Zobrist hash.
    ///
    /// It covers placement, side to move, castling rights, and the en passant
    /// file when a legal en passant capture exists. Equal repetition
    /// identities always give equal hashes; the converse is only very likely,
    /// so use [`repetition_key`](Self::repetition_key) where it matters.
    #[inline]
    pub fn zobrist_hash(&self) -> u64 {
        self.hash
    }

    /// Recomputes the Zobrist hash from scratch, for validation.
    pub fn compute_zobrist_hash(&self) -> u64 {
        let mut hash = zobrist::castling(self.castling_rights);
        for color in Color::ALL {
            for piece_type in PieceType::ALL {
                for square in self.pieces(color, piece_type) {
                    hash ^= zobrist::piece(color, piece_type, square);
                }
            }
        }
        if self.side_to_move == Color::Black {
            hash ^= zobrist::black_to_move();
        }
        if let Some(target) = self.legal_en_passant_target() {
            hash ^= zobrist::en_passant(target.file());
        }
        hash
    }

    /// Returns whether the remaining material makes checkmate impossible for
    /// both sides by any series of legal moves.
    ///
    /// The result is `true` exactly when there are no pawns, rooks, or queens
    /// and either
    ///
    /// - there is at most one minor piece in total, or
    /// - all minor pieces are bishops standing on squares of one color.
    ///
    /// # Limitations
    ///
    /// This is sound but incomplete: `true` proves a dead position, while
    /// `false` does not rule one out. It does not detect positions that are
    /// dead for structural reasons, such as a completely locked pawn chain
    /// that no piece can pass, or because every legal continuation is forced
    /// into a dead position or stalemate.
    ///
    /// It never reports positions where mate is merely impossible to *force*,
    /// such as two knights against a bare king.
    pub fn has_dead_material(&self) -> bool {
        const DARK_SQUARES: Bitboard = Bitboard::from_bits(0xaa55_aa55_aa55_aa55);
        let kings = self.pieces_of_type(PieceType::King);
        let bishops = self.pieces_of_type(PieceType::Bishop);
        let minors = bishops | self.pieces_of_type(PieceType::Knight);
        if self.occupied() != kings | minors {
            return false;
        }
        let one_square_color =
            (bishops & DARK_SQUARES).is_empty() || (bishops - DARK_SQUARES).is_empty();
        !minors.has_multiple() || (minors == bishops && one_square_color)
    }

    /// Returns the exact identity of this position under the repetition rules.
    pub fn repetition_key(&self) -> RepetitionKey {
        RepetitionKey {
            hash: self.hash,
            by_type: self.by_type,
            by_color: self.by_color,
            side_to_move: self.side_to_move,
            castling_rights: self.castling_rights,
            en_passant: self.legal_en_passant_target(),
        }
    }

    /// Returns the pieces of `color` attacking a square, whether it is empty or
    /// occupied by either side. Pinned pieces still attack.
    #[inline]
    pub fn attackers_to(&self, square: Square, color: Color) -> Bitboard {
        self.attackers_with_occupancy(square, color, self.occupied())
    }

    /// Returns whether any piece of `color` attacks a square.
    #[inline]
    pub fn is_attacked_by(&self, square: Square, color: Color) -> bool {
        !self.attackers_to(square, color).is_empty()
    }

    /// Returns the enemy pieces giving check to the side to move.
    #[inline]
    pub fn checkers(&self) -> Bitboard {
        let us = self.side_to_move;
        self.attackers_to(self.king_square(us), !us)
    }

    /// Returns whether the side to move is in check. The other side never is.
    #[inline]
    pub fn is_check(&self) -> bool {
        !self.checkers().is_empty()
    }

    /// Returns the pieces of `color` that are absolutely pinned: each is the
    /// only piece between its own king and an enemy slider.
    #[inline]
    pub fn pinned(&self, color: Color) -> Bitboard {
        let king = self.king_square(color);
        let enemies = self.occupied_by(!color);
        let queens = self.pieces_of_type(PieceType::Queen);
        let straight = self.pieces_of_type(PieceType::Rook) | queens;
        let diagonal = self.pieces_of_type(PieceType::Bishop) | queens;
        // Enemy sliders that would give check if `color` had no other pieces.
        let snipers = (rook_attacks(king, enemies) & straight
            | bishop_attacks(king, enemies) & diagonal)
            & enemies;
        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let blockers = between(king, sniper) & self.occupied_by(color);
            if !blockers.has_multiple() {
                pinned |= blockers;
            }
        }
        pinned
    }

    /// Returns the attackers of a square as if `occupied` were the occupancy.
    /// Attackers are taken from the actual placement.
    #[inline]
    fn attackers_with_occupancy(
        &self,
        square: Square,
        color: Color,
        occupied: Bitboard,
    ) -> Bitboard {
        let queens = self.pieces_of_type(PieceType::Queen);
        let straight = self.pieces_of_type(PieceType::Rook) | queens;
        let diagonal = self.pieces_of_type(PieceType::Bishop) | queens;
        (pawn_attacks(!color, square) & self.pieces_of_type(PieceType::Pawn)
            | knight_attacks(square) & self.pieces_of_type(PieceType::Knight)
            | king_attacks(square) & self.pieces_of_type(PieceType::King)
            | bishop_attacks(square, occupied) & diagonal
            | rook_attacks(square, occupied) & straight)
            & self.occupied_by(color)
    }

    /// Returns the pawns of the side to move that attack the target square.
    #[inline]
    fn en_passant_candidates(&self, target: Square) -> Bitboard {
        let us = self.side_to_move;
        pawn_attacks(!us, target) & self.pieces(us, PieceType::Pawn)
    }

    /// Returns whether capturing en passant leaves the mover's king safe.
    ///
    /// The king's attackers are recomputed with the resulting occupancy. That
    /// covers ordinary pins, both pawns leaving the king's rank at once, and
    /// whether the capture resolves an existing check.
    #[inline]
    fn en_passant_is_safe(&self, from: Square, target: Square) -> bool {
        let us = self.side_to_move;
        let captured = Bitboard::from(target).forward(!us);
        let occupied = (self.occupied() - captured - from.into()) | target.into();
        let attackers = self.attackers_with_occupancy(self.king_square(us), !us, occupied);
        (attackers - captured).is_empty()
    }
}

impl Default for Position {
    fn default() -> Self {
        Self::startpos()
    }
}

/// Renders the board from White's point of view with coordinates.
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in Rank::ALL.into_iter().rev() {
            write!(f, "{rank}")?;
            for file in File::ALL {
                let piece = self.piece_at(Square::new(file, rank));
                write!(f, " {}", piece.map_or('.', Piece::to_char))?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position({:?})", self.to_fen())
    }
}
