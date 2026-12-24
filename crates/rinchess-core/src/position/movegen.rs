//! Strictly legal move generation.
//!
//! Legality is established while generating rather than by trying each move:
//!
//! - King moves are tested against the enemy's attacks with the king lifted
//!   off the board, so it cannot retreat along a checking ray.
//! - In double check only the king moves. In single check other pieces must
//!   capture the checker or block its ray (`check_mask`).
//! - A pinned piece is confined to the line through its king and itself.
//! - En passant is verified by recomputing the attackers of the king, since it
//!   removes two pawns from different squares.
//!
//! One generator serves every query. It is generic over the move categories
//! wanted and over a [`Sink`] that lists, counts, or searches, so each query
//! is compiled without the work it does not need.

use super::{Position, castling_home};
use crate::attacks::{between, bishop_attacks, king_attacks, knight_attacks, line, rook_attacks};
use crate::{
    Bitboard, CastlingSide, Color, Move, MoveKind, MoveList, ParseMoveError, PieceType,
    PromotionPiece, Rank, Square,
};

/// Receives generated moves in batches.
trait Sink {
    /// Accepts a batch. `count` is the exact length of `moves`.
    fn add(&mut self, count: usize, moves: impl Iterator<Item = Move>);

    /// Returns whether generation may stop early.
    #[inline]
    fn is_done(&self) -> bool {
        false
    }
}

impl Sink for MoveList {
    #[inline]
    fn add(&mut self, _count: usize, moves: impl Iterator<Item = Move>) {
        for mv in moves {
            self.push(mv);
        }
    }
}

/// Counts moves without constructing them.
struct Count(usize);

impl Sink for Count {
    #[inline]
    fn add(&mut self, count: usize, _moves: impl Iterator<Item = Move>) {
        self.0 += count;
    }
}

/// Stops at the first batch containing any move.
struct Exists(bool);

impl Sink for Exists {
    #[inline]
    fn add(&mut self, count: usize, _moves: impl Iterator<Item = Move>) {
        self.0 |= count > 0;
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.0
    }
}

/// Looks for one particular move.
struct Contains {
    wanted: Move,
    found: bool,
}

impl Sink for Contains {
    #[inline]
    fn add(&mut self, _count: usize, mut moves: impl Iterator<Item = Move>) {
        self.found |= moves.any(|mv| mv == self.wanted);
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.found
    }
}

/// Emits one piece's moves to a set of destinations.
#[inline]
fn add_piece(sink: &mut impl Sink, from: Square, to: Bitboard, enemy: Bitboard) {
    let quiets = to - enemy;
    let captures = to & enemy;
    for (squares, kind) in [(captures, MoveKind::Capture), (quiets, MoveKind::Quiet)] {
        sink.add(
            squares.count(),
            squares.into_iter().map(|to| Move::new(from, to, kind)),
        );
    }
}

/// Emits pawn moves to `to`, each from the square `step` indices before it.
#[inline]
fn add_pawns(sink: &mut impl Sink, to: Bitboard, step: i8, kind: MoveKind) {
    sink.add(
        to.count(),
        to.into_iter()
            .map(|to| Move::new(step_back(to, step), to, kind)),
    );
}

/// Emits four promotions for each destination.
#[inline]
fn add_promotions(
    sink: &mut impl Sink,
    to: Bitboard,
    step: i8,
    kind: impl Fn(PromotionPiece) -> MoveKind,
) {
    sink.add(
        to.count() * PromotionPiece::ALL.len(),
        to.into_iter().flat_map(|to| {
            PromotionPiece::ALL.map(|piece| Move::new(step_back(to, step), to, kind(piece)))
        }),
    );
}

#[inline]
fn step_back(to: Square, step: i8) -> Square {
    Square::from_low_bits((to as i8 - step) as u8)
}

impl Position {
    /// Returns all legal moves.
    ///
    /// The order is deterministic but otherwise unspecified. The result is
    /// empty exactly when the side to move is checkmated or stalemated. Draw
    /// rules do not affect it.
    #[inline]
    pub fn legal_moves(&self) -> MoveList {
        let mut moves = MoveList::new();
        self.generate::<true, true>(Bitboard::FULL, &mut moves);
        moves
    }

    /// Replaces the contents of `moves` with all legal moves.
    #[inline]
    pub fn legal_moves_into(&self, moves: &mut MoveList) {
        moves.clear();
        self.generate::<true, true>(Bitboard::FULL, moves);
    }

    /// Returns the legal moves that capture: ordinary captures, en passant,
    /// and capturing promotions.
    #[inline]
    pub fn legal_captures(&self) -> MoveList {
        let mut moves = MoveList::new();
        self.generate::<true, false>(Bitboard::FULL, &mut moves);
        moves
    }

    /// Replaces the contents of `moves` with the legal moves that capture. See
    /// [`legal_captures`](Self::legal_captures).
    #[inline]
    pub fn legal_captures_into(&self, moves: &mut MoveList) {
        moves.clear();
        self.generate::<true, false>(Bitboard::FULL, moves);
    }

    /// Returns the legal moves that do not capture, including castling and
    /// **non-capturing promotions**.
    ///
    /// Together with [`legal_captures`](Self::legal_captures) this partitions
    /// the legal moves.
    #[inline]
    pub fn legal_quiets(&self) -> MoveList {
        let mut moves = MoveList::new();
        self.generate::<false, true>(Bitboard::FULL, &mut moves);
        moves
    }

    /// Replaces the contents of `moves` with the legal moves that do not
    /// capture. See [`legal_quiets`](Self::legal_quiets).
    #[inline]
    pub fn legal_quiets_into(&self, moves: &mut MoveList) {
        moves.clear();
        self.generate::<false, true>(Bitboard::FULL, moves);
    }

    /// Returns the number of legal moves without listing them.
    #[inline]
    pub fn legal_move_count(&self) -> usize {
        let mut count = Count(0);
        self.generate::<true, true>(Bitboard::FULL, &mut count);
        count.0
    }

    /// Returns whether the side to move has any legal move.
    #[inline]
    pub fn has_legal_moves(&self) -> bool {
        let mut exists = Exists(false);
        self.generate::<true, true>(Bitboard::FULL, &mut exists);
        exists.0
    }

    /// Returns whether a move is legal here. Its [`MoveKind`] must be the one
    /// generation would assign: a capture encoded as quiet is not legal.
    #[inline]
    pub fn is_legal(&self, mv: Move) -> bool {
        let mut contains = Contains {
            wanted: mv,
            found: false,
        };
        self.generate::<true, true>(mv.from().into(), &mut contains);
        contains.found
    }

    /// Returns whether the side to move is checkmated.
    #[inline]
    pub fn is_checkmate(&self) -> bool {
        self.is_check() && !self.has_legal_moves()
    }

    /// Returns whether the side to move is stalemated.
    #[inline]
    pub fn is_stalemate(&self) -> bool {
        !self.is_check() && !self.has_legal_moves()
    }

    /// Parses a move in UCI notation and matches it with a legal move.
    ///
    /// Castling is written as the king's move, such as `e1g1`. Promotions must
    /// name the piece in lowercase, such as `a7a8q`. The UCI null move `0000`
    /// is not a chess move and is rejected as malformed.
    ///
    /// # Errors
    ///
    /// Returns [`ParseMoveError::Malformed`] if the text is not a UCI move and
    /// [`ParseMoveError::Illegal`] if no legal move matches it.
    pub fn parse_uci(&self, text: &str) -> Result<Move, ParseMoveError> {
        use ParseMoveError::{Illegal, Malformed};
        let square = |range| {
            text.get(range)
                .and_then(|name: &str| name.parse::<Square>().ok())
                .ok_or(Malformed)
        };
        let from = square(0..2)?;
        let to = square(2..4)?;
        let promotion = match &text[4..] {
            "" => None,
            "n" => Some(PromotionPiece::Knight),
            "b" => Some(PromotionPiece::Bishop),
            "r" => Some(PromotionPiece::Rook),
            "q" => Some(PromotionPiece::Queen),
            _ => return Err(Malformed),
        };
        let mut moves = MoveList::new();
        self.generate::<true, true>(from.into(), &mut moves);
        moves
            .iter()
            .copied()
            .find(|mv| mv.to() == to && mv.promotion() == promotion)
            .ok_or(Illegal)
    }

    /// Generates the legal moves of the requested categories whose origin is
    /// in `origins`.
    #[inline]
    fn generate<const CAPTURES: bool, const QUIETS: bool>(
        &self,
        origins: Bitboard,
        sink: &mut impl Sink,
    ) {
        let us = self.side_to_move;
        let king = self.king_square(us);
        let occupied = self.occupied();
        let enemy = self.occupied_by(!us);
        let mut wanted = Bitboard::EMPTY;
        if CAPTURES {
            wanted |= enemy;
        }
        if QUIETS {
            wanted |= !occupied;
        }
        let checkers = self.checkers();

        if origins.contains(king) {
            let without_king = occupied - king.into();
            let safe = (king_attacks(king) & wanted)
                .into_iter()
                .filter(|&to| {
                    self.attackers_with_occupancy(to, !us, without_king)
                        .is_empty()
                })
                .collect();
            add_piece(sink, king, safe, enemy);
            if QUIETS && checkers.is_empty() {
                self.generate_castling(sink);
            }
        }
        if checkers.has_multiple() || sink.is_done() {
            return;
        }

        let check_mask = match checkers.first() {
            Some(checker) => between(king, checker) | checkers,
            None => Bitboard::FULL,
        };
        let wanted = wanted & check_mask;
        let pinned = self.pinned(us);
        let movable = self.occupied_by(us) & origins;
        let of_type = |piece_type| self.pieces_of_type(piece_type) & movable;
        let confine = |from: Square, to: Bitboard| {
            if pinned.contains(from) {
                to & line(king, from)
            } else {
                to
            }
        };

        // A pinned knight can never stay on its pin line.
        for from in of_type(PieceType::Knight) - pinned {
            add_piece(sink, from, knight_attacks(from) & wanted, enemy);
        }
        // Queens contribute their diagonal and straight moves separately.
        for from in of_type(PieceType::Bishop) | of_type(PieceType::Queen) {
            let to = bishop_attacks(from, occupied) & wanted;
            add_piece(sink, from, confine(from, to), enemy);
        }
        for from in of_type(PieceType::Rook) | of_type(PieceType::Queen) {
            let to = rook_attacks(from, occupied) & wanted;
            add_piece(sink, from, confine(from, to), enemy);
        }
        if sink.is_done() {
            return;
        }

        let pawns = of_type(PieceType::Pawn);
        self.generate_pawns::<CAPTURES, QUIETS>(pawns - pinned, check_mask, sink);
        for pawn in pawns & pinned {
            let mask = check_mask & line(king, pawn);
            self.generate_pawns::<CAPTURES, QUIETS>(pawn.into(), mask, sink);
        }
        if CAPTURES && let Some(target) = self.en_passant {
            for from in self.en_passant_candidates(target) & origins {
                if self.en_passant_is_safe(from, target) {
                    let mv = Move::new(from, target, MoveKind::EnPassant);
                    sink.add(1, std::iter::once(mv));
                }
            }
        }
    }

    /// Generates the moves of a set of pawns to destinations in `mask`, except
    /// for en passant.
    #[inline]
    fn generate_pawns<const CAPTURES: bool, const QUIETS: bool>(
        &self,
        pawns: Bitboard,
        mask: Bitboard,
        sink: &mut impl Sink,
    ) {
        let us = self.side_to_move;
        let (forward, double_push_rank, last_rank) = match us {
            Color::White => (8, Rank::Third, Rank::Eighth),
            Color::Black => (-8, Rank::Sixth, Rank::First),
        };
        let last_rank = Bitboard::rank(last_rank);
        let advanced = pawns.forward(us);

        if QUIETS {
            let empty = self.empty_squares();
            let single = advanced & empty;
            let double = (single & Bitboard::rank(double_push_rank)).forward(us) & empty & mask;
            let single = single & mask;
            add_pawns(sink, single - last_rank, forward, MoveKind::Quiet);
            add_pawns(sink, double, 2 * forward, MoveKind::DoublePawnPush);
            add_promotions(sink, single & last_rank, forward, MoveKind::Promotion);
        }
        if CAPTURES {
            let capturable = self.occupied_by(!us) & mask;
            for (to, step) in [
                (advanced.west() & capturable, forward - 1),
                (advanced.east() & capturable, forward + 1),
            ] {
                add_pawns(sink, to - last_rank, step, MoveKind::Capture);
                add_promotions(sink, to & last_rank, step, MoveKind::PromotionCapture);
            }
        }
    }

    /// Generates castling moves. The king must not be in check.
    #[inline]
    fn generate_castling(&self, sink: &mut impl Sink) {
        let us = self.side_to_move;
        for side in CastlingSide::ALL {
            if !self.castling_rights.has(us, side) {
                continue;
            }
            let (king, rook) = castling_home(us, side);
            if !(between(king, rook) & self.occupied()).is_empty() {
                continue;
            }
            let (kind, passed, to) = match (us, side) {
                (Color::White, CastlingSide::Kingside) => {
                    (MoveKind::KingsideCastle, Square::F1, Square::G1)
                }
                (Color::White, CastlingSide::Queenside) => {
                    (MoveKind::QueensideCastle, Square::D1, Square::C1)
                }
                (Color::Black, CastlingSide::Kingside) => {
                    (MoveKind::KingsideCastle, Square::F8, Square::G8)
                }
                (Color::Black, CastlingSide::Queenside) => {
                    (MoveKind::QueensideCastle, Square::D8, Square::C8)
                }
            };
            if !self.is_attacked_by(passed, !us) && !self.is_attacked_by(to, !us) {
                sink.add(1, std::iter::once(Move::new(king, to, kind)));
            }
        }
    }
}
