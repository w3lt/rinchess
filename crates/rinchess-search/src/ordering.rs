//! Move ordering.
//!
//! Alpha-beta visits the fewest nodes if the best move comes first. Ordering
//! never changes which moves are searched, only when.

use crate::{MAX_PLY, SearchConfig};
use rinchess_core::{Color, Move, MoveKind, PieceType, Position, PromotionPiece};

/// History scores stay within plus or minus this value.
const MAX_HISTORY: i32 = 1 << 14;

/// The distance between the priorities of two classes of moves. It exceeds the
/// spread of priorities within any class.
const CLASS: i32 = 1 << 16;

const PV_MOVE: i32 = 7 * CLASS;
const TABLE_MOVE: i32 = 6 * CLASS;
const QUEEN_PROMOTION: i32 = 5 * CLASS;
const CAPTURE: i32 = 4 * CLASS;
const KILLER: i32 = 3 * CLASS;
/// Quiet moves, adjusted by history, and all moves whose technique is disabled.
const OTHER: i32 = 2 * CLASS;
/// Underpromotions are almost never better than promoting to a queen.
const UNDERPROMOTION: i32 = CLASS;

/// The bits that order moves of equal priority by generation order.
const INDEX_BITS: u32 = 9;

const _: () = assert!(rinchess_core::MoveList::CAPACITY < 1 << INDEX_BITS);
const _: () = assert!(MAX_HISTORY < CLASS / 2 && 8 * CLASS < i32::MAX >> INDEX_BITS);

/// A move waiting to be searched.
///
/// Keys within a node are distinct, so the order is fully determined and
/// independent of how it is computed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    key: i32,
    pub(crate) mv: Move,
}

impl Candidate {
    /// Combines a priority with the move's position in generation order.
    #[inline]
    pub(crate) fn new(mv: Move, priority: i32, index: usize) -> Self {
        let tie_break = (1 << INDEX_BITS) - 1 - index as i32;
        Self {
            key: priority << INDEX_BITS | tie_break,
            mv,
        }
    }
}

/// Moves the best candidate to the front and returns its move.
///
/// Selecting one move at a time avoids sorting moves that a cutoff makes
/// unnecessary.
#[inline]
pub(crate) fn select_first(candidates: &mut [Candidate]) -> Move {
    let mut best = 0;
    for index in 1..candidates.len() {
        if candidates[index].key > candidates[best].key {
            best = index;
        }
    }
    candidates.swap(0, best);
    candidates[0].mv
}

/// What earlier parts of the tree suggest trying first.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Hints {
    pub(crate) pv_move: Option<Move>,
    pub(crate) table_move: Option<Move>,
}

/// Killer moves and history scores.
///
/// Both start empty for every search and are kept between its iterations, so
/// the result of a search never depends on the ordering state of another.
pub(crate) struct Heuristics {
    use_promotions: bool,
    use_captures: bool,
    use_killers: bool,
    use_history: bool,
    /// The last two distinct quiet moves that caused a cutoff at each ply,
    /// latest first.
    killers: [[Option<Move>; 2]; MAX_PLY],
    /// Scores by color, origin, and destination.
    history: [[[i16; 64]; 64]; 2],
}

/// Returns whether a move is ordered by killers and history.
#[inline]
pub(crate) fn is_quiet(mv: Move) -> bool {
    !mv.is_capture() && mv.promotion().is_none()
}

impl Heuristics {
    pub(crate) fn new(config: &SearchConfig) -> Self {
        Self {
            use_promotions: config.order_promotions,
            use_captures: config.order_captures,
            use_killers: config.killer_moves,
            use_history: config.history_heuristic,
            killers: [[None; 2]; MAX_PLY],
            history: [[[0; 64]; 64]; 2],
        }
    }

    /// Returns the priority of a legal move. Larger means earlier.
    ///
    /// Hints and killers only take effect by being equal to a legal move, so
    /// stale or colliding ones are harmless, and no move appears twice.
    #[inline]
    pub(crate) fn priority(&self, position: &Position, mv: Move, ply: usize, hints: Hints) -> i32 {
        if hints.pv_move == Some(mv) {
            return PV_MOVE;
        }
        if hints.table_move == Some(mv) {
            return TABLE_MOVE;
        }
        if self.use_promotions
            && let Some(piece) = mv.promotion()
        {
            let captured = victim(position, mv).map_or(0, |piece| piece as i32 + 1);
            return match piece {
                PromotionPiece::Queen => QUEEN_PROMOTION + captured,
                _ => UNDERPROMOTION + 8 * piece as i32 + captured,
            };
        }
        if mv.is_capture() {
            return if self.use_captures {
                CAPTURE + mvv_lva(position, mv)
            } else {
                OTHER
            };
        }
        if mv.promotion().is_some() {
            return OTHER;
        }
        if self.use_killers {
            let [first, second] = self.killers[ply];
            if first == Some(mv) {
                return KILLER + 1;
            }
            if second == Some(mv) {
                return KILLER;
            }
        }
        if self.use_history {
            let color = position.side_to_move();
            return OTHER + i32::from(*self.history_entry(color, mv));
        }
        OTHER
    }

    /// Learns from a cutoff by `mv`, after `tried` failed to cause one.
    ///
    /// Only quiet moves are recorded. The good move gains and the quiet moves
    /// before it lose `depth²`, since cutoffs high in the tree save more work.
    #[inline]
    pub(crate) fn record_cutoff(
        &mut self,
        color: Color,
        mv: Move,
        tried: &[Candidate],
        depth: u32,
        ply: usize,
    ) {
        if !is_quiet(mv) {
            return;
        }
        if self.use_killers && self.killers[ply][0] != Some(mv) {
            self.killers[ply] = [Some(mv), self.killers[ply][0]];
        }
        if self.use_history {
            let bonus = (depth * depth).min(1024) as i32;
            self.adjust(color, mv, bonus);
            for candidate in tried {
                if is_quiet(candidate.mv) {
                    self.adjust(color, candidate.mv, -bonus);
                }
            }
        }
    }

    /// Moves a history score by `bonus`, less the closer it is to the limit:
    ///
    /// ```text
    /// h ← h + b - h |b| / MAX
    /// ```
    ///
    /// For `|b| ≤ MAX` this keeps `|h| ≤ MAX`, and it makes old results fade as
    /// new ones arrive.
    #[inline]
    fn adjust(&mut self, color: Color, mv: Move, bonus: i32) {
        let entry = &mut self.history[color.index()][mv.from().index()][mv.to().index()];
        let old = i32::from(*entry);
        *entry = (old + bonus - old * bonus.abs() / MAX_HISTORY) as i16;
    }

    #[inline]
    fn history_entry(&self, color: Color, mv: Move) -> &i16 {
        &self.history[color.index()][mv.from().index()][mv.to().index()]
    }
}

/// Returns the captured piece type, also for en passant.
#[inline]
fn victim(position: &Position, mv: Move) -> Option<PieceType> {
    match mv.kind() {
        MoveKind::EnPassant => Some(PieceType::Pawn),
        _ => position.piece_at(mv.to()).map(|piece| piece.piece_type),
    }
}

/// Orders captures by most valuable victim, then least valuable attacker.
#[inline]
fn mvv_lva(position: &Position, mv: Move) -> i32 {
    let victim = victim(position, mv).map_or(0, |piece| piece as i32);
    let attacker = position
        .piece_at(mv.from())
        .map_or(0, |piece| piece.piece_type as i32);
    8 * victim + (PieceType::King as i32 - attacker)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Preset;

    fn ordered(fen: &str, heuristics: &Heuristics, ply: usize, hints: Hints) -> Vec<String> {
        let position = Position::from_fen(fen).unwrap();
        let mut candidates: Vec<_> = position
            .legal_moves()
            .iter()
            .enumerate()
            .map(|(i, &mv)| Candidate::new(mv, heuristics.priority(&position, mv, ply, hints), i))
            .collect();
        (0..candidates.len())
            .map(|start| select_first(&mut candidates[start..]).to_string())
            .collect()
    }

    fn heuristics() -> Heuristics {
        Heuristics::new(&Preset::Full.config())
    }

    // White can promote with and without capturing, and capture a queen with
    // two different pieces.
    const TACTICAL: &str = "1n2k3/P7/8/3q4/4P3/2N5/8/4K3 w - - 0 1";

    #[test]
    fn classes_are_tried_in_order() {
        let position = Position::from_fen(TACTICAL).unwrap();
        let parse = |text| position.parse_uci(text).unwrap();
        let mut heuristics = heuristics();
        heuristics.record_cutoff(Color::White, parse("e1e2"), &[], 3, 5);
        heuristics.record_cutoff(Color::White, parse("c3a4"), &[], 1, 5);
        heuristics.record_cutoff(Color::White, parse("c3b1"), &[], 2, 9);
        let hints = Hints {
            pv_move: Some(parse("e1f1")),
            table_move: Some(parse("e4e5")),
        };
        let order = ordered(TACTICAL, &heuristics, 5, hints);
        let expected = [
            "e1f1",  // principal variation
            "e4e5",  // transposition table
            "a7b8q", // capturing promotion
            "a7a8q", // promotion
            "e4d5",  // queen taken by a pawn
            "c3d5",  // queen taken by a knight
            "c3a4",  // latest killer
            "e1e2",  // earlier killer
            "c3b1",  // history
        ];
        assert_eq!(order[..expected.len()], expected);
        assert!(order[order.len() - 6..].iter().all(|mv| mv.len() == 5));
    }

    #[test]
    fn every_move_appears_once() {
        let position = Position::from_fen(TACTICAL).unwrap();
        let mv = position.parse_uci("c3d5").unwrap();
        let hints = Hints {
            pv_move: Some(mv),
            table_move: Some(mv),
        };
        let mut order = ordered(TACTICAL, &heuristics(), 0, hints);
        order.sort();
        order.dedup();
        assert_eq!(order.len(), position.legal_move_count());
    }

    #[test]
    fn stale_hints_are_ignored() {
        let start = Position::startpos();
        let mv = start.parse_uci("d2d4").unwrap();
        let hints = Hints {
            pv_move: Some(mv),
            table_move: Some(mv),
        };
        let plain = ordered(TACTICAL, &heuristics(), 0, Hints::default());
        assert_eq!(ordered(TACTICAL, &heuristics(), 0, hints), plain);
    }

    #[test]
    fn disabled_techniques_keep_generation_order() {
        let position = Position::from_fen(TACTICAL).unwrap();
        let mut heuristics = Heuristics::new(&Preset::AlphaBeta.config());
        let mv = position.parse_uci("e1e2").unwrap();
        heuristics.record_cutoff(Color::White, mv, &[], 5, 0);
        let generated: Vec<_> = position.legal_moves().iter().map(Move::to_string).collect();
        assert_eq!(
            ordered(TACTICAL, &heuristics, 0, Hints::default()),
            generated
        );
    }

    #[test]
    fn en_passant_counts_as_taking_a_pawn() {
        let fen = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1";
        let order = ordered(fen, &heuristics(), 0, Hints::default());
        assert_eq!(order[0], "e5d6");
    }

    #[test]
    fn history_is_bounded_and_forgets() {
        let mut heuristics = heuristics();
        let mv = Position::startpos().parse_uci("e2e4").unwrap();
        let read = |heuristics: &Heuristics| *heuristics.history_entry(Color::White, mv);
        for _ in 0..100_000 {
            heuristics.adjust(Color::White, mv, 1024);
        }
        let peak = read(&heuristics);
        assert!(i32::from(peak) <= MAX_HISTORY && peak > 10_000);
        for _ in 0..100_000 {
            heuristics.adjust(Color::White, mv, -1024);
        }
        assert_eq!(read(&heuristics), -peak);
    }

    #[test]
    fn captures_are_not_recorded() {
        let position = Position::from_fen(TACTICAL).unwrap();
        let mut heuristics = heuristics();
        let mv = position.parse_uci("e4d5").unwrap();
        heuristics.record_cutoff(Color::White, mv, &[], 5, 0);
        assert_eq!(heuristics.killers[0], [None; 2]);
        assert_eq!(*heuristics.history_entry(Color::White, mv), 0);
    }
}
