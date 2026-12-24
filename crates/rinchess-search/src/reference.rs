//! A minimal search used as an oracle for the optimized one.
//!
//! This is textbook negamax. It has no pruning, no caching, and no move
//! ordering, and it takes the rules directly from [`Game`], including
//! repetition and draw claims. It shares nothing with the optimized search
//! except the [`Evaluator`] and the [`Score`] type, so an error would have to be
//! made twice to go unnoticed.
//!
//! It is far slower than [`Preset::PlainNegamax`](crate::Preset::PlainNegamax),
//! which visits the same tree inside the optimized framework. Use that preset
//! for measurements and this module for verification.
//!
//! # Definition
//!
//! The value `V(g, d)` of a game `g` for the side to move, searched to depth
//! `d`, is the first of these that applies:
//!
//! 1. If `g` is over: `-mate` for checkmate, 0 for every draw.
//! 2. If `d = 0`: the leaf value `L(g)`, but at least 0 if a draw can be
//!    claimed.
//! 3. The maximum of `-V(g + m, d - 1)` over all legal moves `m`, and of 0 if a
//!    draw can be claimed, either now or together with any intended move.
//!
//! `L` is the static evaluation or, if enabled, the quiescence value `Q(g, 0)`.
//! At `n` plies from the horizon, `Q(g, n)` is the first of these that applies:
//!
//! 1. If `g` is over: `-mate` for checkmate, 0 for every draw.
//! 2. In check: the maximum of `-Q(g + m, n + 1)` over all legal moves `m`, and
//!    of 0 if a draw can be claimed, either now or together with any intended
//!    move.
//! 3. Otherwise: the maximum of the static evaluation, of 0 if a draw can be
//!    claimed as in 2, and, if `n` is less than `quiescence`, of
//!    `-Q(g + m, n + 1)` over all captures and promotions `m`.
//!
//! The right to claim a draw does not depend on which moves are searched. In
//! case 3 it therefore includes claims with quiet moves.

use crate::{Evaluator, MAX_PLY, Score};
use rinchess_core::{DrawClaim, Game, Move, Termination};

/// The result of a reference search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceResult {
    /// The value of the root for the side to move.
    pub score: Score,
    /// All moves whose own value equals `score`, in generation order. Empty if
    /// the game is over, or if claiming a draw is better than every move.
    pub best_moves: Vec<Move>,
    /// Positions visited down to the horizon, root included. With quiescence
    /// search, the horizon itself counts as quiescence.
    pub nodes: u64,
    /// Positions visited by quiescence search.
    pub quiescence_nodes: u64,
}

/// Searches a game to a fixed depth.
///
/// `quiescence` enables quiescence search with captures up to that many plies
/// beyond the horizon. Without pruning its cost grows quickly with the number
/// of possible captures.
pub fn search<E: Evaluator>(
    game: &Game,
    evaluator: &E,
    depth: u32,
    quiescence: Option<u8>,
) -> ReferenceResult {
    let mut search = Reference {
        game: game.clone(),
        evaluator,
        quiescence,
        root_values: Vec::new(),
        nodes: 0,
        quiescence_nodes: 0,
    };
    let score = search.negamax(depth, 0);
    let mut best_moves = search.root_values;
    best_moves.retain(|&(_, value)| value == score);
    let best_moves = best_moves.into_iter().map(|(mv, _)| mv).collect();
    let (nodes, quiescence_nodes) = (search.nodes, search.quiescence_nodes);
    ReferenceResult {
        score,
        best_moves,
        nodes,
        quiescence_nodes,
    }
}

const CLAIMS: [DrawClaim; 2] = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule];

struct Reference<'a, E> {
    game: Game,
    evaluator: &'a E,
    quiescence: Option<u8>,
    root_values: Vec<(Move, Score)>,
    nodes: u64,
    quiescence_nodes: u64,
}

impl<E: Evaluator> Reference<'_, E> {
    fn negamax(&mut self, depth: u32, ply: usize) -> Score {
        if depth == 0
            && let Some(limit) = self.quiescence
        {
            return self.resolve(u32::from(limit), ply);
        }
        self.nodes += 1;
        if let Some(score) = self.final_score(ply) {
            return score;
        }
        let mut best = self.value_of_claiming();
        if depth == 0 {
            return best.max(self.evaluator.evaluate(self.game.position()));
        }
        for &mv in &self.game.position().legal_moves() {
            let value = self.move_value(mv, |search| search.negamax(depth - 1, ply + 1));
            if ply == 0 {
                self.root_values.push((mv, value));
            }
            best = best.max(value);
        }
        best
    }

    /// Computes `Q`. `captures_left` is the distance to the capture limit.
    fn resolve(&mut self, captures_left: u32, ply: usize) -> Score {
        self.quiescence_nodes += 1;
        assert!(ply < MAX_PLY, "the quiescence tree is too deep");
        if let Some(score) = self.final_score(ply) {
            return score;
        }
        let mut best = self.value_of_claiming();
        let in_check = self.game.position().is_check();
        if !in_check {
            best = best.max(self.evaluator.evaluate(self.game.position()));
        }
        for &mv in &self.game.position().legal_moves() {
            let is_searched =
                in_check || (captures_left > 0 && (mv.is_capture() || mv.promotion().is_some()));
            let value = if is_searched {
                self.move_value(mv, |search| {
                    search.resolve(captures_left.saturating_sub(1), ply + 1)
                })
            } else {
                self.value_of_claiming_with(mv)
            };
            best = best.max(value);
        }
        best
    }

    /// Scores a game that has ended by itself.
    fn final_score(&self, ply: usize) -> Option<Score> {
        self.game.termination().map(|reason| match reason {
            Termination::Checkmate { .. } => Score::mated_in(ply),
            _ => Score::DRAW,
        })
    }

    /// Returns 0 if a draw can be claimed now, or else the worst score.
    fn value_of_claiming(&self) -> Score {
        let claimable = CLAIMS.iter().any(|&claim| self.game.can_claim_draw(claim));
        if claimable {
            Score::DRAW
        } else {
            Score::NEG_INFINITY
        }
    }

    /// Returns 0 if a draw can be claimed with `mv`, or else the worst score.
    fn value_of_claiming_with(&self, mv: Move) -> Score {
        let claimable = CLAIMS
            .iter()
            .any(|&claim| self.game.can_claim_draw_with(claim, mv));
        if claimable {
            Score::DRAW
        } else {
            Score::NEG_INFINITY
        }
    }

    /// Returns the better of playing `mv` and claiming a draw with it.
    fn move_value(&mut self, mv: Move, search: impl FnOnce(&mut Self) -> Score) -> Score {
        let claim = self.value_of_claiming_with(mv);
        self.game.play(mv).expect("the move is legal");
        let score = -search(self);
        self.game.undo();
        score.max(claim)
    }
}
