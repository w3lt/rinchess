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
//! `L` is the static evaluation or, if enabled, the quiescence value `Q(p)` of
//! the position `p`, which is the first of these that applies:
//!
//! 1. Checkmate, stalemate, and dead positions have their usual value.
//! 2. In check: the maximum of `-Q` over all legal moves.
//! 3. Otherwise: the maximum of the static evaluation and, less than
//!    `quiescence` plies from the horizon, of `-Q` over all captures and
//!    promotions.
//!
//! `Q` depends on the position alone. Repetition and the move counters play no
//! role in it.

use crate::{Evaluator, MAX_PLY, Score};
use rinchess_core::{DrawClaim, Game, Move, Position, Termination};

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
        if depth > 0 || self.quiescence.is_none() {
            self.nodes += 1;
        } else if self.game.termination().is_some() {
            // Otherwise `resolve` counts the leaf.
            self.quiescence_nodes += 1;
        }
        match self.game.termination() {
            Some(Termination::Checkmate { .. }) => return Score::mated_in(ply),
            Some(_) => return Score::DRAW,
            None => {}
        }
        let mut best = if CLAIMS.iter().any(|&claim| self.game.can_claim_draw(claim)) {
            Score::DRAW
        } else {
            Score::NEG_INFINITY
        };
        if depth == 0 {
            let leaf = match self.quiescence {
                None => self.evaluator.evaluate(self.game.position()),
                Some(limit) => {
                    let mut position = self.game.position().clone();
                    self.resolve(&mut position, u32::from(limit), ply)
                }
            };
            return best.max(leaf);
        }
        for &mv in &self.game.position().legal_moves() {
            let value = self.move_value(mv, depth, ply);
            if ply == 0 {
                self.root_values.push((mv, value));
            }
            best = best.max(value);
        }
        best
    }

    /// Returns the better of playing `mv` and claiming a draw with it.
    fn move_value(&mut self, mv: Move, depth: u32, ply: usize) -> Score {
        let claimable = CLAIMS
            .iter()
            .any(|&claim| self.game.can_claim_draw_with(claim, mv));
        self.game.play(mv).expect("the move is legal");
        let score = -self.negamax(depth - 1, ply + 1);
        self.game.undo();
        if claimable {
            score.max(Score::DRAW)
        } else {
            score
        }
    }

    /// Computes `Q`. `captures_left` is the distance to the capture limit.
    fn resolve(&mut self, position: &mut Position, captures_left: u32, ply: usize) -> Score {
        self.quiescence_nodes += 1;
        assert!(ply < MAX_PLY, "the quiescence tree is too deep");
        let mut moves = position.legal_moves();
        let in_check = position.is_check();
        if moves.is_empty() {
            return if in_check {
                Score::mated_in(ply)
            } else {
                Score::DRAW
            };
        }
        if position.has_dead_material() {
            return Score::DRAW;
        }
        let mut best = Score::NEG_INFINITY;
        if !in_check {
            best = self.evaluator.evaluate(position);
            let all = moves.clone();
            moves.clear();
            if captures_left > 0 {
                for &mv in &all {
                    if mv.is_capture() || mv.promotion().is_some() {
                        moves.push(mv);
                    }
                }
            }
        }
        for &mv in &moves {
            let undo = position.make_legal_move(mv);
            let score = -self.resolve(position, captures_left.saturating_sub(1), ply + 1);
            position.unmake_move(mv, undo);
            best = best.max(score);
        }
        best
    }
}
