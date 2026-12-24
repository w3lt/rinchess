//! The recursive search.
//!
//! All functions return *fail-soft* scores for the side to move. With `V` the
//! exact value of a node, a search with window `(alpha, beta)` returns `s` where
//!
//! - `s = V` if `alpha < s < beta`,
//! - `V ≤ s` if `s ≤ alpha` (fail low, `s` is an upper bound),
//! - `V ≥ s` if `s ≥ beta` (fail high, `s` is a lower bound).
//!
//! # History
//!
//! Draws by repetition and by the move counter are decided where a move is
//! made, in [`Searcher::play`], which the main search and quiescence search
//! share. If the position after a move could be claimed as a draw, the move is
//! worth exactly 0 to the player making it, unless it mates: claiming the draw
//! with it guarantees 0, and playing it instead lets the opponent claim, so it
//! can give no more than 0. The position therefore needs no search, and no node
//! below the root is ever claimable itself.
//!
//! Quiescence search does not make every move, but a draw can be claimed with
//! any of them. [`Searcher::can_claim_with_quiet_move`] covers the others.
//!
//! # Reach
//!
//! The transposition table may only reuse a score where the history has the
//! same influence. For this, every node measures its *reach*: how many plies
//! ahead, along reversible moves, its search asked for claims. An irreversible
//! move cuts the connection, since nothing before it can matter afterwards.

use crate::history::PathHistory;
use crate::limits::Budget;
use crate::ordering::{Candidate, Heuristics, Hints, select_first};
use crate::pv::PvTable;
use crate::table::{Bound, MAX_REACH, Record, TranspositionTable};
use crate::{Evaluator, MAX_PLY, Score, ScoreReuse, SearchConfig, SearchStats, SearchTermination};
use rinchess_core::{Bitboard, Color, DrawClaim, Game, Move, MoveList, PieceType, Position, Rank};

/// The search was interrupted. Unwinding with this error restores the root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Interrupted(pub(crate) SearchTermination);

type NodeResult = Result<Score, Interrupted>;

/// Which moves a node considers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveSet {
    All,
    CapturesAndPromotions,
}

/// The state of one search.
///
/// # Invariant
///
/// Between calls, `position`, `history`, `candidates`, and `pv_matched` belong
/// to the current node. Every function leaves them as it found them, also when
/// it is interrupted. `reach` belongs to the current node too, but only grows
/// while the node is searched.
pub(crate) struct Searcher<'a, E> {
    evaluator: &'a E,
    config: &'a SearchConfig,
    table: Option<&'a mut TranspositionTable>,
    budget: Budget<'a>,
    position: Position,
    history: PathHistory,
    /// The largest ply at which the search below the current node has asked for
    /// the history so far, connected to the node by reversible moves only. At
    /// least the ply of the node itself.
    reach: usize,
    heuristics: Box<Heuristics>,
    /// The candidate moves of all nodes on the current path, one after another.
    /// Its capacity covers the deepest path, so it never grows.
    candidates: Vec<Candidate>,
    generated: MoveList,
    pv: PvTable,
    /// The principal variation of the last completed iteration.
    previous_pv: Vec<Move>,
    /// How many moves of `previous_pv` the current path starts with.
    pv_matched: usize,
    pub(crate) stats: SearchStats,
}

impl<'a, E: Evaluator> Searcher<'a, E> {
    pub(crate) fn new(
        game: &Game,
        evaluator: &'a E,
        config: &'a SearchConfig,
        table: Option<&'a mut TranspositionTable>,
        budget: Budget<'a>,
    ) -> Self {
        Self {
            evaluator,
            config,
            table,
            budget,
            position: game.position().clone(),
            history: PathHistory::new(game),
            reach: 0,
            heuristics: Box::new(Heuristics::new(config)),
            candidates: Vec::with_capacity(MAX_PLY * MoveList::CAPACITY),
            generated: MoveList::new(),
            pv: PvTable::new(),
            previous_pv: Vec::new(),
            pv_matched: 0,
            stats: SearchStats::default(),
        }
    }

    /// Searches the root, which must not be terminal, to `depth ≥ 1`.
    ///
    /// The score covers playing any move, or claiming a draw with one. A claim
    /// that needs no move is left to the caller.
    pub(crate) fn search_root(&mut self, depth: u32, alpha: Score, beta: Score) -> NodeResult {
        debug_assert!(depth >= 1 && alpha < beta);
        let path = self.history.len();
        let hash = self.position.zobrist_hash();
        self.reach = 0;
        let result = if self.config.alpha_beta {
            self.alpha_beta(depth, 0, alpha, beta)
        } else {
            self.full_width(depth, 0)
        };
        assert!(
            self.position.zobrist_hash() == hash
                && self.history.len() == path
                && self.candidates.is_empty()
                && self.pv_matched == 0,
            "the search did not restore the root"
        );
        result
    }

    /// Returns the line found by the last search with a score inside its
    /// window.
    pub(crate) fn root_line(&self) -> &[Move] {
        self.pv.root()
    }

    /// Remembers the line of a completed iteration for ordering the next.
    pub(crate) fn follow(&mut self, line: &[Move]) {
        self.previous_pv.clear();
        self.previous_pv.extend_from_slice(line);
    }

    pub(crate) fn budget(&self) -> &Budget<'a> {
        &self.budget
    }

    pub(crate) fn table_occupancy(&self) -> u32 {
        self.table
            .as_ref()
            .map_or(0, |table| table.occupancy_permille())
    }

    pub(crate) fn stats(&self) -> SearchStats {
        SearchStats {
            table: self
                .table
                .as_ref()
                .map_or_else(Default::default, |t| t.stats),
            ..self.stats
        }
    }

    /// Counts a node and checks whether it may be visited.
    #[inline]
    fn enter(&mut self, ply: usize, quiescence: bool) -> Result<(), Interrupted> {
        if let Some(reason) = self.budget.exhausted(self.stats.total_nodes()) {
            return Err(Interrupted(reason));
        }
        if quiescence {
            self.stats.quiescence_nodes += 1;
        } else {
            self.stats.nodes += 1;
        }
        self.stats.selective_depth = self.stats.selective_depth.max(ply as u32);
        self.pv.clear(ply);
        Ok(())
    }

    /// Visits every node. The baseline without any optimization.
    fn full_width(&mut self, depth: u32, ply: usize) -> NodeResult {
        if depth == 0 {
            return self.horizon::<false>(ply, Score::NEG_INFINITY, Score::INFINITY);
        }
        self.enter(ply, false)?;
        if self.position.has_dead_material() {
            return Ok(Score::DRAW);
        }
        let start = self.gather(MoveSet::All, ply, Hints::default());
        let end = self.candidates.len();
        if start == end {
            return Ok(self.score_without_moves(ply));
        }
        let mut best = Score::NEG_INFINITY;
        let mut result = Ok(());
        for index in start..end {
            let mv = self.candidates[index].mv;
            match self.descend::<false>(mv, depth, ply, Score::NEG_INFINITY, Score::INFINITY) {
                Ok(score) if score > best => {
                    best = score;
                    self.pv.extend(ply, mv);
                }
                Ok(_) => {}
                Err(interrupted) => {
                    result = Err(interrupted);
                    break;
                }
            }
        }
        self.candidates.truncate(start);
        result.map(|()| best)
    }

    /// Alpha-beta search, optionally with a transposition table and principal
    /// variation search.
    fn alpha_beta(&mut self, depth: u32, ply: usize, alpha: Score, beta: Score) -> NodeResult {
        if depth == 0 {
            return self.horizon::<true>(ply, alpha, beta);
        }
        self.enter(ply, false)?;
        if self.position.has_dead_material() {
            return Ok(Score::DRAW);
        }

        let mut hints = Hints {
            pv_move: self.pv_move(ply),
            table_move: None,
        };
        if let Some(table) = &mut self.table {
            let history = &self.history;
            // The root always needs a move and a line, not just a score.
            let reuse = if ply == 0 {
                ScoreReuse::Never
            } else {
                self.config.tt_score_reuse
            };
            let hit = table.probe(self.position.zobrist_hash(), depth, ply, reuse, |reach| {
                history.context(reach)
            });
            if let Some(hit) = hit {
                if let Some((score, bound)) = hit.score {
                    // A score inside the window is not used, although an exact
                    // one could be: searching on completes the principal
                    // variation at little cost.
                    let decides = match bound {
                        Bound::Exact => score <= alpha || score >= beta,
                        Bound::Lower => score >= beta,
                        Bound::Upper => score <= alpha,
                    };
                    if decides {
                        table.stats.cutoffs += 1;
                        self.reach = self.reach.max(ply + hit.reach as usize);
                        return Ok(score);
                    }
                }
                if self.config.order_tt {
                    hints.table_move = hit.best_move;
                }
            }
        }

        let start = self.gather(MoveSet::All, ply, hints);
        if start == self.candidates.len() {
            return Ok(self.score_without_moves(ply));
        }
        let result = self.search_moves(start, depth, ply, alpha, beta);
        self.candidates.truncate(start);
        let (score, best_move) = result?;

        // Reached only if every child was completed, so an interrupted search
        // never stores anything it does not know.
        if let Some(table) = &mut self.table {
            let bound = if score >= beta {
                Bound::Lower
            } else if score > alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            let reach = ((self.reach - ply) as u32).min(MAX_REACH);
            table.store(
                self.position.zobrist_hash(),
                self.history.context(reach),
                ply,
                Record {
                    depth,
                    reach,
                    score,
                    bound,
                    best_move,
                },
            );
        }
        Ok(score)
    }

    /// Searches the candidates from `start` on. Returns the best score and the
    /// move that raised alpha last, if any did.
    fn search_moves(
        &mut self,
        start: usize,
        depth: u32,
        ply: usize,
        mut alpha: Score,
        beta: Score,
    ) -> Result<(Score, Option<Move>), Interrupted> {
        let end = self.candidates.len();
        let mut best = Score::NEG_INFINITY;
        let mut best_move = None;
        for index in start..end {
            let mv = self.select(index, end);
            let score = if self.config.principal_variation_search && index > start {
                // Expect the move to fail low, which a null window proves with
                // the fewest nodes. The bound is only insufficient if the score
                // turns out to be inside the real window.
                let bound = self.descend::<true>(mv, depth, ply, alpha, alpha.successor())?;
                if bound > alpha && bound < beta {
                    self.stats.pvs_researches += 1;
                    self.descend::<true>(mv, depth, ply, alpha, beta)?
                } else {
                    bound
                }
            } else {
                self.descend::<true>(mv, depth, ply, alpha, beta)?
            };

            if score <= best {
                continue;
            }
            best = score;
            if score <= alpha {
                continue;
            }
            alpha = score;
            best_move = Some(mv);
            self.pv.extend(ply, mv);
            if alpha >= beta {
                self.stats.cutoffs += 1;
                self.stats.first_move_cutoffs += u64::from(index == start);
                self.heuristics.record_cutoff(
                    self.position.side_to_move(),
                    mv,
                    &self.candidates[start..index],
                    depth,
                    ply,
                );
                break;
            }
        }
        Ok((best, best_move))
    }

    /// Makes a move, searches the position after it, and takes it back.
    ///
    /// `depth` is that of the current node. The window and the result are from
    /// the point of view of the player making the move.
    #[inline]
    fn descend<const PRUNE: bool>(
        &mut self,
        mv: Move,
        depth: u32,
        ply: usize,
        alpha: Score,
        beta: Score,
    ) -> NodeResult {
        let matched = self.pv_matched;
        if self.pv_move(ply) == Some(mv) {
            self.pv_matched = ply + 1;
        }
        let result = self.play(mv, ply, false, |search| {
            if PRUNE {
                search.alpha_beta(depth - 1, ply + 1, -beta, -alpha)
            } else {
                search.full_width(depth - 1, ply + 1)
            }
        });
        self.pv_matched = matched;
        result
    }

    /// Makes a move, scores the position after it with `search` unless that is
    /// claimable, and takes the move back. The result is from the point of view
    /// of the player making the move.
    #[inline]
    fn play(
        &mut self,
        mv: Move,
        ply: usize,
        quiescence: bool,
        search: impl FnOnce(&mut Self) -> NodeResult,
    ) -> NodeResult {
        let reach = self.reach;
        let undo = self.position.make_legal_move(mv);
        let clock = self.position.halfmove_clock();
        self.history.push(self.position.zobrist_hash(), clock);
        self.reach = ply + 1;

        let result = if let Some(claim) = self.history.claim() {
            self.adjudicate(claim, ply + 1, quiescence)
        } else {
            search(self)
        };

        // After an irreversible move, nothing before it has any influence.
        self.reach = if clock == 0 {
            reach
        } else {
            reach.max(self.reach)
        };
        self.history.pop();
        self.position.unmake_move(mv, undo);
        result.map(|score| -score)
    }

    /// Scores a claimable position for the opponent of the player who could
    /// claim it by moving there. See the module documentation.
    fn adjudicate(&mut self, claim: DrawClaim, ply: usize, quiescence: bool) -> NodeResult {
        self.enter(ply, quiescence)?;
        // Mate takes precedence over the move counter. A repeated position
        // cannot be mate, since the game would have ended the first time.
        if claim == DrawClaim::FiftyMoveRule && !self.position.has_legal_moves() {
            return Ok(self.score_without_moves(ply));
        }
        Ok(Score::DRAW)
    }

    /// Scores a leaf of the main search.
    fn horizon<const PRUNE: bool>(&mut self, ply: usize, alpha: Score, beta: Score) -> NodeResult {
        if self.config.quiescence {
            return self.quiescence::<PRUNE>(0, ply, alpha, beta);
        }
        self.enter(ply, false)?;
        if self.position.has_dead_material() {
            return Ok(Score::DRAW);
        }
        if !self.position.has_legal_moves() {
            return Ok(self.score_without_moves(ply));
        }
        Ok(self.evaluate())
    }

    /// Resolves captures, promotions, and checks before evaluating.
    ///
    /// All draw rules apply as in the main search. `distance` counts plies from
    /// the horizon. Without `PRUNE` the complete tree is visited.
    fn quiescence<const PRUNE: bool>(
        &mut self,
        distance: u32,
        ply: usize,
        mut alpha: Score,
        beta: Score,
    ) -> NodeResult {
        self.enter(ply, true)?;
        if self.position.has_dead_material() {
            return Ok(Score::DRAW);
        }
        let last_ply = ply + 1 >= MAX_PLY;
        let mut best = Score::NEG_INFINITY;
        let moves = if self.position.is_check() {
            // Standing pat would assume that a quiet alternative exists, which
            // a check rules out. All evasions are searched instead, regardless
            // of the distance. Only an unbroken sequence of checks and counter
            // checks could reach the last ply, and it is scored as a draw.
            if last_ply {
                return Ok(Score::DRAW);
            }
            MoveSet::All
        } else {
            if !self.position.has_legal_moves() {
                return Ok(Score::DRAW);
            }
            // The side to move can usually do at least as well as the static
            // evaluation with some quiet move, so it need not capture.
            best = self.evaluate();
            // It can also claim a draw, with moves that are not searched here.
            if best < Score::DRAW && self.can_claim_with_quiet_move(ply) {
                best = Score::DRAW;
            }
            let exhausted = distance >= u32::from(self.config.quiescence_max_ply) || last_ply;
            if exhausted || (PRUNE && best >= beta) {
                return Ok(best);
            }
            alpha = alpha.max(best);
            MoveSet::CapturesAndPromotions
        };

        let start = self.gather(moves, ply, Hints::default());
        let end = self.candidates.len();
        if start == end {
            return Ok(match moves {
                MoveSet::All => Score::mated_in(ply),
                MoveSet::CapturesAndPromotions => best,
            });
        }
        let mut result = Ok(());
        for index in start..end {
            let mv = self.select(index, end);
            let (lower, upper) = if PRUNE {
                (-beta, -alpha)
            } else {
                (Score::NEG_INFINITY, Score::INFINITY)
            };
            let child = self.play(mv, ply, true, |search| {
                search.quiescence::<PRUNE>(distance + 1, ply + 1, lower, upper)
            });
            let score = match child {
                Ok(score) => score,
                Err(interrupted) => {
                    result = Err(interrupted);
                    break;
                }
            };
            best = best.max(score);
            if score > alpha {
                alpha = score;
                self.pv.extend(ply, mv);
                if PRUNE && alpha >= beta {
                    self.stats.quiescence_cutoffs += 1;
                    break;
                }
            }
        }
        self.candidates.truncate(start);
        result.map(|()| best)
    }

    /// Returns whether the side to move can claim a draw by declaring a move
    /// that is neither a capture nor a pawn move. Others never allow a claim.
    #[inline]
    fn can_claim_with_quiet_move(&mut self, ply: usize) -> bool {
        self.reach = self.reach.max(ply + 1);
        self.history.may_claim_with_a_move() && self.find_claiming_move()
    }

    #[cold]
    fn find_claiming_move(&mut self) -> bool {
        self.position.legal_quiets_into(&mut self.generated);
        for &mv in &self.generated {
            let undo = self.position.make_legal_move(mv);
            let (hash, clock) = (self.position.zobrist_hash(), self.position.halfmove_clock());
            self.position.unmake_move(mv, undo);
            if self.history.is_claimable_after(hash, clock) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn evaluate(&self) -> Score {
        let score = self.evaluator.evaluate(&self.position);
        debug_assert!(!score.is_mate(), "evaluators must not report mates");
        score
    }

    /// Scores a position in which the side to move has no legal move.
    #[inline]
    fn score_without_moves(&self, ply: usize) -> Score {
        if self.position.is_check() {
            Score::mated_in(ply)
        } else {
            Score::DRAW
        }
    }

    /// Returns the next move of the previous principal variation if the path to
    /// this node has followed it so far.
    #[inline]
    fn pv_move(&self, ply: usize) -> Option<Move> {
        if self.config.order_pv && self.pv_matched == ply {
            self.previous_pv.get(ply).copied()
        } else {
            None
        }
    }

    /// Appends the moves of the current node to `candidates` and returns the
    /// index of the first.
    #[inline]
    fn gather(&mut self, set: MoveSet, ply: usize, hints: Hints) -> usize {
        let start = self.candidates.len();
        match set {
            MoveSet::All => {
                self.position.legal_moves_into(&mut self.generated);
                self.append(start, ply, hints, |_| true);
            }
            MoveSet::CapturesAndPromotions => {
                self.position.legal_captures_into(&mut self.generated);
                self.append(start, ply, hints, |_| true);
                // The core counts promotions without capture as quiet moves.
                // Generating those is only worthwhile if one can exist.
                if self.has_pawn_about_to_promote() {
                    self.position.legal_quiets_into(&mut self.generated);
                    self.append(start, ply, hints, |mv| mv.promotion().is_some());
                }
            }
        }
        start
    }

    #[inline]
    fn append(&mut self, start: usize, ply: usize, hints: Hints, wanted: impl Fn(Move) -> bool) {
        let ordered = self.config.orders_moves();
        for &mv in &self.generated {
            if wanted(mv) {
                let priority = if ordered {
                    self.heuristics.priority(&self.position, mv, ply, hints)
                } else {
                    0
                };
                let index = self.candidates.len() - start;
                self.candidates.push(Candidate::new(mv, priority, index));
            }
        }
    }

    #[inline]
    fn has_pawn_about_to_promote(&self) -> bool {
        let us = self.position.side_to_move();
        let rank = match us {
            Color::White => Rank::Seventh,
            Color::Black => Rank::Second,
        };
        !(self.position.pieces(us, PieceType::Pawn) & Bitboard::rank(rank)).is_empty()
    }

    /// Moves the best candidate in `index..end` to `index` and returns it.
    #[inline]
    fn select(&mut self, index: usize, end: usize) -> Move {
        if self.config.orders_moves() {
            select_first(&mut self.candidates[index..end])
        } else {
            self.candidates[index].mv
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SearchControl;

    /// White is always slightly ahead, so every score of zero is a draw claim.
    struct WhiteIsBetter;

    impl Evaluator for WhiteIsBetter {
        fn evaluate(&self, position: &Position) -> Score {
            Score::centipawns(match position.side_to_move() {
                Color::White => 100,
                Color::Black => -100,
            })
        }
    }

    /// Searches the current position of a game as an interior node, which may
    /// use scores from the table.
    fn search(
        game: &Game,
        table: &mut TranspositionTable,
        depth: u32,
        alpha: Score,
        beta: Score,
    ) -> Score {
        let config: SearchConfig = "full quiescence=false".parse().unwrap();
        let control = SearchControl::new();
        let budget = Budget::new(None, None, &control);
        let mut searcher = Searcher::new(game, &WhiteIsBetter, &config, Some(table), budget);
        searcher.alpha_beta(depth, 1, alpha, beta).unwrap()
    }

    /// With `at-least-depth`, a node can use the score of a deeper search and
    /// be stored with its own smaller depth. What influenced the deeper search
    /// must still be respected when that node is reused.
    #[test]
    fn deeper_scores_do_not_carry_history_along() {
        // White can only move the king between g1 and h1.
        let board = "k7/1p6/1P6/8/8/4p1p1/4P1P1/5BK1 w - - 0 1";
        let mut parent = Game::from_position(Position::from_fen(board).unwrap());
        for mv in ["g1h1", "a8b8", "h1g1", "b8c8", "g1h1"] {
            parent.play_uci(mv).unwrap();
        }
        // Black can return to an earlier position with this move, and repeat it
        // a third time within seven more plies.
        let mut child = parent.clone();
        child.play_uci("c8b8").unwrap();
        // The same position as `parent`, where nothing has occurred before.
        let fresh = Game::from_position(parent.position().clone());

        let mut table = TranspositionTable::new(1).unwrap();
        let deep = search(&child, &mut table, 7, Score::NEG_INFINITY, Score::INFINITY);
        assert_eq!(deep, Score::DRAW);

        let (alpha, beta) = (Score::centipawns(-51), Score::centipawns(-50));
        let shallow = search(&parent, &mut table, 2, alpha, beta);
        assert_eq!(shallow, Score::DRAW, "the deeper score is used");
        let score = search(&fresh, &mut table, 2, alpha, beta);
        assert_eq!(score, Score::centipawns(-100));
    }

    /// Black is in check, and blocking it with `c1g5` uncovers a mate. The other
    /// evasions leave Black behind, so if the mate on the hundredth ply
    /// counted as a draw, the value would be 0.
    #[test]
    fn an_evasion_that_mates_precedes_a_claim_in_quiescence() {
        let config: SearchConfig = "alpha-beta quiescence=true".parse().unwrap();
        let control = SearchControl::new();
        for clock in [0, 98, 99] {
            let fen = format!("8/8/8/k6R/8/8/6PP/1rb4K b - - {clock} 120");
            let game = Game::from_position(Position::from_fen(&fen).unwrap());
            let budget = Budget::new(None, None, &control);
            let mut searcher = Searcher::new(&game, &WhiteIsBetter, &config, None, budget);
            let (alpha, beta) = (Score::NEG_INFINITY, Score::INFINITY);
            let pruned = searcher.quiescence::<true>(0, 1, alpha, beta);
            assert_eq!(pruned, Ok(Score::mate_in(2)), "{clock}");
            let complete = searcher.quiescence::<false>(0, 1, alpha, beta);
            assert_eq!(complete, Ok(Score::mate_in(2)), "{clock}");
        }
    }
}
