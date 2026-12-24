//! The public search interface: iterations, windows, and results.

use crate::limits::Budget;
use crate::search::{Interrupted, Searcher};
use crate::table::{AllocationError, TableStats, TranspositionTable};
use crate::{
    ConfigError, Evaluator, MAX_DEPTH, PrincipalVariation, Score, ScoreValue, SearchConfig,
    SearchControl, SearchLimits, SearchTermination,
};
use rinchess_core::{DrawClaim, Game, Move, Termination};
use std::fmt;
use std::time::{Duration, Instant};

/// What the side to move should do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Decision {
    /// Play a move.
    Play(Move),
    /// Claim a draw in the current position, as with [`Game::claim_draw`].
    ClaimDraw(DrawClaim),
    /// Claim a draw by declaring a move, as with [`Game::claim_draw_with`].
    ClaimDrawWith(DrawClaim, Move),
}

/// Counters describing the work done by a search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Positions visited by the main search, root included. The same position
    /// counts each time it is visited.
    pub nodes: u64,
    /// Positions visited by quiescence search. A leaf of the main search counts
    /// here if quiescence search is enabled, and in `nodes` otherwise, but
    /// never in both.
    pub quiescence_nodes: u64,
    /// The greatest distance from the root reached, in plies.
    pub selective_depth: u32,
    /// Main search nodes that ended early because a move reached beta.
    pub cutoffs: u64,
    /// Those `cutoffs` that were caused by the first move tried. The ratio
    /// measures the quality of move ordering.
    pub first_move_cutoffs: u64,
    /// Quiescence nodes that ended early because a move reached beta.
    pub quiescence_cutoffs: u64,
    /// Null-window searches that had to be repeated with a wider window.
    pub pvs_researches: u64,
    /// Iterations that had to be repeated with a wider aspiration window.
    pub aspiration_researches: u64,
    /// The use of the transposition table.
    pub table: TableStats,
}

impl SearchStats {
    /// Returns the number of positions visited in total. Node limits refer to
    /// this number.
    #[inline]
    pub const fn total_nodes(&self) -> u64 {
        self.nodes + self.quiescence_nodes
    }
}

/// The result of one completed iteration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Iteration {
    /// The depth searched.
    pub depth: u32,
    /// The value for the side to move.
    pub score: Score,
    /// The expected line of play.
    pub principal_variation: PrincipalVariation,
    /// Counters since the start of the search.
    pub stats: SearchStats,
    /// Time since the start of the search.
    pub elapsed: Duration,
    /// Occupied transposition table entries in permille.
    pub hash_permille: u32,
}

/// The result of a search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchResult {
    /// What to do, or `None` if the game is over.
    pub decision: Option<Decision>,
    /// The best move for a player who does not claim a draw, or `None` if the
    /// game is over.
    pub best_move: Option<Move>,
    /// The value for the side to move. If no iteration was completed, this is
    /// only the static evaluation.
    pub score: Score,
    /// The depth of the last completed iteration, or zero if there was none.
    /// Then `best_move` is legal but arbitrary.
    pub completed_depth: u32,
    /// The line found by the last completed iteration.
    pub principal_variation: PrincipalVariation,
    /// Counters over the whole search, including an interrupted iteration.
    pub stats: SearchStats,
    /// The duration of the search.
    pub elapsed: Duration,
    /// Occupied transposition table entries in permille.
    pub hash_permille: u32,
    /// Why the search ended.
    pub termination: SearchTermination,
}

/// Returns a rate per second, or zero if no time was measured.
pub(crate) fn per_second(count: u64, elapsed: Duration) -> u64 {
    match elapsed.as_nanos() {
        0 => 0,
        nanos => (u128::from(count) * 1_000_000_000 / nanos) as u64,
    }
}

impl SearchResult {
    /// Returns the number of nodes visited per second.
    pub fn nodes_per_second(&self) -> u64 {
        per_second(self.stats.total_nodes(), self.elapsed)
    }
}

impl Iteration {
    /// Returns the number of nodes visited per second.
    pub fn nodes_per_second(&self) -> u64 {
        per_second(self.stats.total_nodes(), self.elapsed)
    }
}

/// Why a search engine could not be set up or could not search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchError {
    /// The configuration is contradictory.
    Config(ConfigError),
    /// The transposition table does not fit into memory.
    Allocation(AllocationError),
    /// Without iterative deepening, a search needs a depth limit, because it
    /// has no result until it is finished.
    DepthRequired,
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => error.fmt(f),
            Self::Allocation(error) => error.fmt(f),
            Self::DepthRequired => {
                f.write_str("a depth limit is required without iterative deepening")
            }
        }
    }
}

impl std::error::Error for SearchError {}

impl From<ConfigError> for SearchError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<AllocationError> for SearchError {
    fn from(error: AllocationError) -> Self {
        Self::Allocation(error)
    }
}

/// A single-threaded search engine.
///
/// # State between searches
///
/// Only the transposition table survives a search. Killer moves, history
/// scores, and the principal variation start empty every time. A search after
/// [`clear`](Self::clear) is therefore *cold* and equal to the first search of a
/// new engine, while any other search is *warm*.
///
/// A cold search with a depth or node limit is completely reproducible: the
/// same input gives the same result and the same counters on every machine.
#[derive(Debug)]
pub struct SearchEngine<E> {
    evaluator: E,
    config: SearchConfig,
    table: Option<TranspositionTable>,
}

impl<E: Evaluator> SearchEngine<E> {
    /// Creates an engine, allocating its transposition table.
    ///
    /// # Errors
    ///
    /// Fails if the configuration is invalid or memory is insufficient.
    pub fn new(evaluator: E, config: SearchConfig) -> Result<Self, SearchError> {
        let table = Self::allocate(&config)?;
        Ok(Self {
            evaluator,
            config,
            table,
        })
    }

    fn allocate(config: &SearchConfig) -> Result<Option<TranspositionTable>, SearchError> {
        config.validate()?;
        Ok(if config.transposition_table {
            Some(TranspositionTable::new(config.hash_mib)?)
        } else {
            None
        })
    }

    /// Returns the configuration.
    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    /// Returns the evaluator.
    pub fn evaluator(&self) -> &E {
        &self.evaluator
    }

    /// Replaces the configuration and forgets all earlier searches, whose
    /// results may not be valid under the new one.
    ///
    /// # Errors
    ///
    /// Fails if the configuration is invalid or memory is insufficient. The
    /// engine then keeps its old configuration.
    pub fn set_config(&mut self, config: SearchConfig) -> Result<(), SearchError> {
        self.table = Self::allocate(&config)?;
        self.config = config;
        Ok(())
    }

    /// Replaces the evaluator and forgets all earlier searches.
    pub fn set_evaluator(&mut self, evaluator: E) {
        self.evaluator = evaluator;
        self.clear();
    }

    /// Forgets all earlier searches, so that the next one is cold.
    pub fn clear(&mut self) {
        if let Some(table) = &mut self.table {
            table.clear();
        }
    }

    /// Searches for the best decision in the current position of a game.
    ///
    /// See [`search_with`](Self::search_with).
    ///
    /// # Errors
    ///
    /// Fails if the configuration lacks iterative deepening and the limits
    /// contain no depth.
    pub fn search(
        &mut self,
        game: &Game,
        limits: SearchLimits,
    ) -> Result<SearchResult, SearchError> {
        self.search_with(game, limits, &SearchControl::new(), |_| {})
    }

    /// Searches with a handle for stopping and a callback for progress.
    ///
    /// `on_iteration` is called after every completed iteration. The game is
    /// not modified; its earlier positions count for repetitions.
    ///
    /// If the search is interrupted, the result is that of the last completed
    /// iteration. If there is none, it contains the first legal move and a
    /// completed depth of zero.
    ///
    /// # Errors
    ///
    /// Fails if the configuration lacks iterative deepening and the limits
    /// contain no depth.
    pub fn search_with(
        &mut self,
        game: &Game,
        limits: SearchLimits,
        control: &SearchControl,
        mut on_iteration: impl FnMut(&Iteration),
    ) -> Result<SearchResult, SearchError> {
        let start = Instant::now();
        if !self.config.iterative_deepening && limits.depth.is_none() {
            return Err(SearchError::DepthRequired);
        }
        if let Some(table) = &mut self.table {
            table.begin_search();
        }
        let hash_permille = self
            .table
            .as_ref()
            .map_or(0, TranspositionTable::occupancy_permille);
        if let Some(reason) = game.termination() {
            return Ok(SearchResult {
                decision: None,
                best_move: None,
                score: match reason {
                    Termination::Checkmate { .. } => Score::mated_in(0),
                    _ => Score::DRAW,
                },
                completed_depth: 0,
                principal_variation: PrincipalVariation::default(),
                stats: SearchStats::default(),
                elapsed: start.elapsed(),
                hash_permille,
                termination: SearchTermination::GameOver,
            });
        }

        let time = limits.time_budget();
        let budget = Budget::new(
            limits.nodes,
            time.and_then(|time| start.checked_add(time.maximum)),
            control,
        );
        let mut searcher = Searcher::new(
            game,
            &self.evaluator,
            &self.config,
            self.table.as_mut(),
            budget,
        );

        let max_depth = limits.depth.unwrap_or(MAX_DEPTH).clamp(1, MAX_DEPTH);
        let first_depth = if self.config.iterative_deepening {
            1
        } else {
            max_depth
        };
        let mut completed: Option<Iteration> = None;
        let mut termination = SearchTermination::Depth;
        for depth in first_depth..=max_depth {
            if let Some(last) = &completed {
                if limits.clock.is_some() && is_optimal_mate(last) {
                    termination = SearchTermination::MateFound;
                    break;
                }
                if time.is_some_and(|time| start.elapsed() >= time.target / 2)
                    && limits.clock.is_some()
                {
                    termination = SearchTermination::Time;
                    break;
                }
                if let Some(reason) = searcher.budget().interrupted() {
                    termination = reason;
                    break;
                }
            }
            let estimate = completed.as_ref().map(|last| last.score);
            match search_iteration(&mut searcher, &self.config, depth, estimate) {
                Ok(score) => {
                    let line = searcher.root_line().to_vec();
                    searcher.follow(&line);
                    let iteration = Iteration {
                        depth,
                        score: with_claim(game, score),
                        principal_variation: PrincipalVariation::new(&line),
                        stats: searcher.stats(),
                        elapsed: start.elapsed(),
                        hash_permille: searcher.table_occupancy(),
                    };
                    on_iteration(&iteration);
                    completed = Some(iteration);
                }
                Err(Interrupted(reason)) => {
                    termination = reason;
                    break;
                }
            }
        }

        let stats = searcher.stats();
        let hash_permille = searcher.table_occupancy();
        let (score, completed_depth, principal_variation) = match completed {
            Some(last) => (last.score, last.depth, last.principal_variation),
            None => {
                let score = self.evaluator.evaluate(game.position());
                (score, 0, PrincipalVariation::default())
            }
        };
        let best_move = principal_variation
            .first()
            .or(game.position().legal_moves().first())
            .copied();
        Ok(SearchResult {
            decision: best_move.map(|mv| decide(game, mv, score, completed_depth)),
            best_move,
            score,
            completed_depth,
            principal_variation,
            stats,
            elapsed: start.elapsed(),
            hash_permille,
            termination,
        })
    }
}

/// Runs one iteration, with aspiration windows if they are enabled and the
/// previous iteration provides an `estimate`.
///
/// The window starts at `estimate ± margin`. Each failure moves the violated
/// bound beyond the returned score by twice the previous distance; the other
/// bound stays valid. After a few failures, or for mate scores, which jump, the
/// full window is used. It cannot fail, so the loop terminates.
fn search_iteration<E: Evaluator>(
    searcher: &mut Searcher<'_, E>,
    config: &SearchConfig,
    depth: u32,
    estimate: Option<Score>,
) -> Result<Score, Interrupted> {
    const MAX_FAILURES: u32 = 4;

    let mut alpha = Score::NEG_INFINITY;
    let mut beta = Score::INFINITY;
    let mut margin = i32::from(config.aspiration_margin);
    if config.aspiration_windows
        && let Some(estimate) = estimate
        && !estimate.is_mate()
    {
        alpha = estimate.offset(-margin);
        beta = estimate.offset(margin);
    }
    let mut failures = 0;
    loop {
        let score = searcher.search_root(depth, alpha, beta)?;
        if score > alpha && score < beta {
            return Ok(score);
        }
        searcher.stats.aspiration_researches += 1;
        failures += 1;
        margin *= 2;
        if failures >= MAX_FAILURES || score.is_mate() {
            alpha = Score::NEG_INFINITY;
            beta = Score::INFINITY;
        } else if score <= alpha {
            alpha = score.offset(-margin);
        } else {
            beta = score.offset(margin);
        }
    }
}

/// Returns whether deeper iterations cannot change a mate score: a mate within
/// the full-width depth was found against every defense, and no faster one
/// exists.
fn is_optimal_mate(iteration: &Iteration) -> bool {
    match iteration.score.value() {
        ScoreValue::MateIn(plies) | ScoreValue::MatedIn(plies) => plies <= iteration.depth,
        ScoreValue::Centipawns(_) => false,
    }
}

const CLAIMS: [DrawClaim; 2] = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule];

/// Adds the option of claiming a draw right now to the value of moving.
fn with_claim(game: &Game, score: Score) -> Score {
    if CLAIMS.iter().any(|&claim| game.can_claim_draw(claim)) {
        score.max(Score::DRAW)
    } else {
        score
    }
}

/// Chooses between playing the best move and claiming a draw.
///
/// If the best value is exactly a draw, a certain draw by claim is preferred to
/// one that depends on the opponent's play. The same holds if nothing was
/// searched and the static evaluation is not favorable.
fn decide(game: &Game, mv: Move, score: Score, completed_depth: u32) -> Decision {
    if score > Score::DRAW {
        return Decision::Play(mv);
    }
    if let Some(claim) = CLAIMS.into_iter().find(|&c| game.can_claim_draw(c)) {
        return Decision::ClaimDraw(claim);
    }
    if (score == Score::DRAW || completed_depth == 0)
        && let Some(claim) = CLAIMS
            .into_iter()
            .find(|&c| game.can_claim_draw_with(c, mv))
    {
        return Decision::ClaimDrawWith(claim, mv);
    }
    Decision::Play(mv)
}
