//! Limits, interruption, and reproducibility under them.
//!
//! The search asserts by itself, also in release builds, that every iteration
//! restores the position, its hash, and the history. These tests make sure that
//! it is interrupted everywhere.

mod common;

use common::*;
use rinchess_core::Game;
use rinchess_search::{
    ClassicalEvaluator, Clock, Iteration, SearchControl, SearchEngine, SearchError, SearchLimits,
    SearchTermination,
};
use std::time::{Duration, Instant};

const FULL: &str = "full tt_score_reuse=exact-depth hash_mib=1";

fn engine(text: &str) -> SearchEngine<ClassicalEvaluator> {
    SearchEngine::new(ClassicalEvaluator::default(), config(text)).unwrap()
}

fn iterations(game: &Game, text: &str, depth: u32) -> Vec<Iteration> {
    let mut iterations = Vec::new();
    engine(text)
        .search_with(
            game,
            SearchLimits::depth(depth),
            &SearchControl::new(),
            |iteration| iterations.push(iteration.clone()),
        )
        .unwrap();
    iterations
}

/// Interrupts a search after every possible number of nodes.
fn interrupt_everywhere(game: &Game, text: &str, depth: u32) {
    let before = (game.position().clone(), game.position().zobrist_hash());
    let expected = iterations(game, text, depth);
    let total = expected.last().unwrap().stats.total_nodes();
    // Every node at first, then larger strides that hit all phases.
    let mut limit = 0;
    while limit < total {
        let mut engine = engine(text);
        let result = engine.search(game, SearchLimits::nodes(limit)).unwrap();
        assert_eq!(result.termination, SearchTermination::Nodes, "{limit}");
        assert_eq!(result.stats.total_nodes(), limit, "the limit is exact");
        assert!(game.position().is_legal(result.best_move.unwrap()));

        // Exactly the iterations that fit into the limit are reported.
        let last = expected
            .iter()
            .rfind(|iteration| iteration.stats.total_nodes() <= limit);
        match last {
            Some(last) => {
                assert_eq!(result.completed_depth, last.depth, "{limit}");
                assert_eq!(result.score, last.score, "{limit}");
                assert_eq!(result.principal_variation, last.principal_variation);
            }
            None => {
                assert_eq!(result.completed_depth, 0);
                assert!(result.principal_variation.is_empty());
            }
        }

        // What the interrupted search stored must be true.
        let next = engine.search(game, SearchLimits::depth(depth)).unwrap();
        assert_eq!(next.score, expected.last().unwrap().score, "{limit}");
        limit += 1 + limit / 60;
    }
    assert_eq!(
        (game.position(), game.position().zobrist_hash()),
        (&before.0, before.1)
    );
}

#[test]
fn interruption_in_the_main_search() {
    interrupt_everywhere(&game(ENDGAMES[0]), &format!("{FULL} quiescence=false"), 4);
}

#[test]
fn interruption_in_quiescence() {
    interrupt_everywhere(&game(KIWIPETE), FULL, 2);
}

/// Quiescence search moves back and forth here, with claims in reach through
/// repetition or the move counter.
#[test]
fn interruption_in_quiescence_with_history() {
    let board = "8/8/8/8/8/8/7R/2rkN2K w - -";
    let cycle = "e1g2 d1c2 g2e1 c2d1";
    for (clock, moves) in [
        (0, format!("{cycle} e1g2")),
        (0, format!("{cycle} e1g2 d1c2")),
        (94, String::new()),
        (90, cycle.to_owned()),
    ] {
        let game = game_with(&format!("{board} {clock} 120"), &moves);
        let occurrences = game.repetition_count();
        interrupt_everywhere(&game, FULL, 3);
        assert_eq!(game.repetition_count(), occurrences);
    }
}

#[test]
fn interruption_in_aspiration_researches() {
    let text = format!("{FULL} aspiration_windows=true aspiration_margin=1");
    let researches = iterations(&game(MIDDLEGAMES[4]), &text, 3)
        .last()
        .unwrap()
        .stats
        .aspiration_researches;
    assert!(researches > 0);
    interrupt_everywhere(&game(MIDDLEGAMES[4]), &text, 3);
}

#[test]
fn an_interrupted_fixed_depth_search_reports_nothing_as_completed() {
    let game = game(KIWIPETE);
    let mut limits = SearchLimits::depth(4);
    limits.nodes = Some(500);
    let result = engine("alpha-beta").search(&game, limits).unwrap();
    assert_eq!(result.termination, SearchTermination::Nodes);
    assert_eq!(result.completed_depth, 0);
    assert!(game.position().is_legal(result.best_move.unwrap()));
}

#[test]
fn a_depth_is_required_without_iterative_deepening() {
    let result = engine("alpha-beta").search(&Game::new(), SearchLimits::nodes(100));
    assert_eq!(result, Err(SearchError::DepthRequired));
}

#[test]
fn a_stop_request_ends_the_search_after_the_iteration() {
    let control = SearchControl::new();
    let result = engine("full")
        .search_with(&Game::new(), SearchLimits::infinite(), &control, |it| {
            if it.depth == 3 {
                control.stop();
            }
        })
        .unwrap();
    assert_eq!(result.termination, SearchTermination::Stopped);
    assert_eq!(result.completed_depth, 3);
}

#[test]
fn a_stop_request_from_another_thread_is_prompt() {
    let control = SearchControl::new();
    let remote = control.clone();
    let stopper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        remote.stop();
        Instant::now()
    });
    let result = engine("full")
        .search_with(&Game::new(), SearchLimits::infinite(), &control, |_| {})
        .unwrap();
    let finished = Instant::now();
    assert_eq!(result.termination, SearchTermination::Stopped);
    // Generous, for loaded machines.
    assert!(finished - stopper.join().unwrap() < Duration::from_millis(500));
}

#[test]
fn an_early_stop_still_gives_a_legal_move() {
    let control = SearchControl::new();
    control.stop();
    let game = Game::new();
    let result = engine("full")
        .search_with(&game, SearchLimits::infinite(), &control, |_| {})
        .unwrap();
    assert_eq!(result.completed_depth, 0);
    assert!(game.position().is_legal(result.best_move.unwrap()));
}

#[test]
fn time_limits_are_respected() {
    let clock = |remaining, moves_to_go| {
        SearchLimits::clock(Clock {
            remaining: Duration::from_millis(remaining),
            increment: Duration::ZERO,
            moves_to_go,
        })
    };
    for (limits, most) in [
        (SearchLimits::move_time(Duration::from_millis(50)), 50),
        (SearchLimits::move_time(Duration::ZERO), 1),
        (clock(1_000, None), 100),
        (clock(100, Some(1)), 75),
        (clock(0, None), 1),
    ] {
        let game = Game::new();
        let result = engine("full").search(&game, limits).unwrap();
        assert_eq!(result.termination, SearchTermination::Time, "{limits:?}");
        assert!(game.position().is_legal(result.best_move.unwrap()));
        // Generous, for loaded machines.
        let most = Duration::from_millis(most + 250);
        assert!(result.elapsed < most, "{limits:?} {:?}", result.elapsed);
    }
}

#[test]
fn a_clear_mate_does_not_use_up_the_clock() {
    let limits = SearchLimits::clock(Clock {
        remaining: Duration::from_secs(600),
        ..Clock::default()
    });
    let game = game("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    let result = engine("full").search(&game, limits).unwrap();
    assert_eq!(result.termination, SearchTermination::MateFound);
    assert_eq!(result.completed_depth, 1);
}

#[test]
fn depth_limits_are_clamped() {
    let result = engine("full").search(&Game::new(), SearchLimits::depth(0));
    assert_eq!(result.unwrap().completed_depth, 1);
}

/// Without iterative deepening, a search first descends to the full depth. The
/// recursion has to fit into the 2 MiB stack of a test thread.
#[test]
fn the_deepest_recursion_is_safe() {
    let mut deepest = 0;
    for fen in MIDDLEGAMES {
        for text in [
            "plain-negamax quiescence=true",
            "alpha-beta quiescence=true",
        ] {
            let mut limits = SearchLimits::depth(u32::MAX);
            limits.nodes = Some(50_000);
            let result = engine(text).search(&game(fen), limits).unwrap();
            assert_eq!(result.termination, SearchTermination::Nodes);
            deepest = deepest.max(result.stats.selective_depth);
        }
    }
    assert!(deepest > 128, "only reached ply {deepest}");
}
