//! Every result-preserving technique against the reference search.

mod common;

use common::*;
use rinchess_core::Game;
use rinchess_core::perft::perft;
use rinchess_search::{
    ClassicalEvaluator, Decision, Evaluator, MaterialEvaluator, SearchConfig, SearchEngine,
    SearchLimits, reference,
};

const ORDERED: &str = "alpha-beta-ordering";
const TABLE: &str = "alpha-beta-ordering-tt hash_mib=1";

/// Configurations that must all agree with the reference search.
fn preserving_configs() -> Vec<SearchConfig> {
    let iterative = format!("{TABLE} iterative_deepening=true order_pv=true");
    [
        "plain-negamax".to_owned(),
        "plain-negamax iterative_deepening=true".to_owned(),
        "alpha-beta".to_owned(),
        "alpha-beta principal_variation_search=true".to_owned(),
        "alpha-beta iterative_deepening=true aspiration_windows=true aspiration_margin=1"
            .to_owned(),
        "alpha-beta order_captures=true".to_owned(),
        "alpha-beta order_promotions=true".to_owned(),
        "alpha-beta killer_moves=true".to_owned(),
        "alpha-beta history_heuristic=true".to_owned(),
        ORDERED.to_owned(),
        format!("{ORDERED} principal_variation_search=true"),
        "alpha-beta transposition_table=true tt_score_reuse=exact-depth hash_mib=1".to_owned(),
        format!("{TABLE} tt_score_reuse=never"),
        TABLE.to_owned(),
        format!("{TABLE} principal_variation_search=true"),
        iterative.clone(),
        format!("{iterative} principal_variation_search=true"),
        format!("{iterative} aspiration_windows=true aspiration_margin=1"),
        format!("{iterative} principal_variation_search=true aspiration_windows=true"),
    ]
    .iter()
    .map(|text| config(text))
    .collect()
}

/// Returns the greatest depth at which the full move tree has at most `nodes`
/// leaves. Counting ignores draws, which the reference search partly does too.
fn affordable_depth(game: &Game, nodes: u64) -> u32 {
    let mut position = game.position().clone();
    let fits = |&depth: &u32| perft(&mut position, depth) <= nodes;
    (1..=12).take_while(fits).last().unwrap_or(1)
}

fn assert_equivalent<E: Evaluator + Clone>(
    game: &Game,
    evaluator: &E,
    depth: u32,
    quiescence: Option<u8>,
    configs: &[SearchConfig],
) {
    let expected = reference::search(game, evaluator, depth, quiescence);
    for config in configs {
        let mut config = config.clone();
        if let Some(limit) = quiescence {
            config.quiescence = true;
            config.quiescence_max_ply = limit;
        }
        let mut engine = SearchEngine::new(evaluator.clone(), config).unwrap();
        // The second search finds a table filled by the first.
        for run in ["cold", "warm"] {
            let result = engine.search(game, SearchLimits::depth(depth)).unwrap();
            let context = || format!("{} depth {depth} {run} {}", describe(game), engine.config());
            assert_eq!(result.score, expected.score, "{}", context());
            assert_eq!(result.completed_depth, depth, "{}", context());
            if let Some(Decision::Play(mv) | Decision::ClaimDrawWith(_, mv)) = result.decision {
                assert!(expected.best_moves.contains(&mv), "{}: {mv}", context());
            }
            check_result(game, &result, &engine);
        }
    }
}

/// Checks `games` random games from every start.
fn check_random_games(starts: &[&str], games: usize, plies: usize, nodes: u64, seed: u64) {
    let configs = preserving_configs();
    let mut rng = Rng(seed);
    for index in 0..games * starts.len() {
        let plies = rng.below(plies + 1);
        let game = random_game(starts[index % starts.len()], plies, &mut rng);
        if game.termination().is_some() {
            continue;
        }
        let depth = affordable_depth(&game, nodes);
        if index % 2 == 0 {
            assert_equivalent(&game, &ClassicalEvaluator::default(), depth, None, &configs);
        } else {
            // Material alone produces many equal scores.
            assert_equivalent(&game, &MaterialEvaluator::default(), depth, None, &configs);
        }
    }
}

#[test]
fn middlegames_match_the_reference() {
    check_random_games(MIDDLEGAMES, 5, 40, 10_000, 2);
}

#[test]
fn endgames_match_the_reference() {
    check_random_games(ENDGAMES, 10, 40, 10_000, 3);
}

/// Extended tests, split so that they run in parallel.
macro_rules! extended {
    ($($name:ident: $starts:expr, $games:expr, $nodes:expr, $seed:expr;)*) => {
        $(
            #[test]
            #[ignore = "extended"]
            fn $name() {
                check_random_games($starts, $games, 60, $nodes, $seed);
            }
        )*
    };
}

macro_rules! extended_quiescence {
    ($($name:ident: $clocks:expr, $seed:expr;)*) => {
        $(
            #[test]
            #[ignore = "extended"]
            fn $name() {
                check_quiescence_history(&$clocks, 12, 6_000, $seed);
            }
        )*
    };
}

extended! {
    extended_middlegames_1: MIDDLEGAMES, 40, 50_000, 11;
    extended_middlegames_2: MIDDLEGAMES, 40, 50_000, 12;
    extended_endgames_1: ENDGAMES, 60, 40_000, 13;
    extended_endgames_2: ENDGAMES, 60, 40_000, 14;
    extended_endgames_3: ENDGAMES, 60, 40_000, 15;
    extended_endgames_4: ENDGAMES, 60, 40_000, 16;
}

/// Positions a few moves before the fifty-move and seventy-five-move limits.
fn check_clocks(depth: u32, clocks: &[u32]) {
    let configs = preserving_configs();
    for board in [
        "8/8/8/8/8/2k5/1p6/1K5R w - -",
        "7k/5K2/8/6R1/8/8/8/8 w - -",
        "8/8/8/3k4/8/3K4/3P4/8 b - -",
        "6k1/8/6K1/8/8/8/8/R7 w - -",
        "k7/8/1K6/8/8/8/8/7R b - -",
    ] {
        for clock in clocks {
            let game = game(&format!("{board} {clock} 120"));
            if game.termination().is_none() {
                assert_equivalent(&game, &ClassicalEvaluator::default(), depth, None, &configs);
            }
        }
    }
}

#[test]
fn move_counter_limits_match_the_reference() {
    check_clocks(3, &[94, 96, 97, 98, 99, 100, 101, 146, 148, 149]);
}

#[test]
#[ignore = "extended"]
fn deep_move_counter_limits_match_the_reference() {
    check_clocks(4, &(90..150).collect::<Vec<_>>());
}

/// A search continuing a game with a table filled on earlier moves meets the
/// same positions with different histories.
#[test]
fn persistent_tables_match_the_reference_during_games() {
    let evaluator = ClassicalEvaluator::default();
    let configs = [
        TABLE.to_owned(),
        format!(
            "{TABLE} iterative_deepening=true order_pv=true principal_variation_search=true \
             aspiration_windows=true"
        ),
    ];
    let mut engines: Vec<_> = configs
        .iter()
        .map(|text| SearchEngine::new(evaluator.clone(), config(text)).unwrap())
        .collect();
    let mut rng = Rng(3);
    for fen in ENDGAMES {
        // Every prefix of a game full of repetitions.
        let full = random_game(fen, 24, &mut rng);
        let mut game = game(fen);
        for mv in full.moves() {
            let depth = affordable_depth(&game, 5_000);
            let expected = reference::search(&game, &evaluator, depth, None).score;
            for engine in &mut engines {
                let result = engine.search(&game, SearchLimits::depth(depth)).unwrap();
                assert_eq!(result.score, expected, "{} {depth}", describe(&game));
                check_result(&game, &result, engine);
            }
            game.play(mv).unwrap();
        }
    }
}

#[test]
fn quiescence_matches_the_reference() {
    let evaluator = ClassicalEvaluator::default();
    let configs = preserving_configs();
    // Unpruned quiescence is only affordable with few captures.
    let mut rng = Rng(4);
    for index in 0..60 {
        let plies = rng.below(12);
        let game = random_game(ENDGAMES[index % ENDGAMES.len()], plies, &mut rng);
        if game.termination().is_some() {
            continue;
        }
        let depth = affordable_depth(&game, 500);
        assert_equivalent(&game, &evaluator, depth, Some(32), &configs);
    }
    for fen in [
        START,
        KIWIPETE,
        MIDDLEGAMES[3],
        MIDDLEGAMES[4],
        MIDDLEGAMES[5],
    ] {
        for limit in [1, 2] {
            assert_equivalent(&game(fen), &evaluator, 1, Some(limit), &configs);
        }
    }
}

/// Few pieces that give many checks, so that quiescence search consists mostly
/// of quiet evasions, on which repetition and the clock have an effect.
const CHECKS: &[&str] = &[
    "8/8/8/8/8/2k5/7r/1K6 w - -",
    "7k/5K2/8/6R1/8/8/8/8 w - -",
    "8/8/8/8/8/8/7R/2rkN2K w - -",
    "7Q/8/8/4Q1r1/8/8/5k1K/8 w - -",
    "8/8/4r3/8/Q7/8/5k1K/8 w - -",
    "6k1/6p1/8/8/8/8/1q4P1/6K1 w - -",
    "k7/1p6/1P6/8/8/6p1/r5P1/7K w - -",
    "8/8/8/3k4/8/3K4/3P1b2/8 b - -",
];

fn check_quiescence_history(clocks: &[u32], games: usize, nodes: u64, seed: u64) {
    let configs = preserving_configs();
    let evaluator = ClassicalEvaluator::default();
    let mut rng = Rng(seed);
    for board in CHECKS {
        for clock in clocks {
            for _ in 0..games {
                let plies = rng.below(14);
                let game = random_game(&format!("{board} {clock} 120"), plies, &mut rng);
                if game.termination().is_none() {
                    let depth = affordable_depth(&game, nodes);
                    assert_equivalent(&game, &evaluator, depth, Some(4), &configs);
                }
            }
        }
    }
}

#[test]
fn quiescence_with_history_matches_the_reference() {
    check_quiescence_history(&[0, 0, 88, 93, 97], 4, 600, 5);
}

extended_quiescence! {
    extended_quiescence_repetitions_1: [0, 0, 0], 21;
    extended_quiescence_repetitions_2: [0, 0, 0], 22;
    extended_quiescence_clocks_1: [84, 88, 92], 23;
    extended_quiescence_clocks_2: [95, 97, 146], 24;
}

/// The unoptimized preset and the reference visit the same tree unless a draw
/// can be claimed.
#[test]
fn plain_negamax_visits_the_reference_tree() {
    let evaluator = MaterialEvaluator::default();
    for fen in MIDDLEGAMES.iter().chain(ENDGAMES) {
        for quiescence in [None, Some(2)] {
            let mut config = config("plain-negamax");
            config.quiescence = quiescence.is_some();
            config.quiescence_max_ply = quiescence.unwrap_or(1);
            let mut engine = SearchEngine::new(evaluator, config).unwrap();
            let result = engine.search(&game(fen), SearchLimits::depth(2)).unwrap();
            let expected = reference::search(&game(fen), &evaluator, 2, quiescence);
            assert_eq!(result.score, expected.score, "{fen}");
            assert_eq!(result.stats.nodes, expected.nodes, "{fen}");
            assert_eq!(
                result.stats.quiescence_nodes, expected.quiescence_nodes,
                "{fen}"
            );
        }
    }
}

#[test]
fn searches_are_deterministic() {
    let evaluator = ClassicalEvaluator::default();
    for text in [
        "full aspiration_windows=true hash_mib=1",
        "full tt_score_reuse=never",
    ] {
        for limits in [SearchLimits::depth(5), SearchLimits::nodes(20_000)] {
            let mut first = SearchEngine::new(evaluator.clone(), config(text)).unwrap();
            let mut second = SearchEngine::new(evaluator.clone(), config(text)).unwrap();
            for fen in MIDDLEGAMES {
                let a = first.search(&game(fen), limits).unwrap();
                first.clear();
                // A different search in between must leave no trace.
                second.search(&game(START), SearchLimits::depth(3)).unwrap();
                second.clear();
                let b = second.search(&game(fen), limits).unwrap();
                assert_eq!(
                    (
                        a.decision,
                        a.score,
                        a.completed_depth,
                        a.stats,
                        a.hash_permille
                    ),
                    (
                        b.decision,
                        b.score,
                        b.completed_depth,
                        b.stats,
                        b.hash_permille
                    ),
                );
                assert_eq!(a.principal_variation, b.principal_variation);
            }
        }
    }
}
