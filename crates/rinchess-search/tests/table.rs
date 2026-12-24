//! The transposition table at depths the reference search cannot reach.
//!
//! The baseline is the same search without a table. `equivalence.rs` verifies
//! that baseline against the reference search; the difference tested here is
//! the table alone. Transpositions, repetitions, and mates at different plies
//! only become frequent at these depths.

mod common;

use common::*;
use rinchess_core::{Game, Position};
use rinchess_search::{ClassicalEvaluator, SearchEngine, SearchLimits};

const BASELINE: &str = "alpha-beta-ordering principal_variation_search=true";

/// Appended to all configurations. Quiescence search consults the history
/// beyond the horizon, so both cases need testing.
const LEAVES: [&str; 2] = ["quiescence=false", "quiescence=true"];

/// Small enough that entries are replaced, large enough to be useful.
const TABLES: [&str; 3] = [
    "alpha-beta-ordering-tt hash_mib=1",
    "alpha-beta-ordering-tt hash_mib=1 principal_variation_search=true",
    "alpha-beta-ordering-tt hash_mib=1 principal_variation_search=true \
     iterative_deepening=true order_pv=true aspiration_windows=true aspiration_margin=5",
];

/// Positions with few moves, chosen for what makes tables go wrong.
const STARTS: &[&str] = &[
    // Mates at many different distances.
    "7k/8/5K2/8/8/8/8/6Q1 w - -",
    "8/8/8/8/8/2k5/7r/1K6 w - -",
    "k7/8/2K5/8/8/8/8/7R w - -",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -",
    // One side is behind and seeks repetition.
    "7k/6p1/6K1/8/8/8/q7/4Q3 w - -",
    "6k1/6p1/8/6Q1/8/8/1q4PP/7K w - -",
    // Few pawns, with king moves in every order.
    "8/8/1p1k4/1P6/8/3K4/8/8 w - -",
    "4k3/8/8/2p5/2P5/8/8/4K3 b - -",
    "8/3k4/8/p1p5/P1P5/8/3K4/8 w - -",
    "8/8/4k3/8/3PK3/8/8/8 b - -",
];

/// Compares every table configuration, cold and then warm, on one game. Returns
/// how many of the searches were completed and compared, and how many were not.
fn assert_table_is_transparent(game: &Game, nodes: u64, leaves: &str) -> (u32, u32) {
    let evaluator = ClassicalEvaluator::default();
    // The deepest search the baseline completes within the budget.
    let probe = config(&format!("{BASELINE} iterative_deepening=true {leaves}"));
    let mut baseline = SearchEngine::new(evaluator.clone(), probe).unwrap();
    let mut limits = SearchLimits::nodes(nodes);
    limits.depth = Some(14);
    let expected = baseline.search(game, limits).unwrap();
    let depth = expected.completed_depth;
    let (mut compared, mut skipped) = (0, 0);
    for text in TABLES {
        let text = format!("{text} {leaves}");
        let mut engine = SearchEngine::new(evaluator.clone(), config(&text)).unwrap();
        for target in [depth, depth.saturating_sub(1).max(1), depth] {
            // Without iterative deepening, a few searches would take forever.
            let mut limits = SearchLimits::depth(target);
            limits.nodes = Some(4 * nodes);
            let result = engine.search(game, limits).unwrap();
            if result.completed_depth < target {
                skipped += 1;
                continue;
            }
            check_result(game, &result, &engine);
            if target == depth {
                compared += 1;
                assert_eq!(
                    result.score,
                    expected.score,
                    "{} depth {depth} {text}",
                    describe(game)
                );
            }
        }
    }
    (compared, skipped)
}

fn check(starts: &[&str], clocks: &[u32], games: usize, nodes: u64, seed: u64) {
    let mut rng = Rng(seed);
    let (mut compared, mut skipped) = (0, 0);
    for start in starts {
        for clock in clocks {
            for _ in 0..games {
                let plies = rng.below(12);
                let game = random_game(&format!("{start} {clock} 80"), plies, &mut rng);
                if game.termination().is_none() {
                    for leaves in LEAVES {
                        let counts = assert_table_is_transparent(&game, nodes, leaves);
                        compared += counts.0;
                        skipped += counts.1;
                    }
                }
            }
        }
    }
    println!("{compared} searches compared, {skipped} incomplete");
    assert!(compared > 4 * skipped);
}

#[test]
fn scores_do_not_depend_on_the_table() {
    check(STARTS, &[0], 3, 30_000, 1);
}

#[test]
fn scores_do_not_depend_on_the_table_near_the_fifty_move_limit() {
    check(STARTS, &[84, 90, 95], 1, 30_000, 2);
}

/// Searches of different depths meet the same mates at different plies.
#[test]
fn mates_are_measured_from_the_current_root() {
    let evaluator = ClassicalEvaluator::default();
    let mut mates = 0;
    for (king, rook, side) in (0..8).flat_map(|rook| {
        ["4K3", "5K2"]
            .into_iter()
            .flat_map(move |king| ["w", "b"].map(|side| (king, rook, side)))
    }) {
        let rank = format!("{rook}R{}", 7 - rook).replace('0', "");
        let fen = format!("6k1/8/{king}/8/8/8/8/{rank} {side} - - 0 1");
        // A rook on the king's file may give check on the wrong turn.
        let Ok(position) = Position::from_fen(&fen) else {
            continue;
        };
        let game = Game::from_position(position);
        for text in TABLES {
            let mut engine = SearchEngine::new(evaluator.clone(), config(text)).unwrap();
            for depth in [6, 5, 4, 3, 5, 6] {
                let limits = SearchLimits::depth(depth);
                let mut fresh = SearchEngine::new(evaluator.clone(), config(BASELINE)).unwrap();
                let expected = fresh.search(&game, limits).unwrap().score;
                let result = engine.search(&game, limits).unwrap();
                assert_eq!(result.score, expected, "{} {depth} {text}", describe(&game));
                mates += u32::from(expected.is_mate());
            }
        }
    }
    assert!(mates > 100);
}

/// Extended tests, split so that they run in parallel.
macro_rules! extended {
    ($($name:ident: $starts:expr, $clocks:expr, $seed:expr;)*) => {
        $(
            #[test]
            #[ignore = "extended"]
            fn $name() {
                check(&$starts, &$clocks, 6, 200_000, $seed);
            }
        )*
    };
}

extended! {
    extended_mates: STARTS[..4], [0, 0, 0], 11;
    extended_repetitions: STARTS[4..6], [0, 0, 0, 0], 12;
    extended_pawns: STARTS[6..], [0, 0, 0], 13;
    extended_clocks_1: STARTS[..5], [82, 88, 93], 14;
    extended_clocks_2: STARTS[5..], [82, 88, 93], 15;
}
