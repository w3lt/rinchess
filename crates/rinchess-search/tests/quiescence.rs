//! Draw rules and history inside quiescence search.
//!
//! In most positions here, White is far ahead but has a single legal move, so
//! that a search to depth 1 leads to one horizon position. The score then shows
//! directly what quiescence search makes of it.

mod common;

use common::*;
use rinchess_core::{DrawClaim, Game, Termination};
use rinchess_search::{
    ClassicalEvaluator, Decision, Score, SearchEngine, SearchLimits, SearchResult, reference,
};

const CONFIGS: [&str; 5] = [
    "plain-negamax quiescence=true",
    "alpha-beta quiescence=true",
    "alpha-beta-ordering-tt quiescence=true",
    "full tt_score_reuse=exact-depth aspiration_windows=true",
    "full",
];

/// White's only move blocks a check and gives one. Black then escapes with a
/// quiet king move, `c2d1` among others.
const EVASION: (&str, &str) = ("8/8/8/8/8/8/7R/2rkN2K", "e1g2 d1c2 g2e1 c2d1");
const EVASION_ROOT: &str = "8/8/8/8/8/8/2k3NR/2r4K";

/// White's only move leaves Black without check, and with no captures.
const QUIET: (&str, &str) = ("7Q/8/8/4Q1r1/8/8/5k1K/8", "h2h1 g5g1 h1h2 g1g5");
const QUIET_ROOT: &str = "7Q/8/8/4Q3/8/8/5k2/6rK";

/// Searches with every configuration, compares with the reference, and returns
/// one of the results, which can differ in the move only.
fn search(game: &Game, depth: u32) -> SearchResult {
    let evaluator = ClassicalEvaluator::default();
    let expected = reference::search(game, &evaluator, depth, Some(32));
    let results = CONFIGS.map(|text| {
        let mut engine = SearchEngine::new(evaluator.clone(), config(text)).unwrap();
        let result = engine.search(game, SearchLimits::depth(depth)).unwrap();
        assert_eq!(result.score, expected.score, "{} {text}", describe(game));
        check_result(game, &result, &engine);
        result
    });
    let [_, result, ..] = results;
    result
}

/// Plays `cycles` complete cycles and then the first two moves of another, so
/// that White has to continue with its only move.
fn repeated((board, cycle): (&str, &str), cycles: usize) -> Game {
    let half = &cycle[..9];
    let moves = format!("{}{half}", format!("{cycle} ").repeat(cycles));
    let game = game_with(&format!("{board} w - - 0 1"), &moves);
    assert_eq!(game.position().legal_moves().len(), 1);
    game
}

fn at_clock(board: &str, clock: u32) -> Game {
    let game = game(&format!("{board} w - - {clock} 120"));
    assert_eq!(game.position().legal_moves().len(), 1);
    game
}

const WINNING: Score = Score::centipawns(200);

#[test]
fn a_quiet_evasion_reaches_the_fifty_move_limit() {
    // White moves on ply 99, and Black escapes on ply 100.
    assert_eq!(search(&at_clock(EVASION_ROOT, 98), 1).score, Score::DRAW);
    assert!(search(&at_clock(EVASION_ROOT, 97), 1).score > WINNING);
}

#[test]
fn a_quiet_evasion_repeats_a_position_of_the_game() {
    assert_eq!(search(&repeated(EVASION, 1), 1).score, Score::DRAW);
    assert!(search(&repeated(EVASION, 0), 1).score > WINNING);
}

#[test]
fn a_quiet_move_is_declared_to_claim_the_fifty_move_rule() {
    assert_eq!(search(&at_clock(QUIET_ROOT, 98), 1).score, Score::DRAW);
    assert!(search(&at_clock(QUIET_ROOT, 97), 1).score > WINNING);
}

#[test]
fn a_quiet_move_is_declared_to_claim_a_repetition() {
    assert_eq!(search(&repeated(QUIET, 1), 1).score, Score::DRAW);
    assert!(search(&repeated(QUIET, 0), 1).score > WINNING);
}

#[test]
fn a_claim_needs_a_move_that_advances_the_counter() {
    // Black's only moves are with the pawn, which restarts the count.
    let game = game("8/8/8/8/8/p7/2Q5/k1K5 w - - 98 120");
    let locked = game_with("8/8/8/7p/8/5Q2/8/k1K5 w - - 97 120", "f3b3");
    assert_eq!(locked.position().legal_moves().len(), 1);
    assert_eq!(locked.position().halfmove_clock(), 98);
    for game in [game, locked] {
        search(&game, 1);
        search(&game, 2);
    }
}

#[test]
fn claims_beyond_the_capture_limit_remain_possible() {
    // The right to claim does not depend on how many captures are searched.
    let evaluator = ClassicalEvaluator::default();
    for board in [EVASION_ROOT, QUIET_ROOT] {
        let game = at_clock(board, 98);
        for text in CONFIGS {
            let mut config = config(text);
            config.quiescence_max_ply = 1;
            let mut engine = SearchEngine::new(evaluator.clone(), config).unwrap();
            let result = engine.search(&game, SearchLimits::depth(1)).unwrap();
            assert_eq!(result.score, Score::DRAW, "{board} {text}");
        }
    }
}

#[test]
fn the_winning_side_need_not_claim() {
    // At the horizon White could claim a draw with any quiet move.
    let rook_up = game("4k3/8/8/8/8/8/8/R3K3 b - - 98 120");
    assert!(search(&rook_up, 1).score < Score::centipawns(-300));
    // In check at the horizon, White can claim with a king move or win the
    // checking rook.
    let capture = game("7k/8/8/8/8/6P1/r6P/2Q4K b - - 98 120");
    assert!(search(&capture, 1).score < Score::centipawns(-300));
}

#[test]
fn an_evasion_that_mates_precedes_the_fifty_move_rule() {
    // After h7h5+, the bishop blocks on g5 and uncovers mate by the rook, on
    // the hundredth ply. A unit test of the search checks the value of that
    // line; this one checks that the draw does not tempt White.
    let game = game("8/7R/pppp4/k7/8/8/6PP/1rb4K w - - 98 120");
    let check = game.position().parse_uci("h7h5").unwrap();
    let mut line = game.clone();
    line.play(check).unwrap();
    line.play_uci("c1g5").unwrap();
    assert!(matches!(
        line.termination(),
        Some(Termination::Checkmate { .. })
    ));
    let result = search(&game, 1);
    assert_ne!(result.best_move, Some(check));
    assert!(result.score < Score::DRAW);
}

#[test]
fn mate_precedes_the_automatic_draw_at_the_horizon() {
    let mate = game("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 149 120");
    assert_eq!(search(&mate, 1).score, Score::mate_in(1));
    // Without a mate, the same move ends the game as a draw.
    let draw = game("6k1/5pp1/7p/8/8/8/5PPP/3R2K1 w - - 149 120");
    let result = search(&draw, 1);
    assert!(
        result.score > Score::DRAW,
        "a pawn move restarts the counter"
    );
}

#[test]
fn automatic_draws_end_the_game_near_the_horizon() {
    // Four occurrences, and later 149 plies: one more ends the game.
    for (game, reason) in [
        (repeated(EVASION, 3), Termination::FivefoldRepetition),
        (
            at_clock(EVASION_ROOT, 148),
            Termination::SeventyFiveMoveRule,
        ),
    ] {
        let mut line = game.clone();
        for mv in ["g2e1", "c2d1"] {
            line.play_uci(mv).unwrap();
        }
        assert_eq!(line.termination(), Some(reason));
        assert_eq!(search(&game, 1).score, Score::DRAW);
    }
}

#[test]
fn stalemate_and_dead_positions_are_draws_whatever_the_history() {
    for clock in [0, 97, 98, 99] {
        // The capture stalemates; the capture leaves bare kings.
        search(
            &game(&format!("7k/8/6p1/8/8/8/6Q1/K7 w - - {clock} 120")),
            1,
        );
        let dead = game(&format!("8/8/8/8/8/2k5/1p6/1K6 w - - {clock} 120"));
        search(&dead, 1);
        search(&dead, 2);
    }
}

#[test]
fn a_draw_found_by_quiescence_leaves_the_decision_to_the_player() {
    let result = search(&at_clock(QUIET_ROOT, 98), 1);
    // White cannot claim before moving and has nothing better than to play.
    assert!(matches!(
        result.decision,
        Some(Decision::Play(_) | Decision::ClaimDrawWith(DrawClaim::FiftyMoveRule, _))
    ));
}

/// Scores learned with one history must not be used with another. The table is
/// kept between the searches, in both orders. Depth 3 stores the scores of the
/// positions tested above in interior nodes.
#[test]
fn equal_positions_with_different_histories_are_kept_apart() {
    let evaluator = ClassicalEvaluator::default();
    let variants = |(board, cycle): (&str, &str), root: &str| {
        let start = format!("{board} w - - 0 1");
        // The position before White is checked, reached in different ways.
        let mut games: Vec<_> = (0..3)
            .map(|cycles| {
                let moves = format!("{}{}", format!("{cycle} ").repeat(cycles), &cycle[..4]);
                game_with(&start, &moves)
            })
            .collect();
        // The same position with different clocks.
        let position = games[0].position().to_fen();
        let board = position.split(' ').next().unwrap();
        for clock in [0, 93, 94, 95, 96, 97, 98] {
            games.push(game(&format!("{board} b - - {clock} 120")));
        }
        for clock in [0, 94, 95, 96, 97, 98] {
            games.push(at_clock(root, clock));
        }
        games
    };
    let mut distinct = std::collections::HashSet::new();
    for (cycle, root) in [(EVASION, EVASION_ROOT), (QUIET, QUIET_ROOT)] {
        let games = variants(cycle, root);
        for depth in 1..=2 {
            let expected: Vec<_> = games
                .iter()
                .map(|game| reference::search(game, &evaluator, depth, Some(2)).score)
                .collect();
            distinct.extend(expected.iter().copied());
            for text in &CONFIGS[2..4] {
                let mut config = config(text);
                config.quiescence_max_ply = 2;
                for first in 0..games.len() {
                    for second in 0..games.len() {
                        let mut engine =
                            SearchEngine::new(evaluator.clone(), config.clone()).unwrap();
                        for index in [first, second] {
                            let limits = SearchLimits::depth(depth);
                            let result = engine.search(&games[index], limits).unwrap();
                            assert_eq!(
                                result.score,
                                expected[index],
                                "{} after {} {text} {depth}",
                                describe(&games[index]),
                                describe(&games[first])
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(distinct.len() > 4, "the histories must make a difference");
}
