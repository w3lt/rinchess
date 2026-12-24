//! Draw claims, repetition, and finished games.

mod common;

use common::*;
use rinchess_core::{DrawClaim, Game};
use rinchess_search::{
    ClassicalEvaluator, Decision, MaterialEvaluator, Score, SearchEngine, SearchLimits,
    SearchResult, SearchTermination,
};

const CONFIGS: [&str; 4] = [
    "plain-negamax",
    "alpha-beta-ordering-tt",
    "full",
    "full aspiration_windows=true",
];

fn search(game: &Game, text: &str, depth: u32) -> SearchResult {
    let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config(text)).unwrap();
    let result = engine.search(game, SearchLimits::depth(depth)).unwrap();
    check_result(game, &result, engine.evaluator());
    result
}

/// White has an extra rook. Shuffling repeats the start twice more.
const ROOK_UP: &str = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
const CYCLE: &str = "a1b1 e8d8 b1a1 d8e8";

#[test]
fn the_losing_side_claims_an_existing_threefold_repetition() {
    let game = game_with(ROOK_UP, &format!("a1a2 e8d8 a2a1 d8e8 {CYCLE} a1a2"));
    // Not yet: Black is to move in a position that occurred twice.
    assert_eq!(game.repetition_count(), 2);
    let game = game_with(ROOK_UP, "a1a2 e8d8 a2a1 d8e8 a1a2 e8d8 a2a1 d8e8 a1a2");
    assert!(game.can_claim_draw(DrawClaim::ThreefoldRepetition));
    for text in CONFIGS {
        let result = search(&game, text, 3);
        let claim = Decision::ClaimDraw(DrawClaim::ThreefoldRepetition);
        assert_eq!(result.decision, Some(claim), "{text}");
        assert_eq!(result.score, Score::DRAW);
        assert!(
            result.best_move.is_some(),
            "a move for those who cannot claim"
        );
    }
}

#[test]
fn the_winning_side_plays_on_instead_of_claiming() {
    let game = game_with(ROOK_UP, &format!("{CYCLE} {CYCLE}"));
    assert!(game.can_claim_draw(DrawClaim::ThreefoldRepetition));
    for text in CONFIGS {
        let result = search(&game, text, 3);
        assert!(result.score > Score::centipawns(300), "{text}");
        assert!(matches!(result.decision, Some(Decision::Play(_))));
    }
}

#[test]
fn a_draw_is_claimed_with_the_move_that_repeats() {
    let game = game_with(ROOK_UP, &format!("{CYCLE} a1b1 e8d8 b1a1"));
    assert!(!can_claim(&game));
    let mv = game.position().parse_uci("d8e8").unwrap();
    for text in CONFIGS {
        let result = search(&game, text, 3);
        let claim = Decision::ClaimDrawWith(DrawClaim::ThreefoldRepetition, mv);
        assert_eq!(result.decision, Some(claim), "{text}");
        assert_eq!(result.score, Score::DRAW);
        assert_eq!(result.principal_variation.to_string(), "d8e8");
    }
}

#[test]
fn a_second_occurrence_is_not_yet_a_draw() {
    // Without the first cycle the same move only repeats once.
    let game = game_with(ROOK_UP, "a1b1 e8d8 b1a1");
    for text in CONFIGS {
        assert!(search(&game, text, 3).score < Score::centipawns(-300));
    }
}

#[test]
fn the_fifty_move_rule_saves_the_losing_side() {
    for text in CONFIGS {
        let game = game("4k3/8/8/8/8/8/8/R3K3 b - - 99 80");
        let result = search(&game, text, 3);
        assert!(
            matches!(
                result.decision,
                Some(Decision::ClaimDrawWith(DrawClaim::FiftyMoveRule, _))
            ),
            "{text}"
        );
        assert_eq!(result.score, Score::DRAW);
    }
}

#[test]
fn mate_on_the_hundredth_ply_counts() {
    for text in CONFIGS {
        let game = game("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 99 80");
        let result = search(&game, text, 3);
        assert_eq!(result.score, Score::mate_in(1), "{text}");
        assert!(matches!(result.decision, Some(Decision::Play(_))));
    }
}

#[test]
fn a_pawn_move_keeps_a_winning_game_alive() {
    // Any other move lets Black claim a draw.
    let game = game("4k3/8/8/8/8/8/P7/R3K3 w - - 99 80");
    for text in CONFIGS {
        let result = search(&game, text, 2);
        assert!(result.score > Score::centipawns(300), "{text}");
        let from = result.best_move.unwrap().from();
        assert_eq!(from.to_string(), "a2", "{text}");
    }
}

#[test]
fn finished_games_are_not_searched() {
    for (fen, score) in [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", Score::mated_in(0)),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", Score::DRAW),
        ("7k/8/6K1/8/8/8/8/8 b - - 0 1", Score::DRAW),
        ("R6k/8/6K1/8/8/8/8/8 b - - 150 200", Score::mated_in(0)),
        ("7k/8/6K1/8/8/8/8/R7 b - - 150 200", Score::DRAW),
    ] {
        let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config("full")).unwrap();
        let result = engine.search(&game(fen), SearchLimits::depth(5)).unwrap();
        assert_eq!(result.termination, SearchTermination::GameOver);
        assert_eq!((result.decision, result.best_move), (None, None));
        assert_eq!(result.score, score, "{fen}");
        assert_eq!(result.stats.total_nodes(), 0);
    }
}

#[test]
fn a_claimed_draw_ends_the_game_for_the_search_too() {
    let mut game = game_with(ROOK_UP, &format!("{CYCLE} {CYCLE}"));
    game.claim_draw(DrawClaim::ThreefoldRepetition).unwrap();
    let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config("full")).unwrap();
    let result = engine.search(&game, SearchLimits::depth(5)).unwrap();
    assert_eq!(result.termination, SearchTermination::GameOver);
    assert_eq!(result.score, Score::DRAW);
}

#[test]
fn trading_into_a_dead_position_is_a_draw() {
    // Taking the bishop leaves a lone knight, which is worth nothing. Any other
    // move keeps the slightly worse side of knight against bishop.
    let game = game("8/8/8/5k2/8/2N5/3b4/2K5 w - - 0 1");
    for text in ["alpha-beta", "alpha-beta quiescence=true"] {
        let mut engine = SearchEngine::new(MaterialEvaluator::default(), config(text)).unwrap();
        let result = engine.search(&game, SearchLimits::depth(1)).unwrap();
        assert_eq!(result.score, Score::DRAW, "{text}");
        assert_eq!(result.best_move.unwrap().to_string(), "c1d2", "{text}");
    }
}
