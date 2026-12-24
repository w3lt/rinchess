//! Positions with a known best move or value.
//!
//! Mates are verified by a solver that knows nothing about scores, windows, or
//! evaluation: it only asks whether a side can force mate within a number of
//! plies.

mod common;

use common::*;
use rinchess_core::{MoveKind, Position};
use rinchess_search::{
    ClassicalEvaluator, MaterialEvaluator, Score, SearchEngine, SearchLimits, SearchResult,
};

/// Returns whether the side to move can force mate within `plies` plies.
fn can_force_mate(position: &mut Position, plies: u32) -> bool {
    plies > 0
        && position.legal_moves().iter().any(|&mv| {
            let undo = position.make_legal_move(mv);
            let mates = is_mated_within(position, plies - 1);
            position.unmake_move(mv, undo);
            mates
        })
}

/// Returns whether the side to move is mated within `plies` plies, whatever it
/// does.
fn is_mated_within(position: &mut Position, plies: u32) -> bool {
    let moves = position.legal_moves();
    if moves.is_empty() {
        return position.is_check();
    }
    moves.iter().all(|&mv| {
        let undo = position.make_legal_move(mv);
        let mates = plies > 1 && can_force_mate(position, plies - 1);
        position.unmake_move(mv, undo);
        mates
    })
}

/// Configurations expected to solve tactics, all in one iteration or more.
const CONFIGS: [&str; 5] = [
    "alpha-beta",
    "alpha-beta-ordering-tt",
    "full",
    "full aspiration_windows=true",
    "full quiescence=false tt_score_reuse=exact-depth",
];

fn search(fen: &str, text: &str, depth: u32) -> SearchResult {
    let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config(text)).unwrap();
    engine
        .search(&game(fen), SearchLimits::depth(depth))
        .unwrap()
}

/// Checks that every configuration finds the shortest mate, in exactly `plies`
/// plies, with one of the moves the solver confirms.
fn assert_mate_in(fen: &str, plies: u32) {
    let mut root = position(fen);
    assert!(can_force_mate(&mut root, plies), "{fen}");
    assert!(plies < 3 || !can_force_mate(&mut root, plies - 2), "{fen}");
    for text in CONFIGS {
        // Searching deeper must not lead to a longer mate.
        for depth in [plies, plies + 1] {
            let result = search(fen, text, depth);
            assert_eq!(result.score, Score::mate_in(plies as usize), "{fen} {text}");
            let mv = result.best_move.unwrap();
            let undo = root.make_move(mv).unwrap();
            assert!(is_mated_within(&mut root, plies - 1), "{fen} {text} {mv}");
            root.unmake_move(mv, undo);
            let engine = SearchEngine::new(ClassicalEvaluator::default(), config(text)).unwrap();
            check_result(&game(fen), &result, &engine);
        }
    }
}

#[test]
fn mates_in_one() {
    for fen in [
        "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1",
    ] {
        assert_mate_in(fen, 1);
    }
}

#[test]
fn mates_in_two() {
    for fen in [
        // Paul Morphy's problem.
        "kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1",
        "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1",
        "6k1/8/6K1/8/8/8/8/R6R w - - 0 1",
    ]
    .into_iter()
    .filter(|fen| !can_force_mate(&mut position(fen), 1))
    {
        assert_mate_in(fen, 3);
    }
}

#[test]
fn longer_mates() {
    // King and rook against king, with the defender already confined.
    assert_mate_in("6k1/8/4K3/8/8/8/8/R7 w - - 0 1", 5);
    assert_mate_in("k7/8/2K5/8/8/8/8/7R w - - 0 1", 3);
}

#[test]
fn a_mate_by_en_passant_or_underpromotion_is_found() {
    for (fen, mv) in [
        ("8/2K5/k7/Pp6/R7/2N5/8/7r w - b6 0 1", "a5b6"),
        ("rN1K4/1k6/5p2/1Pp5/8/8/8/1R4B1 w - c6 0 1", "b5c6"),
        ("8/3P4/2KBk3/8/8/5R2/8/8 w - - 0 1", "d7d8n"),
        ("K7/1P1p4/k1N2B2/8/8/8/8/1R6 w - - 0 1", "b7b8n"),
    ] {
        assert_mate_in(fen, 1);
        for text in CONFIGS {
            let best = search(fen, text, 1).best_move.unwrap();
            assert_eq!(best.to_string(), mv, "{fen}");
            assert!(best.kind() == MoveKind::EnPassant || best.promotion().is_some());
        }
    }
}

#[test]
fn an_unavoidable_mate_is_delayed() {
    for (fen, plies) in [
        // One defense lasts longer than the others.
        ("7k/8/5K2/8/8/8/8/6Q1 b - - 0 1", 2),
        ("6k1/8/5K2/8/8/8/8/R7 b - - 0 1", 4),
    ] {
        let mut root = position(fen);
        assert!(is_mated_within(&mut root, plies), "{fen}");
        assert!(!is_mated_within(&mut root, plies - 2), "{fen}");
        for text in CONFIGS {
            let result = search(fen, text, plies + 1);
            assert_eq!(
                result.score,
                Score::mated_in(plies as usize),
                "{fen} {text}"
            );
            let mv = result.best_move.unwrap();
            let undo = root.make_move(mv).unwrap();
            assert!(
                plies < 4 || !can_force_mate(&mut root, plies - 3),
                "{fen} {mv}"
            );
            root.unmake_move(mv, undo);
        }
    }
}

#[test]
fn an_immediate_mate_is_avoided() {
    // Black threatens a back-rank mate; taking the pawn on a7 allows it.
    let fen = "3r2k1/p4ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";
    let mut after = position(fen);
    let greedy = after.parse_uci("a1a7").unwrap();
    let _ = after.make_move(greedy).unwrap();
    assert!(can_force_mate(&mut after, 1));
    for text in CONFIGS {
        let best = search(fen, text, 2).best_move.unwrap();
        assert_ne!(best, greedy, "{text}");
        let mut position = position(fen);
        let _ = position.make_move(best).unwrap();
        assert!(!can_force_mate(&mut position, 1), "{text} {best}");
    }
}

#[test]
fn a_winning_side_avoids_stalemate() {
    // Taking the pawn wins the most material but is stalemate.
    let fen = "7k/8/6p1/8/8/8/8/K5Q1 w - - 0 1";
    for text in ["alpha-beta", "alpha-beta quiescence=true"] {
        let mut engine = SearchEngine::new(MaterialEvaluator::default(), config(text)).unwrap();
        let result = engine.search(&game(fen), SearchLimits::depth(1)).unwrap();
        assert_eq!(result.score, Score::centipawns(800), "{text}");
        assert_ne!(result.best_move.unwrap().to_string(), "g1g6");
    }
}

#[test]
fn a_losing_side_seeks_stalemate() {
    // Black is a queen down, but giving away the rook leaves no legal move.
    let fen = "7k/8/6QK/8/8/8/8/6r1 b - - 0 1";
    let result = search(fen, "full", 3);
    assert_eq!(result.score, Score::DRAW);
    assert_eq!(result.best_move.unwrap().to_string(), "g1g6");
}

#[test]
fn a_knight_promotion_wins_a_queen() {
    let fen = "8/5P1k/4q3/8/8/8/P7/K7 w - - 0 1";
    for text in CONFIGS {
        let best = search(fen, text, 3).best_move.unwrap();
        assert_eq!(best.to_string(), "f7f8n", "{text}");
    }
}

#[test]
fn the_only_evasion_is_found() {
    let fen = "R5k1/3r1ppp/8/8/8/8/8/6K1 b - - 0 1";
    let moves = position(fen).legal_moves();
    assert_eq!(moves.len(), 1);
    for text in CONFIGS {
        assert_eq!(search(fen, text, 2).best_move, Some(moves[0]), "{text}");
    }
}

#[test]
fn quiescence_sees_past_the_horizon() {
    // The queen can take a pawn that is protected by another pawn.
    let fen = "4k3/2p5/3p4/8/8/8/3Q4/4K3 w - - 0 1";
    let search = |text| {
        let mut engine = SearchEngine::new(MaterialEvaluator::default(), config(text)).unwrap();
        engine.search(&game(fen), SearchLimits::depth(1)).unwrap()
    };
    let naive = search("alpha-beta");
    assert_eq!(naive.best_move.unwrap().to_string(), "d2d6");
    assert_eq!(naive.score, Score::centipawns(800));
    assert_eq!(naive.stats.quiescence_nodes, 0);
    let quiet = search("alpha-beta quiescence=true");
    assert_ne!(quiet.best_move.unwrap().to_string(), "d2d6");
    assert_eq!(quiet.score, Score::centipawns(700));
    assert!(quiet.stats.quiescence_nodes > 0);
}

#[test]
fn quiescence_never_stands_pat_in_check() {
    let search = |fen| {
        let config = config("alpha-beta quiescence=true");
        let mut engine = SearchEngine::new(MaterialEvaluator::default(), config).unwrap();
        engine.search(&game(fen), SearchLimits::depth(1)).unwrap()
    };
    // The knight forks king and queen. Black is a queen ahead at the horizon,
    // but has to answer the check and loses it.
    let fork = search("q3k3/8/8/1N6/8/8/7P/4K3 w - - 0 1");
    assert_eq!(fork.best_move.unwrap().to_string(), "b5c7");
    assert_eq!(fork.score, Score::centipawns(420));
    // Two rooks ahead, but mated.
    let mate = search("6k1/5ppp/8/8/8/8/rr3PPP/3R2K1 w - - 0 1");
    assert_eq!(mate.score, Score::mate_in(1));
}
