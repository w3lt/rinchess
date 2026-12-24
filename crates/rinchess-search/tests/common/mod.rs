//! Helpers shared by the integration tests.
#![allow(dead_code)] // Each test binary uses a different subset.

use rinchess_core::{DrawClaim, Game, Move, Outcome, Position};
use rinchess_search::{
    Decision, Evaluator, PrincipalVariation, Score, SearchConfig, SearchEngine, SearchResult,
};

pub const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
pub const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

/// Middlegames and positions with special moves.
pub const MIDDLEGAMES: &[&str] = &[
    START,
    KIWIPETE,
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
];

/// Endgames with few moves, which can be searched deeply.
pub const ENDGAMES: &[&str] = &[
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "8/8/4k3/8/8/3K4/3R4/8 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "8/8/1p1k4/1P6/8/3K4/8/8 w - - 0 1",
    "8/5k2/8/2p5/3B4/3K4/8/8 b - - 0 1",
    "8/Pk6/8/8/8/8/6Kp/8 w - - 0 1",
    "8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1",
    "7k/8/5K2/6P1/8/8/8/8 w - - 0 1",
    "8/8/8/3k4/3p4/3K4/8/7N w - - 0 1",
];

pub fn position(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"))
}

pub fn game(fen: &str) -> Game {
    Game::from_position(position(fen))
}

/// Starts a game from a FEN and plays moves in UCI notation.
pub fn game_with(fen: &str, moves: &str) -> Game {
    let mut game = game(fen);
    for mv in moves.split_whitespace() {
        game.play_uci(mv)
            .unwrap_or_else(|error| panic!("{fen} {mv}: {error}"));
    }
    game
}

pub fn config(text: &str) -> SearchConfig {
    text.parse()
        .unwrap_or_else(|error| panic!("{text}: {error}"))
}

/// Describes a game completely, for failure messages.
pub fn describe(game: &Game) -> String {
    let mut start = game.clone();
    while start.undo().is_some() {}
    let moves: Vec<_> = game.moves().map(|mv| mv.to_string()).collect();
    format!("{} moves {}", start.position().to_fen(), moves.join(" "))
}

/// SplitMix64: small, portable, and reproducible from its seed.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Plays up to `plies` random moves. With probability one half, a move that
/// takes back the player's previous one is preferred, which makes repetitions
/// frequent. Stops before the game ends.
pub fn random_game(fen: &str, plies: usize, rng: &mut Rng) -> Game {
    let mut game = game(fen);
    for _ in 0..plies {
        let moves = game.position().legal_moves();
        let back = game.moves().rev().nth(1).and_then(|last| {
            let is_reverse = |mv: &&Move| mv.from() == last.to() && mv.to() == last.from();
            moves.iter().find(is_reverse).copied()
        });
        let mv = match back {
            Some(back) if rng.below(2) == 0 => back,
            _ => moves[rng.below(moves.len())],
        };
        game.play(mv).unwrap();
        if game.termination().is_some() {
            game.undo();
            break;
        }
    }
    game
}

/// Whether the player to move can claim a draw with some intended move.
pub fn can_claim_with_a_move(game: &Game) -> bool {
    let moves = game.position().legal_moves();
    CLAIMS
        .iter()
        .any(|&claim| moves.iter().any(|&mv| game.can_claim_draw_with(claim, mv)))
}

const CLAIMS: [DrawClaim; 2] = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule];

pub fn can_claim(game: &Game) -> bool {
    CLAIMS.iter().any(|&claim| game.can_claim_draw(claim))
}

/// Checks that a principal variation is legal and that the position it leads
/// to explains the score. With quiescence search, a leaf where the player to
/// move is not in check is worth at least a draw that can be claimed there.
pub fn check_line<E: Evaluator>(
    game: &Game,
    line: &PrincipalVariation,
    score: Score,
    evaluator: &E,
    quiescence: bool,
) {
    let context = || format!("{} pv {line} score {score}", describe(game));
    if can_claim(game) && score == Score::DRAW {
        return; // The line is what happens without the claim.
    }
    assert!(!line.is_empty(), "{}", context());
    let us = game.position().side_to_move();
    let mut end = game.clone();
    for (ply, &mv) in line.iter().enumerate() {
        end.play(mv)
            .unwrap_or_else(|error| panic!("{}: {error}", context()));
        let last = ply + 1 == line.len();
        assert!(last || end.termination().is_none(), "{}", context());
    }
    let expected = match end.outcome() {
        Some(Outcome::Win(winner)) if winner == us => Score::mate_in(line.len()),
        Some(Outcome::Win(_)) => Score::mated_in(line.len()),
        Some(Outcome::Draw) => Score::DRAW,
        None if can_claim(&end) => Score::DRAW,
        None => {
            let mut leaf = evaluator.evaluate(end.position());
            if quiescence && can_claim_with_a_move(&end) {
                leaf = leaf.max(Score::DRAW);
            }
            if end.position().side_to_move() == us {
                leaf
            } else {
                -leaf
            }
        }
    };
    assert_eq!(score, expected, "{}", context());
}

/// Checks everything that must hold for every completed search.
pub fn check_result<E: Evaluator>(game: &Game, result: &SearchResult, engine: &SearchEngine<E>) {
    check_line(
        game,
        &result.principal_variation,
        result.score,
        engine.evaluator(),
        engine.config().quiescence,
    );
    let best_move = result.best_move.expect("the game is not over");
    assert!(game.position().is_legal(best_move));
    assert_eq!(result.principal_variation.first(), Some(&best_move));
    let mut game = game.clone();
    match result.decision.expect("the game is not over") {
        Decision::Play(mv) => {
            assert_eq!(mv, best_move);
            game.play(mv).unwrap();
        }
        Decision::ClaimDraw(claim) => game.claim_draw(claim).unwrap(),
        Decision::ClaimDrawWith(claim, mv) => game.claim_draw_with(claim, mv).unwrap(),
    }
}
