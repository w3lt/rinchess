//! Game history, repetition, draw claims, and termination.

mod common;

use common::position;
use rinchess_core::{
    ClaimError, Color, DrawClaim, Game, Outcome, PlayError, Position, Termination,
};

fn game(fen: &str) -> Game {
    Game::from_position(position(fen))
}

fn play(game: &mut Game, moves: &str) {
    for text in moves.split_whitespace() {
        game.play_uci(text)
            .unwrap_or_else(|error| panic!("{text}: {error}"));
    }
}

/// Returns to the starting position without changing any rights.
const KNIGHT_CYCLE: &str = "g1f3 g8f6 f3g1 f6g8";

#[test]
fn new_game_starts_from_the_initial_position() {
    let game = Game::new();
    assert_eq!(*game.position(), Position::startpos());
    assert_eq!(game.outcome(), None);
    assert_eq!(game.termination(), None);
    assert_eq!(game.moves().count(), 0);
    assert_eq!(game.repetition_count(), 1);
}

#[test]
fn moves_are_recorded_and_undone_in_order() {
    let mut game = Game::new();
    play(&mut game, "e2e4 e7e5 g1f3");
    let moves: Vec<_> = game.moves().map(|mv| mv.to_string()).collect();
    assert_eq!(moves, ["e2e4", "e7e5", "g1f3"]);
    assert_eq!(game.undo().unwrap().to_string(), "g1f3");
    assert_eq!(
        game.position().to_fen(),
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"
    );
    assert!(game.undo().is_some() && game.undo().is_some());
    assert_eq!(game.undo(), None);
    assert_eq!(*game.position(), Position::startpos());
}

#[test]
fn rejected_moves_do_not_change_the_game() {
    let mut game = Game::new();
    assert_eq!(game.play_uci("e2e5"), Err(PlayError::IllegalMove));
    assert_eq!(game.play_uci("nonsense"), Err(PlayError::MalformedMove));
    let foreign = position("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")
        .parse_uci("a1a5")
        .unwrap();
    assert_eq!(game.play(foreign), Err(PlayError::IllegalMove));
    assert_eq!(*game.position(), Position::startpos());
    assert_eq!(game.moves().count(), 0);
}

#[test]
fn checkmate_ends_the_game_with_a_winner() {
    let mut game = Game::new();
    play(&mut game, "f2f3 e7e5 g2g4 d8h4");
    let mate = Termination::Checkmate {
        winner: Color::Black,
    };
    assert_eq!(game.termination(), Some(mate));
    assert_eq!(game.outcome(), Some(Outcome::Win(Color::Black)));
    assert_eq!(game.play_uci("a2a3"), Err(PlayError::GameOver(mate)));
    assert_eq!(
        game.claim_draw(DrawClaim::ThreefoldRepetition),
        Err(ClaimError::GameOver(mate))
    );
    game.undo();
    assert_eq!(game.outcome(), None);
    play(&mut game, "g8f6");
}

#[test]
fn stalemate_is_a_draw() {
    let mut game = game("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1");
    play(&mut game, "f1f7");
    assert_eq!(game.termination(), Some(Termination::Stalemate));
    assert_eq!(game.outcome(), Some(Outcome::Draw));
}

#[test]
fn dead_position_after_a_capture_ends_the_game() {
    let mut game = game("8/8/4k3/2n5/8/3KB3/8/8 w - - 0 1");
    assert_eq!(game.outcome(), None, "bishop against knight is not dead");
    play(&mut game, "e3c5");
    assert_eq!(game.termination(), Some(Termination::DeadPosition));
    assert_eq!(game.outcome(), Some(Outcome::Draw));
}

#[test]
fn only_provably_dead_material_is_reported() {
    for (dead, fen) in [
        (true, "4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
        (true, "4k3/8/8/8/8/8/8/4KN2 w - - 0 1"),
        (true, "4kn2/8/8/8/8/8/8/4K3 w - - 0 1"),
        (true, "4k3/8/8/8/8/8/8/4KB2 w - - 0 1"),
        // Bishops confined to one square color, whoever owns them.
        (true, "2b1k3/8/8/8/8/8/8/4KB2 w - - 0 1"),
        (true, "2b1k3/8/8/8/8/8/6B1/4KB2 w - - 0 1"),
        // Mate is possible in all of these, even if it cannot be forced.
        (false, "4kb2/8/8/8/8/8/8/4KB2 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/8/2B1KB2 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/8/3NKN2 w - - 0 1"),
        (false, "4kn2/8/8/8/8/8/8/4KN2 w - - 0 1"),
        (false, "4kn2/8/8/8/8/8/8/4KB2 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/8/3BKN2 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/P7/4K3 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"),
        (false, "4k3/8/8/8/8/8/8/Q3K3 w - - 0 1"),
        (false, common::START),
        // Actually dead, but beyond the detector: a locked pawn chain.
        (false, "4k3/8/8/p1p1p1p1/P1P1P1P1/8/8/4K3 w - - 0 1"),
    ] {
        assert_eq!(position(fen).has_dead_material(), dead, "{fen}");
    }
}

/// Proves the "mate is possible" half of the table above with real mates.
#[test]
fn insufficient_forcing_material_can_still_mate() {
    for fen in [
        "kb6/8/1K6/3B4/8/8/8/8 b - - 0 1",
        "kn6/2N5/1K6/8/8/8/8/8 b - - 0 1",
        "k7/nBK5/8/8/8/8/8/8 b - - 0 1",
        "k7/8/KNN5/8/8/8/8/8 b - - 0 1",
    ] {
        let position = position(fen);
        assert!(!position.has_dead_material(), "{fen}");
        assert!(position.is_checkmate(), "{fen}");
    }
}

#[test]
fn threefold_repetition_must_be_claimed() {
    let mut game = Game::new();
    play(&mut game, KNIGHT_CYCLE);
    assert_eq!(game.repetition_count(), 2);
    assert!(!game.can_claim_draw(DrawClaim::ThreefoldRepetition));
    assert_eq!(
        game.claim_draw(DrawClaim::ThreefoldRepetition),
        Err(ClaimError::NotClaimable(DrawClaim::ThreefoldRepetition))
    );
    play(&mut game, KNIGHT_CYCLE);
    assert_eq!(game.repetition_count(), 3);
    assert_eq!(game.outcome(), None, "a claimable draw is not automatic");
    assert!(game.can_claim_draw(DrawClaim::ThreefoldRepetition));
    assert!(!game.can_claim_draw(DrawClaim::FiftyMoveRule));
    game.claim_draw(DrawClaim::ThreefoldRepetition).unwrap();
    assert_eq!(game.termination(), Some(Termination::ThreefoldRepetition));
    assert_eq!(game.outcome(), Some(Outcome::Draw));
}

#[test]
fn threefold_repetition_can_be_claimed_with_an_intended_move() {
    let mut game = Game::new();
    play(&mut game, KNIGHT_CYCLE);
    play(&mut game, "g1f3 g8f6 f3g1");
    let before = game.position().clone();
    let completing = before.parse_uci("f6g8").unwrap();
    let other = before.parse_uci("a7a6").unwrap();
    let claim = DrawClaim::ThreefoldRepetition;
    assert!(!game.can_claim_draw(claim));
    assert!(game.can_claim_draw_with(claim, completing));
    assert!(!game.can_claim_draw_with(claim, other));
    assert_eq!(
        game.claim_draw_with(claim, other),
        Err(ClaimError::NotClaimable(claim))
    );
    let illegal = Position::startpos().parse_uci("e2e4").unwrap();
    assert!(!game.can_claim_draw_with(claim, illegal));
    assert_eq!(
        game.claim_draw_with(claim, illegal),
        Err(ClaimError::IllegalMove)
    );
    assert_eq!(game.outcome(), None);
    game.claim_draw_with(claim, completing).unwrap();
    assert_eq!(game.termination(), Some(Termination::ThreefoldRepetition));
    // The intended move is not played.
    assert_eq!(*game.position(), before);
    assert_eq!(game.moves().count(), 7);
}

#[test]
fn fivefold_repetition_is_automatic() {
    let mut game = Game::new();
    for _ in 0..3 {
        play(&mut game, KNIGHT_CYCLE);
    }
    assert_eq!(game.repetition_count(), 4);
    play(&mut game, "g1f3 g8f6 f3g1");
    assert_eq!(game.outcome(), None);
    play(&mut game, "f6g8");
    assert_eq!(game.repetition_count(), 5);
    assert_eq!(game.termination(), Some(Termination::FivefoldRepetition));
}

#[test]
fn repetitions_need_not_be_consecutive() {
    let mut game = Game::new();
    play(&mut game, "g1f3 g8f6 f3g1 f6g8 b1c3 b8c6 c3b1 c6b8");
    assert_eq!(game.repetition_count(), 3);
}

#[test]
fn legal_en_passant_makes_the_first_occurrence_different() {
    let cycle = "e8d8 e1d1 d8e8 d1e1";
    let mut capturable = game("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
    play(&mut capturable, "e2e4");
    play(&mut capturable, cycle);
    assert_eq!(capturable.repetition_count(), 1);
    play(&mut capturable, cycle);
    assert_eq!(capturable.repetition_count(), 2);

    let mut unusable = game("4k3/8/8/8/2p5/8/4P3/4K3 w - - 0 1");
    play(&mut unusable, "e2e4");
    assert!(unusable.position().en_passant_target().is_some());
    play(&mut unusable, cycle);
    assert_eq!(unusable.repetition_count(), 2);
}

#[test]
fn lost_castling_rights_make_positions_different() {
    let cycle = "a1b1 e8d8 b1a1 d8e8";
    let mut game = game("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1");
    play(&mut game, cycle);
    assert_eq!(game.repetition_count(), 1);
    play(&mut game, cycle);
    assert_eq!(game.repetition_count(), 2);
}

#[test]
fn fifty_move_rule_must_be_claimed() {
    let claim = DrawClaim::FiftyMoveRule;
    let mut game = game("4k3/8/8/8/8/8/4P3/R3K3 w - - 98 80");
    let rook = game.position().parse_uci("a1a2").unwrap();
    assert!(
        !game.can_claim_draw_with(claim, rook),
        "only 99 plies would follow"
    );
    play(&mut game, "a1a2");
    let king = game.position().parse_uci("e8d8").unwrap();
    assert!(!game.can_claim_draw(claim));
    assert!(game.can_claim_draw_with(claim, king));
    play(&mut game, "e8d8");
    assert_eq!(game.outcome(), None, "a claimable draw is not automatic");
    assert!(game.can_claim_draw(claim));
    let pawn = game.position().parse_uci("e2e4").unwrap();
    assert!(
        !game.can_claim_draw_with(claim, pawn),
        "a pawn move resets the count"
    );
    game.claim_draw(claim).unwrap();
    assert_eq!(game.termination(), Some(Termination::FiftyMoveRule));
}

#[test]
fn seventy_five_move_rule_is_automatic() {
    let mut game = game("4k3/8/8/8/8/8/8/R3K3 w - - 148 100");
    play(&mut game, "a1a2");
    assert_eq!(game.outcome(), None);
    play(&mut game, "e8d8");
    assert_eq!(game.termination(), Some(Termination::SeventyFiveMoveRule));
    assert_eq!(game.outcome(), Some(Outcome::Draw));
}

#[test]
fn checkmate_takes_precedence_over_the_seventy_five_move_rule() {
    let mut game = game("7k/8/5KQ1/8/8/8/8/8 w - - 149 100");
    play(&mut game, "g6g7");
    assert_eq!(
        game.termination(),
        Some(Termination::Checkmate {
            winner: Color::White
        })
    );
}

#[test]
fn games_may_start_from_a_finished_position() {
    for (fen, termination) in [
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", Termination::Stalemate),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", Termination::DeadPosition),
        (
            "4k3/8/8/8/8/8/8/R3K3 w - - 150 1",
            Termination::SeventyFiveMoveRule,
        ),
    ] {
        assert_eq!(game(fen).termination(), Some(termination), "{fen}");
    }
}

#[test]
fn undo_withdraws_a_claim_together_with_the_last_move() {
    let mut game = Game::new();
    play(&mut game, KNIGHT_CYCLE);
    play(&mut game, KNIGHT_CYCLE);
    game.claim_draw(DrawClaim::ThreefoldRepetition).unwrap();
    assert_eq!(game.undo().unwrap().to_string(), "f6g8");
    assert_eq!(game.outcome(), None);
    assert_eq!(game.moves().count(), 7);
}

#[test]
fn undo_without_moves_still_withdraws_a_claim() {
    let mut game = game("4k3/8/8/8/8/8/8/R3K3 w - - 100 90");
    game.claim_draw(DrawClaim::FiftyMoveRule).unwrap();
    assert_eq!(game.undo(), None);
    assert_eq!(game.outcome(), None);
    // An automatic termination is a fact about the position and remains.
    let mut finished = self::game("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    assert_eq!(finished.undo(), None);
    assert_eq!(finished.termination(), Some(Termination::DeadPosition));
}

#[test]
fn repetition_tracking_follows_undo() {
    let mut game = Game::new();
    play(&mut game, KNIGHT_CYCLE);
    assert_eq!(game.repetition_count(), 2);
    game.undo();
    play(&mut game, "a7a6");
    assert_eq!(game.repetition_count(), 1);
}
