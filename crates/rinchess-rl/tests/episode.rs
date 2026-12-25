//! When episodes start and end, and who is rewarded.

use rinchess_core::{Color, DrawClaim, Game, Outcome, Position};
use rinchess_rl::encode::{Perspective, candidates};
use rinchess_rl::episode::{
    ActError, DrawPolicy, EndReason, Episode, EpisodeAction, EpisodeRules, EpisodeStart,
    StartError, Status, Transition, reward,
};

const AUTO: EpisodeRules = EpisodeRules {
    draw_policy: DrawPolicy::AutoClaim,
    max_plies: None,
};
const EXPLICIT: EpisodeRules = EpisodeRules {
    draw_policy: DrawPolicy::ExplicitClaim,
    max_plies: None,
};
const KNIGHTS: &str = "g1f3 g8f6 f3g1 f6g8";

fn with_limit(rules: EpisodeRules, limit: u32) -> EpisodeRules {
    EpisodeRules {
        max_plies: Some(limit),
        ..rules
    }
}

fn episode(fen: Option<&str>, prefix: &str, rules: EpisodeRules) -> Episode {
    Episode::new(&EpisodeStart::parse(fen, prefix).unwrap(), rules).unwrap()
}

fn play(episode: &mut Episode, moves: &str) -> Transition {
    let mut last = None;
    for text in moves.split_whitespace() {
        let mv = episode.game().position().parse_uci(text).unwrap();
        last = Some(episode.act(EpisodeAction::Play(mv)).unwrap());
    }
    last.unwrap()
}

fn actions(episode: &Episode) -> Vec<String> {
    let policy = episode.rules().draw_policy;
    candidates(episode.game(), policy, Perspective::Actor)
        .iter()
        .map(|candidate| candidate.action.to_string())
        .collect()
}

#[test]
fn fools_mate_rewards_the_player_who_mates() {
    let mut game = episode(None, "", AUTO);
    let before = play(&mut game, "f2f3 e7e5 g2g4");
    assert_eq!((before.reward, before.status), (0.0, Status::Active));
    let mate = play(&mut game, "d8h4");
    assert_eq!(
        mate,
        Transition {
            actor: Color::Black,
            reward: 1.0,
            status: Status::Terminated(EndReason::Checkmate),
        }
    );
    assert!(actions(&game).is_empty());
    // There is no second, losing action.
    let mv = Position::startpos().parse_uci("e2e4").unwrap();
    assert_eq!(
        game.act(EpisodeAction::Play(mv)),
        Err(ActError::Ended(EndReason::Checkmate))
    );
}

#[test]
fn mate_on_the_last_allowed_ply_is_a_win_and_not_a_cutoff() {
    let mut game = episode(None, "", with_limit(AUTO, 4));
    let mate = play(&mut game, "f2f3 e7e5 g2g4 d8h4");
    assert_eq!(mate.reward, 1.0);
    assert_eq!(mate.status, Status::Terminated(EndReason::Checkmate));
}

#[test]
fn a_cutoff_is_no_result_and_keeps_the_next_state() {
    let mut game = episode(None, "", with_limit(AUTO, 1));
    let cutoff = play(&mut game, "e2e4");
    assert_eq!(
        cutoff,
        Transition {
            actor: Color::White,
            reward: 0.0,
            status: Status::Truncated,
        }
    );
    assert_eq!(game.game().outcome(), None);
    assert_eq!(game.game().position().side_to_move(), Color::Black);
    // The state after the move can be evaluated with its legal actions.
    assert_eq!(actions(&game).len(), 20);
    let mv = game.game().position().parse_uci("e7e5").unwrap();
    assert_eq!(
        game.act(EpisodeAction::Play(mv)),
        Err(ActError::Ended(EndReason::MaxPlies))
    );
}

#[test]
fn a_claim_takes_precedence_over_the_limit_as_in_the_arena() {
    let cycles = format!("{KNIGHTS} {KNIGHTS}");
    let mut game = episode(None, "", with_limit(AUTO, 8));
    let last = play(&mut game, &cycles);
    assert_eq!(
        last.status,
        Status::Terminated(EndReason::ThreefoldRepetition)
    );
    assert_eq!(
        (last.reward, game.game().outcome()),
        (0.0, Some(Outcome::Draw))
    );
    // Nothing is claimed automatically here, so the limit applies.
    let mut game = episode(None, "", with_limit(EXPLICIT, 8));
    assert_eq!(play(&mut game, &cycles).status, Status::Truncated);
}

#[test]
fn intended_claims_are_not_anticipated_by_automatic_claims() {
    // The next move f6g8 would repeat the initial position a third time.
    let moves = format!("{KNIGHTS} g1f3 g8f6 f3g1");
    let mut automatic = episode(None, "", AUTO);
    assert_eq!(play(&mut automatic, &moves).status, Status::Active);
    assert!(
        actions(&automatic)
            .iter()
            .all(|text| !text.contains("claim"))
    );
    let mv = automatic.game().position().parse_uci("f6g8").unwrap();
    let claim = EpisodeAction::ClaimWith(DrawClaim::ThreefoldRepetition, mv);
    assert_eq!(automatic.act(claim), Err(ActError::ClaimsAreAutomatic));

    let mut explicit = episode(None, "", EXPLICIT);
    play(&mut explicit, &moves);
    let list = actions(&explicit);
    assert!(
        list.contains(&"f6g8".to_owned()),
        "the move stays available"
    );
    assert_eq!(
        list.iter()
            .filter(|text| text.contains("claim"))
            .collect::<Vec<_>>(),
        ["claim:threefold-repetition:f6g8"]
    );
    let plies = explicit.game().moves().len();
    let end = explicit.act(claim).unwrap();
    assert_eq!(end.actor, Color::Black);
    assert_eq!(end.reward, 0.0);
    assert_eq!(
        end.status,
        Status::Terminated(EndReason::ThreefoldRepetition)
    );
    assert_eq!(explicit.game().moves().len(), plies, "it was not played");
    assert!(actions(&explicit).is_empty());
}

#[test]
fn claims_are_a_choice_next_to_a_winning_move() {
    // White can mate with a1a8 although the fifty-move rule could be claimed.
    let fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80";
    let mut game = episode(Some(fen), "", EXPLICIT);
    let list = actions(&game);
    for expected in [
        "a1a8",
        "claim:fifty-move-rule",
        "claim:fifty-move-rule:a1a8",
    ] {
        assert!(list.contains(&expected.to_owned()), "{expected}");
    }
    assert_eq!(play(&mut game.clone(), "a1a8").reward, 1.0);
    let draw = game
        .act(EpisodeAction::Claim(DrawClaim::FiftyMoveRule))
        .unwrap();
    assert_eq!(draw.reward, 0.0);
    assert_eq!(draw.status, Status::Terminated(EndReason::FiftyMoveRule));
    // The same position is already drawn if claims are automatic.
    let start = EpisodeStart::parse(Some(fen), "").unwrap();
    assert_eq!(
        Episode::new(&start, AUTO).unwrap_err(),
        StartError::Terminal(EndReason::FiftyMoveRule)
    );
}

#[test]
fn unjustified_claims_are_rejected_without_consequences() {
    let mut game = episode(None, "", EXPLICIT);
    let claim = EpisodeAction::Claim(DrawClaim::ThreefoldRepetition);
    assert!(matches!(game.act(claim), Err(ActError::Claim(_))));
    assert_eq!((game.plies(), game.status()), (0, Status::Active));
}

#[test]
fn explicit_episodes_still_end_by_automatic_rules() {
    let mut game = episode(None, "", EXPLICIT);
    let last = play(&mut game, &[KNIGHTS; 4].join(" "));
    assert_eq!(
        last.status,
        Status::Terminated(EndReason::FivefoldRepetition)
    );
    let mut game = episode(Some("4k3/8/8/8/8/8/8/R3K3 w - - 148 120"), "", EXPLICIT);
    assert_eq!(play(&mut game, "a1a2").status, Status::Active);
    let last = play(&mut game, "e8e7");
    assert_eq!(
        last.status,
        Status::Terminated(EndReason::SeventyFiveMoveRule)
    );
    assert_eq!(last.reward, 0.0);
}

#[test]
fn mate_takes_precedence_over_the_seventy_five_move_rule() {
    let fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 149 120";
    let last = play(&mut episode(Some(fen), "", EXPLICIT), "a1a8");
    assert_eq!(last.status, Status::Terminated(EndReason::Checkmate));
    assert_eq!(last.reward, 1.0);
}

#[test]
fn stalemate_and_dead_positions_are_draws() {
    let stalemate = play(
        &mut episode(Some("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1"), "", AUTO),
        "f1f7",
    );
    assert_eq!(stalemate.status, Status::Terminated(EndReason::Stalemate));
    let dead = play(
        &mut episode(Some("8/8/8/3k4/8/8/3r4/4K3 w - - 0 1"), "", AUTO),
        "e1d2",
    );
    assert_eq!(dead.status, Status::Terminated(EndReason::DeadPosition));
    assert_eq!((stalemate.reward, dead.reward), (0.0, 0.0));
}

#[test]
fn only_real_history_allows_claims() {
    let prefix = format!("{KNIGHTS} {KNIGHTS}");
    let replayed = episode(None, &prefix, EXPLICIT);
    assert_eq!(replayed.game().repetition_count(), 3);
    assert!(actions(&replayed).contains(&"claim:threefold-repetition".to_owned()));

    let fen = replayed.game().position().to_fen();
    let fresh = episode(Some(&fen), "", EXPLICIT);
    assert_eq!(fresh.game().position(), replayed.game().position());
    assert_eq!(fresh.game().repetition_count(), 1);
    assert_eq!(actions(&fresh).len(), 20);
    assert_eq!(fresh.frames().len(), 1);
    assert_eq!(replayed.frames().len(), 8);
}

#[test]
fn moves_before_the_start_do_not_count_as_plies() {
    let mut prefix = Game::new();
    // Ninety plies without a claimable draw.
    let mut state = 1_u64;
    while prefix.moves().len() < 90 {
        let moves = prefix.position().legal_moves();
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        prefix
            .play(moves[(state >> 33) as usize % moves.len()])
            .unwrap();
        if prefix.termination().is_some() || prefix.repetition_count() > 2 {
            prefix = Game::new();
        }
    }
    let moves: Vec<String> = prefix.moves().map(|mv| mv.to_string()).collect();
    let mut game = episode(None, &moves.join(" "), with_limit(AUTO, 2));
    assert_eq!((game.plies(), game.prefix_plies()), (0, 90));
    assert_eq!(game.status(), Status::Active);
    for (plies, expected) in [(1, Status::Active), (2, Status::Truncated)] {
        let mv = game.game().position().legal_moves()[0];
        assert_eq!(game.act(EpisodeAction::Play(mv)).unwrap().status, expected);
        assert_eq!(game.plies(), plies);
    }
}

#[test]
fn terminal_starts_need_permission() {
    let start = EpisodeStart::parse(None, "f2f3 e7e5 g2g4 d8h4").unwrap();
    assert_eq!(
        Episode::new(&start, AUTO).unwrap_err(),
        StartError::Terminal(EndReason::Checkmate)
    );
    let ended = Episode::new_unchecked(&start, AUTO).unwrap();
    assert_eq!(ended.status(), Status::Terminated(EndReason::Checkmate));
    assert!(actions(&ended).is_empty());
}

#[test]
fn invalid_starts_are_explained() {
    let error = EpisodeStart::parse(None, "e2e4 e2e4").unwrap_err();
    assert!(matches!(error, StartError::Move { ply: 1, .. }), "{error}");
    assert!(matches!(
        EpisodeStart::parse(Some("not a position"), ""),
        Err(StartError::Position(_))
    ));
    let after_the_end = EpisodeStart::parse(None, "f2f3 e7e5 g2g4 d8h4 a2a3");
    assert!(matches!(
        after_the_end,
        Err(StartError::Move { ply: 4, .. })
    ));
}

#[test]
fn rewards_belong_to_players() {
    let win = Some(Outcome::Win(Color::White));
    assert_eq!(reward(win, Color::White), 1.0);
    assert_eq!(reward(win, Color::Black), -1.0);
    assert_eq!(reward(Some(Outcome::Draw), Color::White), 0.0);
    assert_eq!(reward(None, Color::White), 0.0);
}
