//! Single games between scripted agents: every way a game can end.

mod common;

use common::{Scripted, Step, experiment};
use rinchess_arena::agent::FailureKind;
use rinchess_arena::config::{ExperimentConfig, LimitConfig};
use rinchess_arena::controller::{GameSetup, Played, play};
use rinchess_arena::openings::Opening;
use rinchess_arena::record::{EndReason, GameRecord, GameResult};
use rinchess_arena::schedule::ScheduledGame;
use rinchess_core::{DrawClaim, Move, MoveKind, Square};
use rinchess_search::SearchControl;

const DEPTH: LimitConfig = LimitConfig::Depth { depth: 1 };

fn config(tournament: &str) -> ExperimentConfig {
    experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = 1\n{tournament}\n\
         [limits]\ntype = \"depth\"\ndepth = 1\n[timing]\nmargin_ms = 10\n\
         [[engines]]\nname = \"W\"\ntype = \"random\"\n\
         [[engines]]\nname = \"B\"\ntype = \"random\"\n"
    ))
    .config
}

struct Setting {
    fen: Option<&'static str>,
    moves: &'static str,
    config: ExperimentConfig,
    limits: [LimitConfig; 2],
}

impl Default for Setting {
    fn default() -> Self {
        Self {
            fen: None,
            moves: "",
            config: config(""),
            limits: [DEPTH; 2],
        }
    }
}

impl Setting {
    fn fen(fen: &'static str) -> Self {
        Self {
            fen: Some(fen),
            ..Self::default()
        }
    }

    fn try_play(&self, mut white: Scripted, mut black: Scripted) -> Played {
        let opening = Opening {
            id: "o".to_owned(),
            name: "O".to_owned(),
            category: None,
            fen: self.fen.map(str::to_owned),
            moves: self.moves.to_owned(),
        };
        let game = ScheduledGame {
            id: "p000001a".to_owned(),
            pair_id: Some("p000001".to_owned()),
            round: 1,
            opening_id: "o".to_owned(),
            white: "W".to_owned(),
            black: "B".to_owned(),
            white_seed: 1,
            black_seed: 2,
        };
        let setup = GameSetup {
            experiment_id: "test",
            game: &game,
            opening: &opening,
            config: &self.config,
            limits: self.limits,
            fingerprints: ["w", "b"],
        };
        play(&setup, &mut white, &mut black, &SearchControl::new())
    }

    /// Plays a game and verifies that its record can be replayed.
    fn play(&self, white: Scripted, black: Scripted) -> GameRecord {
        match self.try_play(white, black) {
            Played::Finished { record, .. } => {
                record
                    .replay()
                    .unwrap_or_else(|error| panic!("{error}: {record:#?}"));
                *record
            }
            other => panic!("{other:?}"),
        }
    }
}

fn white(steps: &[Step]) -> Scripted {
    Scripted::new("W", steps)
}

fn black(steps: &[Step]) -> Scripted {
    Scripted::new("B", steps)
}

fn ending(record: &GameRecord) -> (GameResult, EndReason) {
    (record.result, record.reason)
}

#[test]
fn checkmate_wins_for_either_color() {
    let record = Setting::default().play(
        Scripted::moves("W", "f2f3 g2g4"),
        Scripted::moves("B", "e7e5 d8h4"),
    );
    assert_eq!(
        ending(&record),
        (GameResult::BlackWins, EndReason::Checkmate)
    );
    assert_eq!((record.plies, record.elapsed_us.len()), (4, 4));
    let record = Setting::fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
        .play(Scripted::moves("W", "a1a8"), black(&[]));
    assert_eq!(
        ending(&record),
        (GameResult::WhiteWins, EndReason::Checkmate)
    );
}

#[test]
fn stalemate_and_dead_positions_are_draws() {
    let record = Setting::fen("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1")
        .play(Scripted::moves("W", "f1f7"), black(&[]));
    assert_eq!(ending(&record), (GameResult::Draw, EndReason::Stalemate));
    let record = Setting::fen("7k/8/8/8/8/8/6p1/6K1 w - - 0 1")
        .play(Scripted::moves("W", "g1g2"), black(&[]));
    assert_eq!(ending(&record), (GameResult::Draw, EndReason::DeadPosition));
}

#[test]
fn special_moves_are_recorded_and_replayed() {
    // Castling on both sides, en passant, and an underpromotion.
    let record = Setting::fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").play(
        white(&[Step::Play("e1g1"), Step::Resign]),
        Scripted::moves("B", "e8c8"),
    );
    assert_eq!(record.moves, "e1g1 e8c8");
    let record = Setting::fen("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1").play(
        white(&[Step::Play("e5d6"), Step::Resign]),
        Scripted::moves("B", "d7d5 e8d8"),
    );
    assert_eq!(record.moves, "d7d5 e5d6 e8d8");
    let record = Setting::fen("8/5P1k/8/8/8/8/P7/4K3 w - - 0 1")
        .play(white(&[Step::Play("f7f8n")]), black(&[Step::Resign]));
    assert_eq!(
        ending(&record),
        (GameResult::WhiteWins, EndReason::Resignation)
    );
}

const KNIGHTS_WHITE: &str = "g1f3 f3g1 g1f3 f3g1 g1f3 f3g1 g1f3 f3g1 g1f3 f3g1";
const KNIGHTS_BLACK: &str = "g8f6 f6g8 g8f6 f6g8 g8f6 f6g8 g8f6 f6g8 g8f6 f6g8";

#[test]
fn draws_are_claimed_automatically_at_the_first_opportunity() {
    let record = Setting::default().play(
        Scripted::moves("W", KNIGHTS_WHITE),
        Scripted::moves("B", KNIGHTS_BLACK),
    );
    assert_eq!(
        ending(&record),
        (GameResult::Draw, EndReason::ThreefoldRepetition)
    );
    assert_eq!(
        record.plies, 8,
        "the third occurrence of the initial position"
    );
    assert_eq!(record.claim.unwrap().by, "arena");
}

#[test]
fn opening_moves_count_for_repetitions() {
    let setting = Setting {
        moves: "g1f3 g8f6 f3g1 f6g8",
        ..Setting::default()
    };
    let record = setting.play(
        Scripted::moves("W", KNIGHTS_WHITE),
        Scripted::moves("B", KNIGHTS_BLACK),
    );
    assert_eq!(
        (record.plies, record.reason),
        (4, EndReason::ThreefoldRepetition)
    );
}

#[test]
fn the_fifty_move_rule_is_claimed_automatically() {
    let record = Setting::fen("4k3/8/8/8/8/8/8/R3K3 w - - 98 80")
        .play(Scripted::moves("W", "a1b1"), Scripted::moves("B", "e8d8"));
    assert_eq!(
        ending(&record),
        (GameResult::Draw, EndReason::FiftyMoveRule)
    );
    assert_eq!(record.plies, 2);
}

fn strict() -> Setting {
    Setting {
        config: config("draw_policy = \"strict\""),
        ..Setting::default()
    }
}

#[test]
fn without_claims_strict_games_continue_to_the_automatic_draws() {
    let record = strict().play(
        Scripted::moves("W", KNIGHTS_WHITE),
        Scripted::moves("B", KNIGHTS_BLACK),
    );
    assert_eq!(
        ending(&record),
        (GameResult::Draw, EndReason::FivefoldRepetition)
    );
    assert_eq!((record.plies, record.claim), (16, None));
    let setting = Setting {
        fen: Some("4k3/8/8/8/8/8/8/R3K3 w - - 148 90"),
        ..strict()
    };
    let record = setting.play(Scripted::moves("W", "a1b1"), Scripted::moves("B", "e8d8"));
    assert_eq!(record.reason, EndReason::SeventyFiveMoveRule);
}

#[test]
fn agents_claim_draws_themselves_under_the_strict_policy() {
    let mut steps: Vec<Step> = KNIGHTS_WHITE
        .split_whitespace()
        .take(4)
        .map(Step::Play)
        .collect();
    steps.push(Step::Claim(DrawClaim::ThreefoldRepetition));
    let record = strict().play(white(&steps), Scripted::moves("B", KNIGHTS_BLACK));
    assert_eq!(
        ending(&record),
        (GameResult::Draw, EndReason::ThreefoldRepetition)
    );
    assert_eq!(
        (record.plies, record.elapsed_us.len()),
        (8, 9),
        "the claim takes time as well"
    );
    assert_eq!(record.claim.unwrap().by, "white");
}

#[test]
fn claims_with_an_intended_move_do_not_play_it() {
    let mut steps: Vec<Step> = KNIGHTS_BLACK
        .split_whitespace()
        .take(3)
        .map(Step::Play)
        .collect();
    steps.push(Step::ClaimWith(DrawClaim::ThreefoldRepetition, "f6g8"));
    let record = strict().play(Scripted::moves("W", KNIGHTS_WHITE), black(&steps));
    assert_eq!(
        ending(&record),
        (GameResult::Draw, EndReason::ThreefoldRepetition)
    );
    let claim = record.claim.unwrap();
    assert_eq!((record.plies, claim.by.as_str()), (7, "black"));
    assert_eq!(claim.intended_move.as_deref(), Some("f6g8"));
}

#[test]
fn automatic_claims_turn_declared_moves_into_moves() {
    let mut steps: Vec<Step> = KNIGHTS_BLACK
        .split_whitespace()
        .take(3)
        .map(Step::Play)
        .collect();
    steps.push(Step::ClaimWith(DrawClaim::ThreefoldRepetition, "f6g8"));
    let record = Setting::default().play(Scripted::moves("W", KNIGHTS_WHITE), black(&steps));
    // Exactly what a UCI engine playing the same move would get.
    assert_eq!(
        (record.plies, record.reason),
        (8, EndReason::ThreefoldRepetition)
    );
    assert_eq!(record.claim.unwrap().by, "arena");
}

#[test]
fn unjustified_claims_and_illegal_moves_lose() {
    let illegal = Move::new(Square::E2, Square::E5, MoveKind::Quiet);
    for step in [
        Step::Raw(illegal),
        Step::Claim(DrawClaim::FiftyMoveRule),
        Step::Fail(FailureKind::IllegalMove),
    ] {
        let record = Setting::default().play(white(&[step]), black(&[]));
        assert_eq!(
            ending(&record),
            (GameResult::BlackWins, EndReason::IllegalMove)
        );
        assert_eq!(record.failure.unwrap().side, "white");
    }
}

#[test]
fn engine_failures_are_told_apart() {
    for (kind, reason) in [
        (FailureKind::Crash, EndReason::EngineCrash),
        (FailureKind::Protocol, EndReason::ProtocolFailure),
        (FailureKind::Unresponsive, EndReason::Unresponsive),
        (FailureKind::SearchTimeout, EndReason::SearchTimeout),
    ] {
        let record = Setting::default().play(white(&[]), black(&[Step::Fail(kind)]));
        assert_eq!(ending(&record), (GameResult::WhiteWins, reason));
        assert_eq!(record.failure.unwrap().kind, Some(kind));
    }
}

#[test]
fn faults_of_the_arena_make_games_void() {
    let played =
        Setting::default().try_play(white(&[Step::Fail(FailureKind::Internal)]), black(&[]));
    assert!(matches!(played, Played::Void { .. }), "{played:?}");
    let played =
        Setting::default().try_play(white(&[Step::Fail(FailureKind::Cancelled)]), black(&[]));
    assert!(matches!(played, Played::Cancelled), "{played:?}");
}

#[test]
fn long_games_are_cut_off_without_being_drawn() {
    let setting = Setting {
        config: config("max_plies = 5"),
        moves: "e2e4 e7e5",
        ..Setting::default()
    };
    let record = setting.play(white(&[]), black(&[]));
    assert_eq!(
        ending(&record),
        (GameResult::Unfinished, EndReason::MaxPlies)
    );
    assert_eq!(record.plies, 5, "opening moves do not count");
}

#[test]
fn exceeding_the_move_time_forfeits() {
    let limits = [LimitConfig::Movetime { movetime_ms: 20 }; 2];
    let setting = Setting {
        limits,
        ..Setting::default()
    };
    // Even a move that would give mate comes too late.
    let record = Setting {
        fen: Some("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"),
        ..setting
    }
    .play(white(&[Step::Slow(60, "a1a8")]), black(&[]));
    assert_eq!(
        ending(&record),
        (GameResult::BlackWins, EndReason::TimeForfeit)
    );
    assert_eq!((record.plies, record.elapsed_us.len()), (0, 1));
    assert!(record.elapsed_us[0] >= 60_000);
}

#[test]
fn a_bare_king_cannot_win_on_time() {
    let limits = [LimitConfig::Movetime { movetime_ms: 20 }; 2];
    let setting = Setting {
        limits,
        fen: Some("6k1/8/8/8/8/8/8/R5K1 w - - 0 1"),
        ..Setting::default()
    };
    let record = setting.play(white(&[Step::Slow(60, "a1a2")]), black(&[]));
    assert_eq!(ending(&record), (GameResult::Draw, EndReason::TimeForfeit));
}

#[test]
fn clocks_run_independently_and_earn_increments() {
    let limits = [LimitConfig::Clock {
        initial_time_ms: 2_000,
        increment_ms: 1_000,
    }; 2];
    let setting = Setting {
        limits,
        config: config("max_plies = 2"),
        ..Setting::default()
    };
    let record = setting.play(white(&[Step::Slow(300, "e2e4")]), black(&[]));
    let (white, black) = (
        record.white.remaining_ms.unwrap(),
        record.black.remaining_ms.unwrap(),
    );
    assert!((2_000..=2_700).contains(&white), "{white}");
    assert!((2_800..=3_000).contains(&black), "{black}");
}

#[test]
fn unavailable_information_stays_unavailable() {
    let record = Setting {
        config: config("max_plies = 2"),
        ..Setting::default()
    }
    .play(white(&[]), black(&[]));
    assert_eq!(
        (
            record.white.totals.node_reports,
            record.white.totals.depth_reports
        ),
        (0, 0)
    );
    let json = serde_json::to_string(&record.analysis.unwrap().decisions[0]).unwrap();
    assert!(!json.contains("nodes") && !json.contains("cp"), "{json}");
}

#[test]
fn replay_detects_manipulated_records() {
    let record = Setting::default().play(
        Scripted::moves("W", "f2f3 g2g4"),
        Scripted::moves("B", "e7e5 d8h4"),
    );
    let changes: [fn(&mut GameRecord); 5] = [
        |r| r.result = GameResult::WhiteWins,
        |r| r.reason = EndReason::Stalemate,
        |r| r.moves = r.moves.replace("d8h4", "d8g5"),
        |r| r.plies = 3,
        |r| r.moves = r.moves.replace("f2f3", "f2f5"),
    ];
    for change in changes {
        let mut changed = record.clone();
        change(&mut changed);
        assert!(changed.replay().is_err(), "{changed:?}");
    }
}
