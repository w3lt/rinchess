//! The UCI client against an engine that misbehaves in every way.

mod common;

use common::{MOCK, TempDir, experiment, play};
use rinchess_arena::agent::{
    Action, Agent, Budget, EvaluationValue, FailureKind, GameContext, MoveLimits,
};
use rinchess_arena::agent::{AgentDecision, AgentError};
use rinchess_arena::agents::uci::UciAgent;
use rinchess_arena::config::{Experiment, ProcessConfig, UciConfig};
use rinchess_arena::record::{EndClass, EndReason, GameResult};
use rinchess_core::{Color, Game};
use rinchess_search::SearchControl;
use std::process::Command;
use std::time::{Duration, Instant};

/// Short enough for tests, long enough for a loaded machine.
const TIMEOUTS: ProcessConfig = ProcessConfig {
    startup_timeout_ms: 3_000,
    ready_timeout_ms: 3_000,
    search_timeout_ms: 1_000,
    watchdog_grace_ms: 500,
    stop_timeout_ms: 300,
};

fn config(behavior: &str, options: &str) -> UciConfig {
    toml::from_str(&format!(
        "name = \"Mock\"\ncommand = \"{MOCK}\"\nargs = [\"{behavior}\"]\n{options}"
    ))
    .unwrap()
}

fn start(behavior: &str) -> Result<UciAgent, AgentError> {
    UciAgent::start(&config(behavior, ""), TIMEOUTS, SearchControl::new())
}

/// Lets an engine search three times, since the mock behaves well twice.
fn third_search(behavior: &str) -> (Result<AgentDecision, AgentError>, UciAgent) {
    let mut agent = start(behavior).unwrap();
    let context = GameContext {
        game_id: "g",
        color: Color::White,
        seed: 0,
        initial_fen: None,
    };
    agent.new_game(&context).unwrap();
    let watchdog = Duration::from_millis(TIMEOUTS.search_timeout_ms);
    let limits = MoveLimits {
        budget: Budget::Depth(1),
        watchdog,
    };
    for _ in 0..2 {
        agent.decide(&Game::new(), &limits).unwrap();
    }
    (agent.decide(&Game::new(), &limits), agent)
}

fn failure(behavior: &str) -> AgentError {
    let begin = Instant::now();
    let error = third_search(behavior).0.unwrap_err();
    assert!(
        begin.elapsed() < Duration::from_secs(10),
        "{behavior} took too long"
    );
    error
}

#[test]
fn the_handshake_identifies_and_configures() {
    let options = "options = { hash = 32, Style = \"Risky\" }\n\
                   optional_options = { SyzygyPath = \"/x\", Threads = 5 }";
    let agent = UciAgent::start(&config("", options), TIMEOUTS, SearchControl::new()).unwrap();
    assert_eq!(
        (agent.program(), agent.author()),
        (Some("Mock 1.0"), Some("the tests"))
    );
    let effective = agent.effective_options();
    assert_eq!(
        (effective["Hash"].as_str(), effective["Style"].as_str()),
        ("32", "Risky")
    );
    assert_eq!(
        effective["Threads"], "1",
        "the unsupported value was not sent"
    );
    assert_eq!(agent.skipped_options().len(), 2);
}

#[test]
fn unsupported_mandatory_options_are_rejected() {
    for (options, expected) in [
        ("options = { Contempt = 1 }", "no option \"Contempt\""),
        ("options = { Hash = 4096 }", "from 1 to 1024"),
        ("options = { Style = \"Wild\" }", "one of"),
    ] {
        let error = UciAgent::start(&config("", options), TIMEOUTS, SearchControl::new());
        let error = error.err().unwrap();
        assert_eq!(error.kind, FailureKind::Startup);
        assert!(error.message.contains(expected), "{error}");
    }
}

#[test]
fn incomplete_handshakes_time_out() {
    for (behavior, expected) in [("no-uciok", "no uciok"), ("no-readyok", "no readyok")] {
        let error = start(behavior).err().unwrap();
        assert_eq!(error.kind, FailureKind::Startup);
        assert!(error.message.contains(expected), "{error}");
    }
}

#[test]
fn an_early_exit_is_noticed_at_once() {
    let begin = Instant::now();
    let error = start("exit-at-once").err().unwrap();
    assert_eq!(error.kind, FailureKind::Crash);
    assert!(error.message.contains("exit status: 3"), "{error}");
    assert!(begin.elapsed() < Duration::from_secs(2));
}

#[test]
fn a_missing_executable_is_reported() {
    let config = UciConfig {
        command: "/does/not/exist".into(),
        ..config("", "")
    };
    let error = UciAgent::start(&config, TIMEOUTS, SearchControl::new())
        .err()
        .unwrap();
    assert!(error.message.contains("/does/not/exist"), "{error}");
}

#[test]
fn harmless_noise_is_tolerated() {
    for behavior in [
        "garbage",
        "flood-stderr",
        "chatty",
        "complains",
        "answers-twice",
        "",
    ] {
        let (decision, agent) = third_search(behavior);
        let decision = decision.unwrap_or_else(|error| panic!("{behavior}: {error}"));
        assert!(matches!(decision.action, Action::Play(_)));
        assert_eq!(agent.program(), Some("Mock 1.0"), "{behavior}");
        assert!(
            agent.diagnostics().len() < 100_000,
            "{behavior}: diagnostics are bounded"
        );
        if behavior == "chatty" {
            let evaluation = decision.info.evaluation.unwrap().value;
            assert_eq!(
                evaluation,
                EvaluationValue::Centipawns(19_999),
                "the last report counts"
            );
        }
    }
    assert_eq!(
        start("complains").unwrap().messages(),
        ["Style is only a suggestion"]
    );
}

#[test]
fn bad_answers_are_classified() {
    for (behavior, kind) in [
        ("illegal", FailureKind::IllegalMove),
        ("malformed", FailureKind::Protocol),
        ("no-move", FailureKind::Protocol),
        ("crash", FailureKind::Crash),
        ("closes-output", FailureKind::Crash),
        ("waits-for-stop", FailureKind::SearchTimeout),
        ("ignores-stop", FailureKind::Unresponsive),
        ("hang", FailureKind::Unresponsive),
        ("flood", FailureKind::Unresponsive),
    ] {
        assert_eq!(failure(behavior).kind, kind, "{behavior}");
    }
}

#[test]
fn diagnostics_explain_a_crash() {
    let (_, agent) = third_search("crash");
    let diagnostics = agent.diagnostics();
    assert!(diagnostics.contains("assertion failed"), "{diagnostics}");
    assert!(diagnostics.contains("> go depth 1"), "{diagnostics}");
}

#[test]
fn cancellation_interrupts_waiting() {
    let cancel = SearchControl::new();
    let mut agent = UciAgent::start(&config("", ""), TIMEOUTS, cancel.clone()).unwrap();
    let context = GameContext {
        game_id: "g",
        color: Color::White,
        seed: 0,
        initial_fen: None,
    };
    agent.new_game(&context).unwrap();
    cancel.stop();
    let limits = MoveLimits {
        budget: Budget::Depth(1),
        watchdog: Duration::from_secs(60),
    };
    let error = agent.decide(&Game::new(), &limits).unwrap_err();
    assert_eq!(error.kind, FailureKind::Cancelled);
}

/// Counts running mock engines that were started with a certain argument.
fn running(marker: &str) -> usize {
    let output = Command::new("ps")
        .args(["-A", "-o", "stat=,args="])
        .output()
        .unwrap();
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.contains("arena-mock-engine") && line.contains(marker))
        .filter(|line| !line.trim_start().starts_with('Z'))
        .count()
}

/// A match between a broken engine and a random player.
fn against(behavior: &str, extra: &str, engine: &str) -> Experiment {
    experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = 2\nmax_plies = 12\n\
         [openings]\npath = \"{}\"\n{extra}\n\
         [process]\nsearch_timeout_ms = 500\nstop_timeout_ms = 200\nwatchdog_grace_ms = 300\n\
         [[engines]]\nname = \"Broken\"\ntype = \"uci\"\ncommand = \"{MOCK}\"\n\
         args = [\"{behavior}\", \"100\"]\n{engine}\n\
         [[engines]]\nname = \"Random\"\ntype = \"random\"\n",
        common::DEFAULT_SUITE
    ))
}

const NODES: &str = "[limits]\ntype = \"nodes\"\nnodes = 10";

#[test]
fn a_broken_engine_loses_its_games_and_the_tournament_continues() {
    for (behavior, reason) in [
        ("illegal", EndReason::IllegalMove),
        ("malformed", EndReason::ProtocolFailure),
        ("crash", EndReason::EngineCrash),
        ("hang", EndReason::Unresponsive),
        ("waits-for-stop", EndReason::SearchTimeout),
    ] {
        let directory = TempDir::new();
        let outcome = play(&against(behavior, NODES, ""), &directory.path("r"), 2).unwrap();
        let records = outcome.records();
        assert_eq!(records.len(), 4, "{behavior}");
        for record in &records {
            assert_eq!(record.reason, reason, "{behavior}");
            let loser = record.failure.as_ref().unwrap().side.clone();
            let expected = if loser == "white" {
                GameResult::BlackWins
            } else {
                GameResult::WhiteWins
            };
            assert_eq!(record.result, expected);
            let broken = if loser == "white" {
                &record.white
            } else {
                &record.black
            };
            assert_eq!(broken.engine, "Broken");
            let log = directory
                .path("r")
                .join("logs")
                .join(format!("{}.log", record.game_id));
            assert!(
                std::fs::read_to_string(log)
                    .unwrap()
                    .contains("> go nodes 10")
            );
        }
        // Technical failures say nothing about strength.
        let summary = outcome.results.summary(outcome.store.schedule());
        let excluded = if reason.class() == EndClass::EngineFailure {
            4
        } else {
            0
        };
        assert_eq!(summary.excluded_games, excluded, "{behavior}");
        assert_eq!(
            running(&format!("{behavior} 100")),
            0,
            "{behavior} left processes behind"
        );
    }
}

#[test]
fn games_that_cannot_begin_are_void() {
    let directory = TempDir::new();
    let experiment = against("dies-on-new-game", NODES, "");
    let outcome = play(&experiment, &directory.path("r"), 1).unwrap();
    assert_eq!((outcome.session.finished, outcome.session.void), (0, 4));
    assert_eq!(outcome.store.void_games().unwrap().len(), 4);
    assert!(outcome.records().is_empty(), "void games have no result");
}

#[test]
fn slow_engines_lose_on_time_and_are_not_confused_with_hanging_ones() {
    let directory = TempDir::new();
    let limits = "[timing]\nmargin_ms = 20\n[limits]\ntype = \"movetime\"\nmovetime_ms = 30";
    let outcome = play(&against("slow", limits, ""), &directory.path("r"), 1).unwrap();
    for record in outcome.records() {
        assert_eq!(record.reason, EndReason::TimeForfeit);
    }
    let summary = outcome.results.summary(outcome.store.schedule());
    assert_eq!(summary.participants[0].time_forfeits, 4);
    assert_eq!(
        (summary.excluded_games, summary.participants[0].tally.losses),
        (0, 4)
    );
}

#[test]
fn processes_are_reused_only_if_requested() {
    // The mock misbehaves from the third search of a process on, and here each
    // game takes two. A failed process is never used again.
    use EndReason::{IllegalMove, MaxPlies};
    for (engine, expected) in [
        ("", [MaxPlies, MaxPlies, MaxPlies, MaxPlies]),
        (
            "keep_alive = true",
            [MaxPlies, IllegalMove, MaxPlies, IllegalMove],
        ),
    ] {
        let directory = TempDir::new();
        let mut experiment = against("illegal", NODES, engine);
        experiment.config.tournament.max_plies = Some(4);
        let records = play(&experiment, &directory.path("r"), 1)
            .unwrap()
            .records();
        let reasons: Vec<_> = records.iter().map(|record| record.reason).collect();
        assert_eq!(reasons, expected, "{engine}");
    }
}

#[test]
fn engines_that_ignore_quit_are_killed() {
    let directory = TempDir::new();
    play(&against("ignores-quit", NODES, ""), &directory.path("r"), 2).unwrap();
    assert_eq!(running("ignores-quit 100"), 0);
}
