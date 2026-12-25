//! Whole tournaments: independence of the number of workers, isolation of
//! failures, sequential tests, and equivalence of native and external engines.

mod common;

use common::{Scripted, Step, TempDir, experiment, native_match, play, play_with};
use rinchess_arena::agent::{Agent, AgentError};
use rinchess_arena::agents::AgentFactory;
use rinchess_arena::config::Experiment;
use rinchess_arena::record::GameRecord;
use rinchess_arena::runner::{Event, SessionEnd};
use rinchess_arena::sprt::SprtStatus;
use rinchess_search::SearchControl;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Removes everything that depends on time.
fn timeless(mut records: Vec<GameRecord>) -> Vec<GameRecord> {
    for record in &mut records {
        record.experiment_id.clear();
        record.started_at.clear();
        record.duration_us = 0;
        record.elapsed_us.fill(0);
        for side in [&mut record.white, &mut record.black] {
            side.totals.time_us = 0;
        }
        for decision in record.analysis.iter_mut().flat_map(|a| &mut a.decisions) {
            decision.info.engine_time_ms = None;
            decision.info.nps = None;
        }
    }
    records
}

#[test]
fn games_do_not_depend_on_the_number_of_workers_or_the_run() {
    let experiment = native_match(4, 1_500);
    let directory = TempDir::new();
    let run = |name: &str, workers| {
        timeless(
            play(&experiment, &directory.path(name), workers)
                .unwrap()
                .records(),
        )
    };
    let expected = run("a", 1);
    assert_eq!(expected.len(), 8);
    assert!(expected.iter().all(|r| r.white.totals.nodes > 0));
    assert_eq!(run("b", 1), expected);
    assert_eq!(run("c", 3), expected);
}

#[test]
fn games_do_not_depend_on_earlier_ones() {
    // The same game first and after others by the same agents: any state that
    // survived would change the node counts of depth-limited searches.
    let text = |suite: &str| {
        format!(
            "[tournament]\nformat = \"self-play\"\ngames = 3\nmax_plies = 30\n\
             [openings]\nreplacement = true\n{suite}\n[limits]\ntype = \"depth\"\ndepth = 3\n\
             [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n"
        )
    };
    let directory = TempDir::new();
    let records = play(&experiment(&text("")), &directory.path("r"), 1)
        .unwrap()
        .records();
    let nodes: Vec<_> = records
        .iter()
        .map(|r| (r.white.totals.nodes, &r.moves))
        .collect();
    assert_eq!(nodes[0], nodes[1]);
    assert_eq!(nodes[0], nodes[2]);
}

/// Creates scripted agents and counts them.
struct ScriptFactory {
    /// The script of the first engine for each game in turn.
    scripts: Vec<Vec<Step>>,
    created: AtomicUsize,
}

impl AgentFactory for ScriptFactory {
    fn create(&self, engine: usize, _: &SearchControl) -> Result<Box<dyn Agent>, AgentError> {
        if engine == 1 {
            return Ok(Box::new(Scripted::new("B", &[])));
        }
        let number = self.created.fetch_add(1, Ordering::Relaxed);
        let script = self.scripts.get(number).cloned().unwrap_or_default();
        Ok(Box::new(Scripted::new("A", &script)))
    }
}

#[test]
fn a_panic_only_affects_one_game() {
    let factory = ScriptFactory {
        scripts: vec![vec![Step::Panic]],
        created: AtomicUsize::new(0),
    };
    let directory = TempDir::new();
    let path = directory.path("r");
    let cancel = SearchControl::new();
    let experiment = native_match(2, 10);
    let outcome = play_with(&experiment, &path, 1, Some(&factory), &cancel, |_| {}).unwrap();
    assert_eq!((outcome.session.finished, outcome.session.void), (3, 1));
    let void = outcome.store.void_games().unwrap();
    assert!(void[0].message.contains("scripted panic"), "{void:?}");
    // The game is still missing and can be played later.
    let outcome = play(&experiment, &path, 1).unwrap();
    assert_eq!(outcome.session.finished, 1);
    assert_eq!(outcome.records().len(), 4);
}

#[test]
fn a_participant_that_never_starts_does_not_block_the_others() {
    struct Failing<'a>(&'a AtomicUsize);
    impl AgentFactory for Failing<'_> {
        fn create(&self, engine: usize, _: &SearchControl) -> Result<Box<dyn Agent>, AgentError> {
            if engine == 0 {
                self.0.fetch_add(1, Ordering::Relaxed);
                let kind = rinchess_arena::agent::FailureKind::Startup;
                return Err(AgentError::new(kind, "no"));
            }
            Ok(Box::new(Scripted::new(["A", "B", "C"][engine], &[])))
        }
    }
    let experiment = experiment(&format!(
        "[tournament]\nformat = \"round-robin\"\npairs = 5\nmax_plies = 4\n\
         [openings]\npath = \"{}\"\n[limits]\ntype = \"depth\"\ndepth = 1\n\
         [[engines]]\nname = \"A\"\ntype = \"random\"\n[[engines]]\nname = \"B\"\n\
         type = \"random\"\n[[engines]]\nname = \"C\"\ntype = \"random\"\n",
        common::DEFAULT_SUITE
    ));
    let directory = TempDir::new();
    let attempts = AtomicUsize::new(0);
    let factory = Failing(&attempts);
    let cancel = SearchControl::new();
    let outcome = play_with(
        &experiment,
        &directory.path("r"),
        1,
        Some(&factory),
        &cancel,
        |_| {},
    )
    .unwrap();
    assert_eq!((outcome.session.finished, outcome.session.void), (10, 20));
    assert_eq!(
        attempts.load(Ordering::Relaxed),
        3,
        "later games do not wait for it again"
    );
}

#[test]
fn at_most_the_configured_number_of_games_is_played_at_once() {
    static ACTIVE: AtomicUsize = AtomicUsize::new(0);
    static PEAK: AtomicUsize = AtomicUsize::new(0);
    struct Counting(Scripted);
    impl Agent for Counting {
        fn name(&self) -> &str {
            self.0.name()
        }
        fn new_game(
            &mut self,
            context: &rinchess_arena::agent::GameContext<'_>,
        ) -> Result<(), AgentError> {
            self.0.new_game(context)
        }
        fn decide(
            &mut self,
            game: &rinchess_core::Game,
            limits: &rinchess_arena::agent::MoveLimits,
        ) -> Result<rinchess_arena::agent::AgentDecision, AgentError> {
            let active = ACTIVE.fetch_add(1, Ordering::SeqCst) + 1;
            PEAK.fetch_max(active, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            ACTIVE.fetch_sub(1, Ordering::SeqCst);
            self.0.decide(game, limits)
        }
    }
    struct Factory;
    impl AgentFactory for Factory {
        fn create(&self, engine: usize, _: &SearchControl) -> Result<Box<dyn Agent>, AgentError> {
            Ok(Box::new(Counting(Scripted::new(["A", "B"][engine], &[]))))
        }
    }
    let directory = TempDir::new();
    let experiment = native_match(8, 10);
    let cancel = SearchControl::new();
    play_with(
        &experiment,
        &directory.path("r"),
        3,
        Some(&Factory),
        &cancel,
        |_| {},
    )
    .unwrap();
    assert_eq!(PEAK.load(Ordering::SeqCst), 3);
}

#[test]
fn sequential_tests_stop_early_and_always_decide_the_same() {
    // A full search against random moves is decided quickly.
    let experiment = experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = 60\n\
         [openings]\npath = \"{}\"\nselection = \"random\"\n\
         [sprt]\nelo0 = 0\nelo1 = 200\n\
         [limits]\ntype = \"nodes\"\nnodes = 300\n\
         [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n\
         [[engines]]\nname = \"B\"\ntype = \"random\"\n",
        common::DEFAULT_SUITE
    ));
    let directory = TempDir::new();
    let mut reports = Vec::new();
    for workers in [1, 4] {
        let path = directory.path(&workers.to_string());
        let mut decisions = 0;
        let outcome = play_with(
            &experiment,
            &path,
            workers,
            None,
            &SearchControl::new(),
            |event| {
                decisions += u32::from(matches!(event, Event::Decided(SprtStatus::AcceptH1)));
            },
        )
        .unwrap();
        assert_eq!((outcome.session.end, decisions), (SessionEnd::Decided, 1));
        let games = outcome.session.finished as usize;
        assert!(
            games < 120 && games.is_multiple_of(2),
            "started pairs are finished: {games}"
        );
        // Nothing is left to do, although games are missing.
        let again = play(&experiment, &path, workers).unwrap();
        assert_eq!(
            (again.session.end, again.session.finished),
            (SessionEnd::Decided, 0)
        );
        let mut report = again.results.summary(again.store.schedule()).sprt.unwrap();
        // How many later pairs were finished meanwhile depends on timing. That is
        // the only thing that may differ.
        report.unused_pairs = 0;
        reports.push(report);
    }
    assert_eq!(reports[0], reports[1]);
}

/// Builds the engine of this workspace and returns its path.
fn rinchess() -> PathBuf {
    let mut command = Command::new(env!("CARGO"));
    command.args(["build", "--quiet", "--offline", "-p", "rinchess-uci"]);
    if !cfg!(debug_assertions) {
        command.arg("--release");
    }
    assert!(command.status().unwrap().success());
    let test = std::env::current_exe().unwrap();
    test.ancestors().nth(2).unwrap().join("rinchess")
}

#[test]
fn native_and_external_engines_play_the_same_moves() {
    let engine = rinchess();
    let experiment = |second: &str, tournament: &str| -> Experiment {
        experiment(&format!(
            "[tournament]\n{tournament}\nmax_plies = 80\n\
             [openings]\npath = \"{}\"\nselection = \"random\"\n\
             [limits]\ntype = \"nodes\"\nnodes = 1500\n\
             [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n{second}",
            common::DEFAULT_SUITE
        ))
    };
    let external = format!(
        "[[engines]]\nname = \"B\"\ntype = \"uci\"\ncommand = \"{}\"\nkeep_alive = true\n\
         options = {{ Hash = 1 }}\n",
        engine.display()
    );
    let directory = TempDir::new();
    let mixed = play(
        &experiment(&external, "format = \"match\"\npairs = 4"),
        &directory.path("mixed"),
        2,
    )
    .unwrap();
    let native = play(
        &experiment("", "format = \"self-play\"\ngames = 4"),
        &directory.path("native"),
        2,
    )
    .unwrap();
    let mixed: Vec<_> = mixed.records();
    let native: Vec<_> = native.records();
    for (pair, reference) in mixed.chunks(2).zip(&native) {
        assert_eq!(pair[0].opening_id, reference.opening_id);
        for game in pair {
            assert_eq!(game.moves, reference.moves, "{}", game.game_id);
            assert_eq!(
                (game.result, game.reason),
                (reference.result, reference.reason)
            );
        }
    }
}
