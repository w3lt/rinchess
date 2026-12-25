//! Helpers shared by the integration tests.
#![allow(dead_code)] // Each test binary uses a different subset.

use rinchess_arena::agent::{
    Action, Agent, AgentDecision, AgentError, FailureKind, GameContext, MoveInfo, MoveLimits,
};
use rinchess_arena::agents::{AgentFactory, StandardFactory};
use rinchess_arena::config::Experiment;
use rinchess_arena::record::GameRecord;
use rinchess_arena::report;
use rinchess_arena::runner::{self, SessionReport};
use rinchess_arena::schedule::Schedule;
use rinchess_arena::stats::Collector;
use rinchess_arena::store::{Session, Store, StoreError};
use rinchess_core::{DrawClaim, Game, Move};
use rinchess_search::SearchControl;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

pub const MOCK: &str = env!("CARGO_BIN_EXE_arena-mock-engine");
pub const DEFAULT_SUITE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../experiments/openings/default.toml"
);

/// A new directory that is removed with its contents.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> Self {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let number = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("arena-test-{}-{number}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        // The system's directory may be a symbolic link.
        Self(path.canonicalize().unwrap())
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Parses an experiment after adding the lines that are always the same.
pub fn experiment(text: &str) -> Experiment {
    let text = format!("schema_version = 1\nname = \"test\"\nseed = 5\n{text}");
    Experiment::parse(&text, Path::new("/")).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

/// Two small native engines on the default suite.
pub fn native_match(pairs: u32, nodes: u64) -> Experiment {
    experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = {pairs}\nmax_plies = 60\n\
         [openings]\npath = \"{DEFAULT_SUITE}\"\nselection = \"random\"\n\
         [limits]\ntype = \"nodes\"\nnodes = {nodes}\n\
         [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n\
         [[engines]]\nname = \"B\"\ntype = \"native\"\nhash_mib = 1\nevaluator = \"material\"\n"
    ))
}

pub struct Outcome {
    pub store: Store,
    pub session: SessionReport,
    pub results: Collector,
}

impl Outcome {
    /// Returns all records in the order of the schedule.
    pub fn records(&self) -> Vec<GameRecord> {
        records(&self.store)
    }
}

pub fn records(store: &Store) -> Vec<GameRecord> {
    let mut records = Vec::new();
    store
        .for_each_game(|index, record| records.push((index, record)))
        .unwrap();
    records.sort_by_key(|(index, _)| *index);
    records.into_iter().map(|(_, record)| record).collect()
}

/// Plays an experiment, or continues it if the directory exists.
pub fn play(
    experiment: &Experiment,
    directory: &Path,
    workers: usize,
) -> Result<Outcome, StoreError> {
    play_with(
        experiment,
        directory,
        workers,
        None,
        &SearchControl::new(),
        |_| {},
    )
}

pub fn play_with(
    experiment: &Experiment,
    directory: &Path,
    workers: usize,
    factory: Option<&dyn AgentFactory>,
    cancel: &SearchControl,
    on_event: impl FnMut(runner::Event<'_>),
) -> Result<Outcome, StoreError> {
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let (standard, engines) =
        StandardFactory::new(&experiment.config, &SearchControl::new()).unwrap();
    let store = if directory.exists() {
        let store = Store::open(directory)?;
        store.check_compatible(experiment, &schedule, &engines)?;
        store
    } else {
        Store::create(directory, experiment, &schedule, &engines)?
    };
    let mut writer = store.begin_session(Session::now(workers))?;
    let (_, mut results) = report::collect(writer.store())?;
    let session = runner::run(
        &experiment.config,
        factory.unwrap_or(&standard),
        &mut writer,
        &mut results,
        workers,
        cancel,
        on_event,
    )?;
    Ok(Outcome {
        store: writer.into_store(),
        session,
        results,
    })
}

/// One decision of a scripted agent.
#[derive(Clone, Debug)]
pub enum Step {
    Play(&'static str),
    /// Plays after a delay in milliseconds.
    Slow(u64, &'static str),
    /// Plays a move without checking it.
    Raw(Move),
    Claim(DrawClaim),
    ClaimWith(DrawClaim, &'static str),
    Resign,
    Fail(FailureKind),
    Panic,
}

/// Follows a script and then plays the first legal move.
pub struct Scripted {
    name: String,
    steps: VecDeque<Step>,
}

impl Scripted {
    pub fn new(name: &str, steps: &[Step]) -> Self {
        Self {
            name: name.to_owned(),
            steps: steps.iter().cloned().collect(),
        }
    }

    /// Plays moves separated by spaces.
    pub fn moves(name: &str, moves: &'static str) -> Self {
        Self::new(
            name,
            &moves.split_whitespace().map(Step::Play).collect::<Vec<_>>(),
        )
    }
}

impl Agent for Scripted {
    fn name(&self) -> &str {
        &self.name
    }

    fn new_game(&mut self, _: &GameContext<'_>) -> Result<(), AgentError> {
        Ok(())
    }

    fn decide(&mut self, game: &Game, _: &MoveLimits) -> Result<AgentDecision, AgentError> {
        let parse = |text: &str| game.position().parse_uci(text).expect(text);
        let action = match self.steps.pop_front() {
            None => Action::Play(game.position().legal_moves()[0]),
            Some(Step::Play(mv)) => Action::Play(parse(mv)),
            Some(Step::Slow(millis, mv)) => {
                std::thread::sleep(Duration::from_millis(millis));
                Action::Play(parse(mv))
            }
            Some(Step::Raw(mv)) => Action::Play(mv),
            Some(Step::Claim(claim)) => Action::ClaimDraw(claim),
            Some(Step::ClaimWith(claim, mv)) => Action::ClaimDrawWith(claim, parse(mv)),
            Some(Step::Resign) => Action::Resign,
            Some(Step::Fail(kind)) => return Err(AgentError::new(kind, "scripted failure")),
            Some(Step::Panic) => panic!("scripted panic"),
        };
        Ok(AgentDecision {
            action,
            info: MoveInfo::default(),
        })
    }
}
