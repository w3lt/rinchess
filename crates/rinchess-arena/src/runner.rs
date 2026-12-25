//! Playing the scheduled games on a bounded number of threads.
//!
//! ```text
//! schedule ──> next unit ──> worker 1 ──┐
//!                       └──> worker 2 ──┴──> coordinator ──> store, statistics
//! ```
//!
//! Workers take opening pairs in the order of the schedule and share nothing
//! but the number of the next one. The coordinator, on the calling thread, is
//! the only one that writes. Neither the number of workers nor their speed
//! affects what is played, only when.

use crate::agent::{Agent, AgentError, FailureKind};
use crate::agents::AgentFactory;
use crate::config::{EngineConfig, ExperimentConfig};
use crate::controller::{GameSetup, Played, VoidGame, play};
use crate::record::GameRecord;
use crate::schedule::{Schedule, ScheduledGame};
use crate::sprt::SprtStatus;
use crate::stats::Collector;
use crate::store::{StoreError, StoreWriter};
use rinchess_search::SearchControl;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;

/// Enough for the deepest search, also without optimization.
const WORKER_STACK_BYTES: usize = 16 << 20;
/// After this many failed starts in a row, a participant is given up for the
/// session. Otherwise each remaining game would wait for a timeout.
const MAX_FAILED_STARTS: u32 = 3;

/// Something that happened during a session.
#[derive(Debug)]
pub enum Event<'a> {
    /// A game was completed and stored.
    Finished {
        /// Its record.
        record: &'a GameRecord,
        /// All results so far.
        results: &'a Collector,
    },
    /// A game could not be held.
    Void(&'a VoidGame),
    /// The sequential test was decided. Games that are being played are
    /// finished, but no new ones start.
    Decided(SprtStatus),
}

/// Why a session ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionEnd {
    /// Every game was tried.
    Exhausted,
    /// The sequential test was decided.
    Decided,
    /// The session was interrupted.
    Cancelled,
}

/// What a session achieved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionReport {
    /// Games completed in this session.
    pub finished: u64,
    /// Games that could not be held.
    pub void: u64,
    /// Why it ended.
    pub end: SessionEnd,
}

/// Plays all games that are not yet complete.
///
/// `results` must contain the games that are. Stopping `cancel` abandons the
/// games being played; they will be played from the start another time.
///
/// # Errors
///
/// Fails if a result cannot be stored. The session then ends at once, because
/// further games would be lost as well.
pub fn run(
    config: &ExperimentConfig,
    factory: &dyn AgentFactory,
    writer: &mut StoreWriter,
    results: &mut Collector,
    workers: usize,
    cancel: &SearchControl,
    mut on_event: impl FnMut(Event<'_>),
) -> Result<SessionReport, StoreError> {
    let is_decided = |results: &Collector| {
        results
            .sprt_status()
            .is_some_and(|s| s != SprtStatus::Undecided)
    };
    let mut report = SessionReport {
        finished: 0,
        void: 0,
        end: SessionEnd::Exhausted,
    };
    if is_decided(results) {
        report.end = SessionEnd::Decided;
        return Ok(report);
    }
    let schedule = writer.store().schedule().clone();
    let completed = writer.store().completed().to_vec();
    let fingerprints: Vec<String> = writer
        .store()
        .manifest()
        .engines
        .iter()
        .map(|engine| engine.fingerprint.clone())
        .collect();
    let experiment_id = writer.store().manifest().experiment_id.clone();
    let units: Vec<Vec<usize>> = schedule
        .units()
        .into_iter()
        .map(|unit| unit.filter(|&game| !completed[game]).collect())
        .filter(|unit: &Vec<usize>| !unit.is_empty())
        .collect();
    let shared = Shared {
        config,
        factory,
        schedule: &schedule,
        experiment_id: &experiment_id,
        fingerprints: &fingerprints,
        units: &units,
        next: AtomicUsize::new(0),
        closed: AtomicBool::new(false),
        failed_starts: config.engines.iter().map(|_| AtomicU32::new(0)).collect(),
        cancel,
    };

    let mut outcome = Ok(());
    thread::scope(|scope| {
        // Bounded, so that workers wait for slow storage instead of collecting
        // results in memory.
        let (sender, played) = sync_channel(workers);
        for number in 0..workers.min(units.len()) {
            let sender = sender.clone();
            let shared = &shared;
            let spawned = thread::Builder::new()
                .name(format!("worker-{number}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || shared.work(&sender));
            if let Err(error) = spawned {
                shared.stop(cancel);
                outcome = Err(StoreError::Io {
                    path: writer.store().directory().to_owned(),
                    error,
                });
                break;
            }
        }
        drop(sender);
        // Ends when all workers have dropped their sender.
        for (game, played) in played {
            if outcome.is_err() {
                continue;
            }
            let result =
                handle(&schedule.games[game], played, writer, results, &mut report).map(|event| {
                    if let Some(event) = event.as_event(results) {
                        on_event(event);
                    }
                });
            if let Err(error) = result {
                // The storage is unreliable. Nothing else may be written.
                shared.stop(cancel);
                outcome = Err(error);
            } else if is_decided(results) && !shared.closed.swap(true, Ordering::Relaxed) {
                report.end = SessionEnd::Decided;
                on_event(Event::Decided(
                    results.sprt_status().unwrap_or(SprtStatus::Undecided),
                ));
            }
        }
    });
    outcome?;
    if cancel.is_stopped() && report.end != SessionEnd::Decided {
        report.end = SessionEnd::Cancelled;
    }
    Ok(report)
}

/// A handled game, for reporting.
enum Handled {
    Finished(Box<GameRecord>),
    Void(VoidGame),
    Nothing,
}

impl Handled {
    fn as_event<'a>(&'a self, results: &'a Collector) -> Option<Event<'a>> {
        match self {
            Self::Finished(record) => Some(Event::Finished { record, results }),
            Self::Void(failure) => Some(Event::Void(failure)),
            Self::Nothing => None,
        }
    }
}

fn handle(
    game: &ScheduledGame,
    played: Played,
    writer: &mut StoreWriter,
    results: &mut Collector,
    report: &mut SessionReport,
) -> Result<Handled, StoreError> {
    match played {
        Played::Finished {
            record,
            diagnostics,
        } => {
            if let Some(diagnostics) = diagnostics {
                writer.write_log(&game.id, &diagnostics)?;
            }
            let index = writer.append(&record)?;
            results.add(index, &record);
            report.finished += 1;
            Ok(Handled::Finished(record))
        }
        Played::Void {
            failure,
            diagnostics,
        } => {
            if let Some(diagnostics) = diagnostics.filter(|text| !text.is_empty()) {
                writer.write_log(&format!("{}-void", game.id), &diagnostics)?;
            }
            writer.append_failure(&failure)?;
            report.void += 1;
            Ok(Handled::Void(failure))
        }
        Played::Cancelled => Ok(Handled::Nothing),
    }
}

/// What workers need. Only the atomic values change.
struct Shared<'a> {
    config: &'a ExperimentConfig,
    factory: &'a dyn AgentFactory,
    schedule: &'a Schedule,
    experiment_id: &'a str,
    fingerprints: &'a [String],
    units: &'a [Vec<usize>],
    next: AtomicUsize,
    /// Set when no new unit may start.
    closed: AtomicBool,
    failed_starts: Vec<AtomicU32>,
    cancel: &'a SearchControl,
}

/// An agent that may be used for another game: which engine it is, and whether
/// it is the second instance in self-play.
type Seat = (usize, bool);

/// Agents that wait for their next game.
type IdleAgents = Vec<(Seat, Box<dyn Agent>)>;

impl Shared<'_> {
    fn stop(&self, cancel: &SearchControl) {
        self.closed.store(true, Ordering::Relaxed);
        cancel.stop();
    }

    fn work(&self, results: &SyncSender<(usize, Played)>) {
        // At most the two agents of the last game, so memory is bounded.
        let mut idle: IdleAgents = Vec::new();
        while !self.cancel.is_stopped() && !self.closed.load(Ordering::Relaxed) {
            // The order in which units start is all that matters here.
            let Some(unit) = self.units.get(self.next.fetch_add(1, Ordering::Relaxed)) else {
                return;
            };
            for &game in unit {
                let agents = std::mem::take(&mut idle);
                let attempt = AssertUnwindSafe(|| self.play(game, agents));
                let (played, returned) = catch_unwind(attempt).unwrap_or_else(|panic| {
                    let message = panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or(panic.downcast_ref::<&str>().copied())
                        .unwrap_or("unknown panic");
                    let message = format!("the arena panicked: {message}");
                    let error = AgentError::new(FailureKind::Internal, message);
                    let failure = VoidGame::new(&self.schedule.games[game].id, None, &error);
                    (
                        Played::Void {
                            failure,
                            diagnostics: None,
                        },
                        Vec::new(),
                    )
                });
                idle = returned;
                if results.send((game, played)).is_err() || self.cancel.is_stopped() {
                    return;
                }
            }
        }
    }

    /// Plays one game and returns the agents that can be used again.
    fn play(&self, game: usize, mut idle: IdleAgents) -> (Played, IdleAgents) {
        let scheduled = &self.schedule.games[game];
        let engine = |name: &str| {
            let position = self
                .config
                .engines
                .iter()
                .position(|engine| engine.name() == name);
            position.expect("the schedule only names configured engines")
        };
        let engines = [engine(&scheduled.white), engine(&scheduled.black)];
        let seats: [Seat; 2] = [(engines[0], false), (engines[1], engines[0] == engines[1])];
        idle.retain(|(seat, _)| seats.contains(seat));
        let mut agents = Vec::new();
        for seat in seats {
            let agent = match idle.iter().position(|(other, _)| *other == seat) {
                Some(index) => Ok(idle.swap_remove(index).1),
                None => self.create(seat.0),
            };
            match agent {
                Ok(agent) => agents.push(agent),
                Err(_) if self.cancel.is_stopped() => return (Played::Cancelled, Vec::new()),
                Err(error) => {
                    let name = self.config.engines[seat.0].name();
                    let failure = VoidGame::new(&scheduled.id, Some(name), &error);
                    return (
                        Played::Void {
                            failure,
                            diagnostics: None,
                        },
                        Vec::new(),
                    );
                }
            }
        }
        let opening = self.schedule.opening(&scheduled.opening_id);
        let setup = GameSetup {
            experiment_id: self.experiment_id,
            game: scheduled,
            opening: opening.expect("the schedule contains its openings"),
            config: self.config,
            limits: engines.map(|engine| self.config.limits_of(&self.config.engines[engine])),
            fingerprints: engines.map(|engine| self.fingerprints[engine].as_str()),
        };
        let [white, black] = &mut agents[..] else {
            unreachable!("one agent per color")
        };
        let played = play(&setup, white.as_mut(), black.as_mut(), self.cancel);
        let is_healthy =
            matches!(&played, Played::Finished { record, .. } if record.failure.is_none());
        let reusable = seats
            .into_iter()
            .zip(agents)
            .filter(|(seat, _)| {
                is_healthy
                    && match &self.config.engines[seat.0] {
                        EngineConfig::Uci(uci) => uci.keep_alive,
                        EngineConfig::Native(_) | EngineConfig::Random(_) => true,
                    }
            })
            .collect();
        (played, reusable)
    }

    fn create(&self, engine: usize) -> Result<Box<dyn Agent>, AgentError> {
        let failures = &self.failed_starts[engine];
        if failures.load(Ordering::Relaxed) >= MAX_FAILED_STARTS {
            return Err(AgentError::new(
                FailureKind::Startup,
                format!("not started, after {MAX_FAILED_STARTS} failures in a row"),
            ));
        }
        let agent = self.factory.create(engine, self.cancel);
        match &agent {
            Ok(_) => failures.store(0, Ordering::Relaxed),
            Err(_) => {
                failures.fetch_add(1, Ordering::Relaxed);
            }
        }
        agent
    }
}
