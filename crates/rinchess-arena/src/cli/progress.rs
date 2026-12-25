//! Progress as plain lines, which work over SSH and in log files.

use rinchess_arena::estimate::clock_time;
use rinchess_arena::record::EndClass;
use rinchess_arena::report::tally;
use rinchess_arena::runner::Event;
use rinchess_arena::schedule::Schedule;
use rinchess_arena::stats::Collector;
use std::time::{Duration, Instant};

pub(crate) struct Progress<'a> {
    schedule: &'a Schedule,
    interval: Duration,
    start: Instant,
    last: Option<Instant>,
    completed_before: usize,
    void: usize,
}

impl<'a> Progress<'a> {
    pub(crate) fn new(schedule: &'a Schedule, completed: usize, interval: Duration) -> Self {
        if completed > 0 {
            eprintln!(
                "{completed} of {} games are already complete",
                schedule.games.len()
            );
        }
        Self {
            schedule,
            interval,
            start: Instant::now(),
            last: None,
            completed_before: completed,
            void: 0,
        }
    }

    pub(crate) fn handle(&mut self, event: &Event<'_>) {
        match event {
            Event::Finished { record, results } => {
                if let Some(failure) = &record.failure
                    && matches!(
                        record.reason.class(),
                        EndClass::Forfeit | EndClass::EngineFailure
                    )
                {
                    eprintln!(
                        "Game {}: {} ({}) lost by {}: {}",
                        record.game_id,
                        if failure.side == "white" {
                            &record.white.engine
                        } else {
                            &record.black.engine
                        },
                        failure.side,
                        record.reason,
                        failure.message
                    );
                }
                let is_last = results.completed() + self.void == self.schedule.games.len();
                if is_last || self.last.is_none_or(|last| last.elapsed() >= self.interval) {
                    self.last = Some(Instant::now());
                    self.print(results);
                }
            }
            Event::Void(game) => {
                self.void += 1;
                // Many games can fail in the same way.
                if self.void <= 10 {
                    let engine = game.engine.as_deref().unwrap_or("arena");
                    eprintln!("Game {} not held: {engine}: {}", game.game_id, game.message);
                }
            }
            Event::Decided(status) => {
                eprintln!("The sequential test is decided: {status:?}. No new games are started.");
            }
        }
    }

    fn print(&self, results: &Collector) {
        let total = self.schedule.games.len();
        let completed = results.completed();
        let remaining = total - completed;
        let elapsed = self.start.elapsed();
        let now = completed - self.completed_before;
        let headline = results.headline(self.schedule);
        let mut line = format!(
            "[{}] {completed}/{total} games, {remaining} left | {} {} ({:.1}%)",
            clock_time(elapsed),
            self.schedule.games[0].white,
            tally(headline),
            100.0 * headline.score().unwrap_or(0.5),
        );
        if let Some(llr) = results.sprt_llr() {
            line += &format!(" | LLR {llr:.2}");
        }
        if now > 0 && remaining > 0 {
            let left = elapsed.mul_f64(remaining as f64 / now as f64);
            line += &format!(" | about {} left", clock_time(left));
        }
        if self.void > 0 {
            line += &format!(" | {} not held", self.void);
        }
        eprintln!("{line}");
    }
}
