//! The search thread.
//!
//! One thread owns the engine for the whole session and works through a queue
//! of jobs, so no two searches ever run at the same time, nothing is shared
//! with them, and their output appears in the order they were requested.

use crate::options::Options;
use crate::report;
use rinchess_core::Game;
use rinchess_search::{
    Decision, SearchControl, SearchEngine, SearchLimits, SearchResult, StandardEvaluator,
};
use std::io::{self, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};

/// Writes one protocol message and flushes it, since GUIs wait for it.
///
/// If the GUI is gone there is nobody left to talk to. That is not an error
/// here: the session ends when it finds its input closed.
pub(crate) fn send(message: &str) {
    let mut output = io::stdout().lock();
    let _ = writeln!(output, "{message}").and_then(|()| output.flush());
}

/// Work for the search thread.
pub(crate) enum Job {
    Search(Box<SearchJob>),
    /// Apply new options.
    Configure(Box<Options>),
    /// Forget earlier searches.
    Clear,
    /// Answer when all earlier jobs are done.
    Synchronize(Sender<()>),
}

/// A search and the means to influence it while it runs.
pub(crate) struct SearchJob {
    pub(crate) game: Game,
    pub(crate) limits: SearchLimits,
    pub(crate) control: SearchControl,
    /// Set when nobody is interested in the result any more.
    pub(crate) discarded: Arc<AtomicBool>,
    /// Set when the search has reported its result.
    pub(crate) finished: Arc<AtomicBool>,
    /// For infinite searches: blocks until the other end is dropped. The
    /// protocol forbids `bestmove` before `stop`, even if there is nothing left
    /// to search.
    pub(crate) release: Option<Receiver<()>>,
}

/// Runs jobs until the session drops its end of the queue.
pub(crate) fn run(jobs: &Receiver<Job>, options: Options) -> Result<(), String> {
    let mut engine =
        SearchEngine::new(options.evaluator, options.config).map_err(|error| error.to_string())?;
    for job in jobs {
        match job {
            Job::Search(job) => search(&mut engine, &job),
            Job::Configure(options) => {
                if let Err(error) = engine.set_config(options.config) {
                    send(&format!("info string {error}"));
                }
                engine.set_evaluator(options.evaluator);
            }
            Job::Clear => engine.clear(),
            Job::Synchronize(reply) => {
                // The session may have ended in the meantime.
                let _ = reply.send(());
            }
        }
    }
    Ok(())
}

fn search(engine: &mut SearchEngine<StandardEvaluator>, job: &SearchJob) {
    let is_wanted = || !job.discarded.load(Ordering::Acquire);
    let result = engine.search_with(&job.game, job.limits, &job.control, |iteration| {
        if is_wanted() {
            send(&report::iteration(iteration));
        }
    });
    if let Some(release) = &job.release {
        // Fails as soon as the session drops the sender, which is the signal.
        let _ = release.recv();
    }
    if is_wanted() {
        if let Err(error) = &result {
            send(&format!("info string {error}"));
        }
        report_result(&job.game, result.ok().as_ref());
    }
    job.finished.store(true, Ordering::Release);
}

/// Ends a search with `bestmove`, which every search must do.
fn report_result(game: &Game, result: Option<&SearchResult>) {
    if let Some(result) = result {
        if result.decision.is_none() {
            // Nothing was searched, so no iteration has reported the score.
            let score = report::score(result.score);
            send(&format!("info depth 0 score {score}"));
        }
        if let Some(message) = result.decision.and_then(report::claim) {
            send(&message);
        }
    }
    // A game that ended as a draw may still have legal moves. If the GUI asks
    // for one anyway, it gets one.
    let mv = result
        .and_then(|result| match result.decision {
            Some(Decision::Play(mv) | Decision::ClaimDrawWith(_, mv)) => Some(mv),
            Some(Decision::ClaimDraw(_)) | None => result.best_move,
        })
        .or(game.position().legal_moves().first().copied());
    match mv {
        Some(mv) => send(&format!("bestmove {mv}")),
        None => send("bestmove 0000"),
    }
}
