//! The protocol state machine.
//!
//! The main thread reads commands and never searches, so it can always react.
//! It owns the game and the options and hands copies to the search thread.

use crate::command::{self, Command, Go};
use crate::options::{Effect, Options};
use crate::worker::{self, Job, SearchJob, send};
use rinchess_core::{Color, Game, PlayError, Position};
use rinchess_search::{Clock, SearchControl, SearchLimits};
use std::io::{self, BufRead};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::thread;

/// Enough for the deepest possible recursion, also without optimization.
const SEARCH_STACK_BYTES: usize = 16 << 20;

/// The search thread is gone, which only a bug can cause.
const WORKER_LOST: &str = "the search thread ended unexpectedly";

/// Runs a session until `quit` or the end of the input.
pub(crate) fn run(input: impl BufRead) -> Result<(), String> {
    let options = Options::default();
    let (jobs, queue) = channel();
    let initial = options.clone();
    let worker = thread::Builder::new()
        .name("search".to_owned())
        .stack_size(SEARCH_STACK_BYTES)
        .spawn(move || worker::run(&queue, initial))
        .map_err(|error| format!("cannot start the search thread: {error}"))?;

    let mut session = Session {
        game: Game::new(),
        options,
        jobs,
        running: None,
    };
    let result = session.serve(input);
    // Ends the queue and with it the thread.
    drop(session);
    let finished = worker.join().map_err(|_| WORKER_LOST.to_owned())?;
    result.and(finished)
}

/// The latest search, which may have finished.
struct Running {
    control: SearchControl,
    discarded: Arc<AtomicBool>,
    finished: Arc<AtomicBool>,
    /// Dropped to let an infinite search report its result.
    release: Option<Sender<()>>,
}

struct Session {
    game: Game,
    options: Options,
    jobs: Sender<Job>,
    running: Option<Running>,
}

impl Session {
    fn serve(&mut self, mut input: impl BufRead) -> Result<(), String> {
        let mut line = Vec::new();
        loop {
            line.clear();
            match input.read_until(b'\n', &mut line) {
                Ok(0) => {
                    // The input ended without `quit`, for example in a shell
                    // pipeline. A search that ends by itself may do so.
                    if self.is_infinite() {
                        self.stop();
                    }
                    return Ok(());
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    self.stop();
                    return Err(format!("cannot read commands: {error}"));
                }
            }
            // Invalid UTF-8 cannot be part of a valid command.
            match command::parse(&String::from_utf8_lossy(&line)) {
                Ok(Some(Command::Quit)) => {
                    self.stop();
                    return Ok(());
                }
                Ok(Some(command)) => self.execute(command)?,
                Ok(None) => {}
                Err(message) => complain(&message),
            }
        }
    }

    fn execute(&mut self, command: Command) -> Result<(), String> {
        match command {
            Command::Uci => {
                send(concat!("id name RinChess ", env!("CARGO_PKG_VERSION")));
                send("id author the RinChess authors");
                for option in Options::declarations() {
                    send(&option);
                }
                send("uciok");
            }
            Command::IsReady => {
                // During a search the answer must not wait. Otherwise it means
                // that everything requested so far has been done.
                if !self.is_searching() {
                    let (reply, done) = channel();
                    self.submit(Job::Synchronize(reply))?;
                    done.recv().map_err(|_| WORKER_LOST.to_owned())?;
                }
                send("readyok");
            }
            Command::UciNewGame => {
                self.discard();
                self.game = Game::new();
                self.submit(Job::Clear)?;
            }
            Command::SetOption { name, value } => {
                if self.is_searching() {
                    complain("options cannot be changed during a search");
                    return Ok(());
                }
                match self.options.set(&name, value.as_deref()) {
                    Ok(Effect::Reconfigure) => {
                        self.submit(Job::Configure(Box::new(self.options.clone())))?;
                    }
                    Ok(Effect::ClearHash) => self.submit(Job::Clear)?,
                    Ok(Effect::None) => {}
                    Err(message) => complain(&message),
                }
            }
            // A running search has its own copy of the game.
            Command::Position { fen, moves } => match set_up(fen.as_deref(), &moves) {
                Ok(game) => self.game = game,
                Err(message) => complain(&format!("position ignored: {message}")),
            },
            Command::Go(go) => self.go(go)?,
            Command::Stop => self.stop(),
            Command::Quit => unreachable!("handled by the caller"),
        }
        Ok(())
    }

    fn go(&mut self, go: Go) -> Result<(), String> {
        // Only one search can be answered. A GUI that did not stop the previous
        // one is no longer interested in it.
        if self.is_searching() {
            eprintln!("rinchess: discarding a search because another one was requested");
        }
        self.discard();
        for warning in &go.warnings {
            complain(warning);
        }

        let limits = self.limits(&go);
        let config = &self.options.config;
        if !config.iterative_deepening && limits.depth.is_none() {
            complain("without iterative_deepening, go needs a depth");
            // Every `go` must be answered, also this one.
            let mut limits = limits;
            limits.depth = Some(1);
            return self.start(limits, go.infinite);
        }
        self.start(limits, go.infinite)
    }

    fn start(&mut self, limits: SearchLimits, infinite: bool) -> Result<(), String> {
        let (release, wait) = channel();
        let running = Running {
            control: SearchControl::new(),
            discarded: Arc::default(),
            finished: Arc::default(),
            release: infinite.then_some(release),
        };
        self.submit(Job::Search(Box::new(SearchJob {
            game: self.game.clone(),
            limits,
            control: running.control.clone(),
            discarded: Arc::clone(&running.discarded),
            finished: Arc::clone(&running.finished),
            release: infinite.then_some(wait),
        })))?;
        self.running = Some(running);
        Ok(())
    }

    fn limits(&self, go: &Go) -> SearchLimits {
        let (time, increment) = match self.game.position().side_to_move() {
            Color::White => (go.white_time, go.white_increment),
            Color::Black => (go.black_time, go.black_increment),
        };
        let mut limits = SearchLimits {
            depth: go.depth,
            nodes: go.nodes,
            move_overhead: self.options.move_overhead,
            ..SearchLimits::default()
        };
        if !go.infinite {
            limits.move_time = go.move_time;
            // Without the remaining time, the other clock parameters mean
            // nothing.
            limits.clock = time.map(|remaining| Clock {
                remaining,
                increment: increment.unwrap_or_default(),
                moves_to_go: go.moves_to_go,
            });
        }
        limits
    }

    fn submit(&self, job: Job) -> Result<(), String> {
        self.jobs.send(job).map_err(|_| WORKER_LOST.to_owned())
    }

    /// Returns whether a search runs that was neither stopped nor finished.
    fn is_searching(&self) -> bool {
        self.running.as_ref().is_some_and(|running| {
            !running.control.is_stopped() && !running.finished.load(Ordering::Acquire)
        })
    }

    fn is_infinite(&self) -> bool {
        self.running
            .as_ref()
            .is_some_and(|running| running.release.is_some())
    }

    /// Ends the search, which then reports its result.
    fn stop(&mut self) {
        if let Some(running) = &mut self.running {
            running.control.stop();
            running.release = None;
        }
    }

    /// Ends the search without a result, unless it was already told to report
    /// one by `stop`.
    fn discard(&mut self) {
        if self.is_searching()
            && let Some(running) = &self.running
        {
            running.discarded.store(true, Ordering::Release);
        }
        self.stop();
        self.running = None;
    }
}

/// Reports a problem with a command in a way that GUIs show or ignore.
fn complain(message: &str) {
    send(&format!("info string {message}"));
}

/// Sets up a game. Fails as a whole if any move is illegal.
fn set_up(fen: Option<&str>, moves: &[String]) -> Result<Game, String> {
    let mut game = match fen {
        None => Game::new(),
        Some(fen) => Game::from_position(Position::from_fen(fen).map_err(|e| e.to_string())?),
    };
    for text in moves {
        match game.play_uci(text) {
            Ok(_) => {}
            // GUIs need not know every rule that ends a game. If one continues
            // after an automatic draw, follow it from the current position.
            Err(PlayError::GameOver(reason)) => {
                eprintln!("rinchess: {reason}, but the game continues");
                let mut position = game.position().clone();
                let mv = position
                    .parse_uci(text)
                    .map_err(|error| format!("{text}: {error}"))?;
                let _ = position.make_legal_move(mv);
                game = Game::from_position(position);
            }
            Err(error) => return Err(format!("{text}: {error}")),
        }
    }
    Ok(game)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moves(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn games_keep_their_history() {
        let game = set_up(None, &moves("g1f3 g8f6 f3g1 f6g8")).unwrap();
        assert_eq!(game.repetition_count(), 2);
    }

    #[test]
    fn bad_positions_are_rejected() {
        assert!(set_up(None, &moves("e2e5")).is_err());
        assert!(set_up(Some("nonsense"), &[]).is_err());
        assert!(set_up(Some("8/8/8/8/8/8/8/8 w - - 0 1"), &[]).is_err());
    }

    #[test]
    fn play_can_continue_after_an_automatic_draw() {
        let dead = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
        let game = set_up(Some(dead), &moves("e1e2 e8e7")).unwrap();
        assert_eq!(game.position().to_fen(), "8/4k3/8/8/8/8/4K3/8 w - - 2 2");
        assert!(set_up(Some(dead), &moves("e1e3")).is_err());
    }
}
