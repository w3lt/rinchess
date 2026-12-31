//! The protocol state machine.
//!
//! There is one thread, because an evaluation takes milliseconds. Even `stop`
//! would come too late to change anything.

use rinchess_core::Game;
use rinchess_inference::Agent;
use rinchess_uci::command::{Command, Go};
use rinchess_uci::io::{Commands, complain, send};
use rinchess_uci::position::set_up;
use std::io::BufRead;
use std::num::NonZeroUsize;

const MAX_THREADS: usize = 256;

/// Runs a session until `quit` or the end of the input.
pub(crate) fn run(agent: Agent, input: impl BufRead) -> Result<(), String> {
    let mut commands = Commands::new(input);
    let mut session = Session {
        agent,
        game: Game::new(),
        waiting: None,
    };
    loop {
        match commands.next_command()? {
            Some(Command::Quit) | None => {
                session.stop();
                return Ok(());
            }
            Some(command) => session.execute(command)?,
        }
    }
}

struct Session {
    agent: Agent,
    game: Game,
    /// The answer to `go infinite`, which the protocol forbids before `stop`.
    waiting: Option<String>,
}

impl Session {
    fn execute(&mut self, command: Command) -> Result<(), String> {
        match command {
            Command::Uci => {
                let about = self.agent.about();
                send(&format!(
                    "id name RinChess {}-G{} ({})",
                    about.agent, about.completed, about.run
                ));
                send("id author the RinChess authors");
                send(&format!(
                    "option name Threads type spin default 1 min 1 max {MAX_THREADS}"
                ));
                send("uciok");
            }
            Command::IsReady => send("readyok"),
            Command::UciNewGame => {
                self.waiting = None;
                self.game = Game::new();
            }
            Command::SetOption { name, value } => self.set_option(&name, value.as_deref())?,
            Command::Position { fen, moves } => match set_up(fen.as_deref(), &moves) {
                Ok(game) => self.game = game,
                Err(message) => complain(&format!("position ignored: {message}")),
            },
            Command::Go(go) => self.go(&go)?,
            Command::Stop => self.stop(),
            Command::Quit => unreachable!("handled by the caller"),
        }
        Ok(())
    }

    fn set_option(&mut self, name: &str, value: Option<&str>) -> Result<(), String> {
        if self.waiting.is_some() {
            complain("options cannot be changed during a search");
            return Ok(());
        }
        if !name.eq_ignore_ascii_case("threads") {
            complain(&format!("unknown option {name:?}"));
            return Ok(());
        }
        let threads = value
            .and_then(|value| value.parse().ok())
            .filter(|threads: &NonZeroUsize| threads.get() <= MAX_THREADS);
        match threads {
            Some(threads) => self
                .agent
                .set_threads(threads)
                .map_err(|error| error.to_string()),
            None => {
                complain(&format!(
                    "option {name} must be between 1 and {MAX_THREADS}"
                ));
                Ok(())
            }
        }
    }

    fn go(&mut self, go: &Go) -> Result<(), String> {
        // Only one search can be answered. A GUI that did not stop the previous
        // one is no longer interested in it.
        self.waiting = None;
        for warning in &go.warnings {
            complain(warning);
        }
        let answer = format!("bestmove {}", self.choose()?);
        if go.infinite {
            self.waiting = Some(answer);
        } else {
            send(&answer);
        }
        Ok(())
    }

    /// Returns the move, after saying what the agent thinks of it.
    fn choose(&mut self) -> Result<String, String> {
        let seen = self.agent.observe(&self.game);
        let found = self
            .agent
            .evaluate(&[&seen])
            .map_err(|error| error.to_string())?;
        if let Some(best) = found[0].best {
            // Not a score, because nobody knows what a value is in centipawns.
            complain(&format!("value {}", found[0].values[best]));
            return Ok(seen.candidates[best].action.to_string());
        }
        // A game that ended as a draw may still have legal moves. If the GUI asks
        // for one anyway, it gets one.
        complain("the game is over, so the agent was not asked");
        let moves = self.game.position().legal_moves();
        Ok(moves
            .first()
            .map_or_else(|| "0000".to_owned(), ToString::to_string))
    }

    /// Answers a `go infinite` that waits.
    fn stop(&mut self) {
        if let Some(answer) = self.waiting.take() {
            send(&answer);
        }
    }
}
