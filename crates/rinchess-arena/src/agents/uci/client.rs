//! The conversation with a UCI engine.

use super::process::{EngineProcess, ReceiveError};
use super::protocol::{UciOption, is_move, merge_info};
use crate::agent::{
    Action, Agent, AgentDecision, AgentError, Budget, ClockState, FailureKind, GameContext,
    MoveInfo, MoveLimits,
};
use crate::config::{ProcessConfig, UciConfig};
use rinchess_core::{Color, Game};
use rinchess_search::SearchControl;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

const MAX_OPTIONS: usize = 1_000;
const MAX_MESSAGES: usize = 20;

/// The size and modification time of a file, to notice cheaply that it was
/// replaced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    length: u64,
    modified: Option<SystemTime>,
}

impl FileStamp {
    /// Reads the stamp of a file.
    ///
    /// # Errors
    ///
    /// Fails if the file does not exist or cannot be examined.
    pub fn of(path: &Path) -> Result<Self, AgentError> {
        let metadata = std::fs::metadata(path).map_err(|error| {
            AgentError::new(FailureKind::Startup, format!("{}: {error}", path.display()))
        })?;
        Ok(Self {
            length: metadata.len(),
            modified: metadata.modified().ok(),
        })
    }
}

/// An external engine.
///
/// # Lifecycle
///
/// [`start`](Self::start) runs the executable, waits for `uciok`, sets options,
/// and waits for `readyok`. Each game begins with `ucinewgame` and another
/// `isready`. Each move sends the complete game and waits for `bestmove`. When
/// the value is dropped, the engine is asked to quit and killed if it does not.
/// After any failure it is killed at once, since its state is unknown.
pub struct UciAgent {
    name: String,
    process: EngineProcess,
    timeouts: ProcessConfig,
    program: Option<String>,
    author: Option<String>,
    options: Vec<UciOption>,
    chosen: Vec<(String, String)>,
    skipped: Vec<String>,
    messages: Vec<String>,
    initial_fen: Option<String>,
}

impl UciAgent {
    /// Starts and configures an engine.
    ///
    /// # Errors
    ///
    /// Fails if the executable cannot be run, does not complete the handshake in
    /// time, or does not support a mandatory option.
    pub fn start(
        config: &UciConfig,
        timeouts: ProcessConfig,
        cancel: SearchControl,
    ) -> Result<Self, AgentError> {
        let process = EngineProcess::spawn(
            &config.command,
            &config.args,
            config.working_dir.as_deref(),
            cancel,
            Duration::from_millis(timeouts.stop_timeout_ms),
        )
        .map_err(|error| {
            let message = format!("cannot run {}: {error}", config.command.display());
            AgentError::new(FailureKind::Startup, message)
        })?;
        let mut agent = Self {
            name: config.name.clone(),
            process,
            timeouts,
            program: None,
            author: None,
            options: Vec::new(),
            chosen: Vec::new(),
            skipped: Vec::new(),
            messages: Vec::new(),
            initial_fen: None,
        };
        agent.handshake()?;
        agent.configure(config)?;
        agent.synchronize()?;
        Ok(agent)
    }

    /// Returns the name the engine gives itself.
    pub fn program(&self) -> Option<&str> {
        self.program.as_deref()
    }

    /// Returns the author the engine names.
    pub fn author(&self) -> Option<&str> {
        self.author.as_deref()
    }

    /// Returns the options the engine declared.
    pub fn options(&self) -> &[UciOption] {
        &self.options
    }

    /// Returns the optional settings that were not supported.
    pub fn skipped_options(&self) -> &[String] {
        &self.skipped
    }

    /// Returns what the engine said while it was configured. UCI engines cannot
    /// reject a setting, but some complain here.
    pub fn messages(&self) -> &[String] {
        &self.messages
    }

    /// Returns the value of every option: what was set, or else the declared
    /// default.
    pub fn effective_options(&self) -> BTreeMap<String, String> {
        let defaults = self
            .options
            .iter()
            .filter_map(|option| Some((option.name.clone(), option.default()?.to_owned())));
        defaults.chain(self.chosen.iter().cloned()).collect()
    }

    fn handshake(&mut self) -> Result<(), AgentError> {
        let timeout = Duration::from_millis(self.timeouts.startup_timeout_ms);
        let deadline = Instant::now() + timeout;
        self.process.send("uci");
        loop {
            let line = self.receive(deadline, "uciok", timeout)?;
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["uciok", ..] => return Ok(()),
                ["id", "name", name @ ..] => self.program = Some(bounded(&name.join(" "))),
                ["id", "author", author @ ..] => self.author = Some(bounded(&author.join(" "))),
                ["option", option @ ..] if self.options.len() < MAX_OPTIONS => {
                    self.options.extend(UciOption::parse(option));
                }
                // Banners and unknown messages must be ignored.
                _ => {}
            }
        }
    }

    fn configure(&mut self, config: &UciConfig) -> Result<(), AgentError> {
        let mandatory = config.options.0.iter().map(|setting| (setting, true));
        let optional = config
            .optional_options
            .0
            .iter()
            .map(|setting| (setting, false));
        for ((name, value), required) in mandatory.chain(optional) {
            let value = value.to_string();
            let option = self
                .options
                .iter()
                .find(|option| option.name.eq_ignore_ascii_case(name));
            let checked = match option {
                Some(option) => option.check(&value).map(|()| option.name.clone()),
                None => Err(format!("the engine has no option {name:?}")),
            };
            match checked {
                Ok(name) => {
                    self.process.send(&match value.as_str() {
                        "true" if self.is_button(&name) => format!("setoption name {name}"),
                        _ => format!("setoption name {name} value {value}"),
                    });
                    self.chosen.push((name, value));
                }
                Err(problem) if required => {
                    return Err(AgentError::new(FailureKind::Startup, problem));
                }
                Err(problem) => self.skipped.push(problem),
            }
        }
        Ok(())
    }

    fn is_button(&self, name: &str) -> bool {
        self.options
            .iter()
            .any(|option| option.name == name && option.kind == super::OptionKind::Button)
    }

    /// Waits until the engine has processed everything sent so far.
    fn synchronize(&mut self) -> Result<(), AgentError> {
        let timeout = Duration::from_millis(self.timeouts.ready_timeout_ms);
        let deadline = Instant::now() + timeout;
        self.process.send("isready");
        loop {
            let line = self.receive(deadline, "readyok", timeout)?;
            if line.split_whitespace().next() == Some("readyok") {
                return Ok(());
            }
            if let Some(message) = line.strip_prefix("info string ")
                && self.messages.len() < MAX_MESSAGES
            {
                self.messages.push(bounded(message));
            }
        }
    }

    /// Waits for a line during startup, where every failure has the same
    /// consequences.
    fn receive(
        &mut self,
        deadline: Instant,
        expected: &str,
        timeout: Duration,
    ) -> Result<String, AgentError> {
        self.process.receive(deadline).map_err(|error| {
            let error = match error {
                ReceiveError::Timeout => AgentError::new(
                    FailureKind::Startup,
                    format!("no {expected} within {} ms", timeout.as_millis()),
                ),
                other => self.lost(other),
            };
            self.process.kill();
            error
        })
    }

    /// Describes the end of the connection and collects the process.
    fn lost(&mut self, error: ReceiveError) -> AgentError {
        if error == ReceiveError::Cancelled {
            return AgentError::new(FailureKind::Cancelled, "interrupted");
        }
        let message = match self.process.wait(Duration::from_millis(500)) {
            Some(status) => format!("the engine ended unexpectedly ({status})"),
            None => "the engine closed its output".to_owned(),
        };
        self.process.kill();
        AgentError::new(FailureKind::Crash, message)
    }

    fn search(&mut self, game: &Game, limits: &MoveLimits) -> Result<AgentDecision, AgentError> {
        // Nothing sent before `go` can belong to this search.
        self.process.discard_output();
        self.process
            .send(&position_command(self.initial_fen.as_deref(), game));
        self.process
            .send(&go_command(limits.budget, game.position().side_to_move()));
        let mut info = MoveInfo::default();
        let mut deadline = Instant::now() + limits.watchdog;
        let mut was_stopped = false;
        let answer = loop {
            match self.process.receive(deadline) {
                Ok(line) => {
                    let words: Vec<&str> = line.split_whitespace().collect();
                    match words.as_slice() {
                        ["bestmove", rest @ ..] => {
                            break rest.first().copied().unwrap_or_default().to_owned();
                        }
                        ["info", rest @ ..] => merge_info(&mut info, rest),
                        _ => {}
                    }
                }
                Err(ReceiveError::Timeout) if !was_stopped => {
                    was_stopped = true;
                    self.process.send("stop");
                    deadline =
                        Instant::now() + Duration::from_millis(self.timeouts.stop_timeout_ms);
                }
                Err(ReceiveError::Timeout) => {
                    return Err(AgentError::new(
                        FailureKind::Unresponsive,
                        format!(
                            "no bestmove within {:?} and none after stop",
                            limits.watchdog
                        ),
                    ));
                }
                Err(error) => return Err(self.lost(error)),
            }
        };
        if was_stopped {
            return Err(AgentError::new(
                FailureKind::SearchTimeout,
                format!("no bestmove within {:?}, only after stop", limits.watchdog),
            ));
        }
        if !is_move(&answer) {
            let message = format!("bestmove {:?} is not a move", bounded(&answer));
            return Err(AgentError::new(FailureKind::Protocol, message));
        }
        match game.position().parse_uci(&answer) {
            Ok(mv) => Ok(AgentDecision {
                action: Action::Play(mv),
                info,
            }),
            Err(_) => Err(AgentError::new(
                FailureKind::IllegalMove,
                format!("illegal move {answer}"),
            )),
        }
    }
}

impl Agent for UciAgent {
    fn name(&self) -> &str {
        &self.name
    }

    fn new_game(&mut self, context: &GameContext<'_>) -> Result<(), AgentError> {
        self.initial_fen = context.initial_fen.map(str::to_owned);
        self.process.send("ucinewgame");
        self.synchronize()
    }

    fn decide(&mut self, game: &Game, limits: &MoveLimits) -> Result<AgentDecision, AgentError> {
        self.search(game, limits)
            .inspect_err(|_| self.process.kill())
    }

    fn diagnostics(&self) -> String {
        self.process.diagnostics()
    }
}

/// Describes the complete game, so that engines can recognize repetitions.
fn position_command(initial_fen: Option<&str>, game: &Game) -> String {
    let mut command = match initial_fen {
        Some(fen) => format!("position fen {fen}"),
        None => "position startpos".to_owned(),
    };
    let moves = game.moves();
    if moves.len() > 0 {
        command += " moves";
    }
    for mv in moves {
        let _ = write!(command, " {mv}");
    }
    command
}

fn go_command(budget: Budget, side: Color) -> String {
    match budget {
        Budget::Depth(depth) => format!("go depth {depth}"),
        Budget::Nodes(nodes) => format!("go nodes {nodes}"),
        Budget::Movetime(time) => format!("go movetime {}", time.as_millis().max(1)),
        Budget::Clock { own, opponent } => {
            let mut command = "go".to_owned();
            // An opponent without a clock is not mentioned.
            let clocks = match side {
                Color::White => [Some(own), opponent],
                Color::Black => [opponent, Some(own)],
            };
            for (name, clock) in ["w", "b"].into_iter().zip(clocks) {
                if let Some(ClockState { remaining, .. }) = clock {
                    let _ = write!(command, " {name}time {}", remaining.as_millis().max(1));
                }
            }
            for (name, clock) in ["w", "b"].into_iter().zip(clocks) {
                if let Some(ClockState { increment, .. }) = clock {
                    let _ = write!(command, " {name}inc {}", increment.as_millis());
                }
            }
            command
        }
    }
}

/// Limits text from an engine that ends up in records.
fn bounded(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).take(200).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_include_the_whole_game() {
        let mut game = Game::new();
        assert_eq!(position_command(None, &game), "position startpos");
        game.play_uci("e2e4").unwrap();
        game.play_uci("c7c5").unwrap();
        assert_eq!(
            position_command(None, &game),
            "position startpos moves e2e4 c7c5"
        );
        let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
        let mut game = Game::from_position(fen.parse().unwrap());
        game.play_uci("a7a8q").unwrap();
        assert_eq!(
            position_command(Some(fen), &game),
            format!("position fen {fen} moves a7a8q")
        );
    }

    #[test]
    fn budgets_become_go_commands() {
        let clock = |remaining, increment| ClockState {
            remaining: Duration::from_millis(remaining),
            increment: Duration::from_millis(increment),
        };
        let budget = Budget::Clock {
            own: clock(900, 10),
            opponent: Some(clock(800, 20)),
        };
        assert_eq!(
            go_command(budget, Color::White),
            "go wtime 900 btime 800 winc 10 binc 20"
        );
        assert_eq!(
            go_command(budget, Color::Black),
            "go wtime 800 btime 900 winc 20 binc 10"
        );
        let alone = Budget::Clock {
            own: clock(0, 0),
            opponent: None,
        };
        assert_eq!(go_command(alone, Color::Black), "go btime 1 binc 0");
        assert_eq!(go_command(Budget::Depth(5), Color::White), "go depth 5");
        assert_eq!(go_command(Budget::Nodes(7), Color::White), "go nodes 7");
        let movetime = Budget::Movetime(Duration::from_millis(100));
        assert_eq!(go_command(movetime, Color::White), "go movetime 100");
    }
}
