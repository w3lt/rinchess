//! Sessions with the real executable. Every wait has a time limit, and the
//! process is killed when a test ends for any reason.

mod common;

use common::{Scratch, VALUE_LIMIT, cases, data};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

/// Longer than anything here takes, even on a loaded machine.
const TIMEOUT: Duration = Duration::from_secs(60);

struct Engine {
    process: Child,
    input: Option<ChildStdin>,
    output: Receiver<String>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

impl Engine {
    fn start() -> Self {
        Self::play(&data("tiny.onnx"))
    }

    fn play(file: &Path) -> Self {
        let mut process = Command::new(env!("CARGO_BIN_EXE_rinchess-agent"))
            .arg(file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = process.stdout.take().unwrap();
        let (sender, output) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                if sender.send(line.unwrap()).is_err() {
                    break;
                }
            }
        });
        Self {
            input: process.stdin.take(),
            process,
            output,
        }
    }

    fn send(&mut self, command: &str) {
        writeln!(self.input.as_mut().unwrap(), "{command}").unwrap();
    }

    /// Returns all output until the engine has worked off its commands.
    fn synchronize(&mut self) -> Vec<String> {
        self.send("isready");
        let mut lines = self.read_until("readyok");
        lines.pop();
        lines
    }

    fn read_until(&mut self, prefix: &str) -> Vec<String> {
        let deadline = Instant::now() + TIMEOUT;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.output.recv_timeout(left) {
                Ok(line) => {
                    let done = line.starts_with(prefix);
                    lines.push(line);
                    if done {
                        return lines;
                    }
                }
                Err(error) => panic!("{error} waiting for {prefix:?} after {lines:#?}"),
            }
        }
    }

    /// Closes the input and returns the rest of the output, the exit status, and
    /// the diagnostics.
    fn finish(mut self) -> (Vec<String>, ExitStatus, String) {
        self.input = None;
        let deadline = Instant::now() + TIMEOUT;
        let mut lines = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.output.recv_timeout(left) {
                Ok(line) => lines.push(line),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => panic!("the engine does not exit"),
            }
        }
        let mut errors = String::new();
        let mut stderr = self.process.stderr.take().unwrap();
        stderr.read_to_string(&mut errors).unwrap();
        (lines, self.process.wait().unwrap(), errors)
    }
}

#[test]
fn it_introduces_the_agent() {
    let mut engine = Engine::start();
    let early = engine.output.recv_timeout(Duration::from_millis(300));
    assert!(early.is_err(), "it must wait for the first command");
    engine.send("uci");
    assert_eq!(
        engine.read_until("uciok"),
        [
            "id name RinChess tiny-G50 (fixture)",
            "id author the RinChess authors",
            "option name Threads type spin default 1 min 1 max 256",
            "uciok"
        ]
    );
    let (lines, status, errors) = engine.finish();
    assert!(
        lines.is_empty() && status.success() && errors.is_empty(),
        "{errors}"
    );
}

#[test]
fn it_plays_what_pytorch_chooses() {
    let mut engine = Engine::start();
    for (case, go) in cases().iter().zip(
        [
            "go",
            "go movetime 1",
            "go depth 9",
            "go wtime 5 btime 5",
            "go nodes 1",
        ]
        .iter()
        .cycle(),
    ) {
        engine.send(&case.command());
        engine.send(go);
        let lines = engine.read_until("bestmove");
        let [value, answer] = &lines[..] else {
            panic!("{lines:?}");
        };
        assert_eq!(answer, &format!("bestmove {}", case.best), "{}", case.moves);
        let value: f32 = value
            .strip_prefix("info string value ")
            .unwrap()
            .parse()
            .unwrap();
        let best = case
            .actions
            .split(' ')
            .position(|mv| mv == case.best)
            .unwrap();
        assert!(
            (value - case.values[best]).abs() <= VALUE_LIMIT,
            "{}",
            case.moves
        );
    }
}

#[test]
fn an_infinite_search_waits_for_stop() {
    let mut engine = Engine::start();
    let answers = |lines: &[String]| lines.iter().filter(|l| l.starts_with("bestmove")).count();
    engine.send("go infinite");
    engine.send("position startpos moves e2e4");
    engine.send("setoption name Threads value 2");
    let lines = engine.synchronize();
    assert_eq!(answers(&lines), 0, "{lines:?}");
    assert!(lines.iter().any(|line| line.contains("cannot be changed")));
    engine.send("stop");
    engine.send("stop");
    assert_eq!(
        engine.synchronize(),
        [format!("bestmove {}", cases()[0].best)]
    );

    // Another search replaces one that was not stopped.
    engine.send("go infinite");
    engine.send("go infinite");
    engine.send("go");
    assert_eq!(answers(&engine.synchronize()), 1);
    engine.send("stop");
    assert!(engine.synchronize().is_empty());

    // The end of the input is like `quit`, and both answer what waits.
    engine.send("go infinite");
    let (lines, status, _) = engine.finish();
    assert!(answers(&lines) == 1 && status.success());
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.send("quit");
    let (lines, status, _) = engine.finish();
    assert!(answers(&lines) == 1 && status.success());
}

#[test]
fn finished_games() {
    let mut engine = Engine::start();
    for (position, expected) in [
        ("startpos moves f2f3 e7e5 g2g4 d8h4", "bestmove 0000"),
        ("fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "bestmove 0000"),
    ] {
        engine.send(&format!("position {position}"));
        engine.send("go");
        assert_eq!(engine.read_until("bestmove").last().unwrap(), expected);
    }
    // A dead position has legal moves, and some GUIs play on.
    engine.send("position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    engine.send("go");
    let lines = engine.read_until("bestmove");
    assert!(lines[0].contains("the game is over"), "{lines:?}");
    assert!(lines[1].starts_with("bestmove e1"), "{lines:?}");
    engine.send("position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1 moves e1e2");
    engine.send("go");
    assert!(engine.read_until("bestmove")[1].starts_with("bestmove e8"));
}

#[test]
fn unexpected_commands_are_harmless() {
    let mut engine = Engine::start();
    for (command, reason) in [
        ("frobnicate", "unknown command"),
        ("position startpos moves e2e5", "position ignored"),
        ("position fen nonsense", "position ignored"),
        ("setoption name Hash value 16", "unknown option"),
        ("setoption name Threads value 0", "between 1 and 256"),
        ("setoption name Threads value 257", "between 1 and 256"),
        ("setoption name Threads", "between 1 and 256"),
    ] {
        engine.send(command);
        let lines = engine.synchronize();
        assert!(
            lines.len() == 1 && lines[0].contains(reason),
            "{command}: {lines:?}"
        );
    }
    engine.send("setoption name threads value 2");
    engine.send("ucinewgame");
    assert!(engine.synchronize().is_empty());
    engine.send("go ponder searchmoves a2a3");
    let lines = engine.read_until("bestmove");
    assert_eq!(lines.len(), 4, "{lines:?}");
    assert_eq!(lines[3], format!("bestmove {}", cases()[0].best));
}

#[test]
fn a_file_that_cannot_be_played_ends_the_program() {
    let other = Scratch::patched("engine", "\"version\": 1", "\"version\": 2");
    let missing = Path::new("/nowhere/a.onnx");
    for (file, reason) in [(&*other.0, "its format is"), (missing, "cannot be read")] {
        let (lines, status, errors) = Engine::play(file).finish();
        assert!(lines.is_empty(), "{lines:?}");
        assert_eq!(status.code(), Some(1));
        assert!(errors.contains(reason), "{errors}");
        assert!(errors.contains(&*file.to_string_lossy()), "{errors}");
    }
    let program = env!("CARGO_BIN_EXE_rinchess-agent");
    let help = Command::new(program).arg("--help").output().unwrap();
    assert!(help.status.success() && help.stdout.starts_with(b"Plays a trained agent"));
    let nothing = Command::new(program).output().unwrap();
    assert_eq!(nothing.status.code(), Some(2));
}
