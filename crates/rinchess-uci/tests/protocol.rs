//! Sessions with the real executable. Every wait has a time limit, and the
//! process is killed when a test ends for any reason.

use rinchess_core::{Game, Position};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

/// Longer than anything here takes, even on a loaded machine.
const TIMEOUT: Duration = Duration::from_secs(20);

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
        let mut process = Command::new(env!("CARGO_BIN_EXE_rinchess"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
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

    /// Returns all lines up to the first that starts with `prefix`.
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

    /// Returns all output until the engine has worked off its commands.
    fn synchronize(&mut self) -> Vec<String> {
        self.send("isready");
        let mut lines = self.read_until("readyok");
        lines.pop();
        lines
    }

    /// Runs a search and checks everything it reports.
    fn search(&mut self, game: &Game, go: &str) -> Search {
        self.send(go);
        let lines = self.read_until("bestmove");
        Search::check(game, &lines)
    }

    /// Closes the input and waits for a clean exit.
    fn finish(mut self) -> Vec<String> {
        self.input = None;
        self.wait()
    }

    fn wait(mut self) -> Vec<String> {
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
        assert!(self.process.wait().unwrap().success());
        lines
    }
}

struct Search {
    best_move: String,
    depth: u32,
    nodes: u64,
    score: String,
}

impl Search {
    /// Parses a search report and verifies that every move in it is legal.
    fn check(game: &Game, lines: &[String]) -> Self {
        let (last, infos) = lines.split_last().unwrap();
        let mut search = Self {
            best_move: last.strip_prefix("bestmove ").unwrap().to_owned(),
            depth: 0,
            nodes: 0,
            score: String::new(),
        };
        let mut first_of_line = None;
        for info in infos.iter().filter(|line| !line.starts_with("info string")) {
            let words: Vec<_> = info.split(' ').collect();
            assert_eq!(words[0], "info", "{info}");
            let field = |name: &str| words.iter().position(|&word| word == name);
            let number = |name| words[field(name).unwrap() + 1].parse::<u64>().unwrap();
            let depth = number("depth") as u32;
            assert!(depth > search.depth || depth == 0, "{info}");
            search.depth = depth;
            let score = field("score").unwrap();
            search.score = words[score + 1..score + 3].join(" ");
            if depth == 0 {
                continue; // The game is over.
            }
            search.nodes = number("nodes");
            assert!(number("seldepth") >= 1 && number("hashfull") <= 1000);
            let _ = (number("nps"), number("time"));

            let line = &words[field("pv").unwrap() + 1..];
            let mut game = game.clone();
            for mv in line {
                game.play_uci(mv)
                    .unwrap_or_else(|error| panic!("{info}: {mv}: {error}"));
            }
            first_of_line = Some(line[0].to_owned());
        }
        if search.best_move == "0000" {
            assert!(!game.position().has_legal_moves());
        } else {
            game.position().parse_uci(&search.best_move).unwrap();
        }
        if let Some(first) = first_of_line {
            assert_eq!(search.best_move, first);
        }
        search
    }
}

fn game(moves: &str) -> Game {
    let mut game = Game::new();
    for mv in moves.split_whitespace() {
        game.play_uci(mv).unwrap();
    }
    game
}

#[test]
fn nothing_is_printed_before_the_handshake() {
    let mut engine = Engine::start();
    assert!(
        engine
            .output
            .recv_timeout(Duration::from_millis(100))
            .is_err()
    );
    engine.send("uci");
    let lines = engine.read_until("uciok");
    assert!(lines[0].starts_with("id name RinChess"));
    assert!(lines[1].starts_with("id author"));
    for name in [
        "Hash type spin",
        "Clear Hash type button",
        "Move Overhead type spin",
    ] {
        let prefix = format!("option name {name}");
        assert!(lines.iter().any(|line| line.starts_with(&prefix)), "{name}");
    }
    assert!(!lines.iter().any(|line| line.contains("Ponder")));
    assert!(engine.synchronize().is_empty());
}

#[test]
fn the_example_session_works() {
    let mut engine = Engine::start();
    for command in [
        "uci",
        "isready",
        "ucinewgame",
        "position startpos moves e2e4 e7e5",
    ] {
        engine.send(command);
    }
    engine.read_until("readyok");
    let search = engine.search(&game("e2e4 e7e5"), "go depth 5");
    assert_eq!(search.depth, 5);
    engine.send("quit");
    assert!(engine.wait().is_empty());
}

#[test]
fn positions_can_be_given_as_fen_with_moves() {
    let mut engine = Engine::start();
    let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
    engine.send(&format!("position fen {fen}"));
    let start = Game::from_position(Position::from_fen(fen).unwrap());
    let search = engine.search(&start, "go depth 4");
    assert_eq!(search.best_move, "a7a8q");

    engine.send(&format!("position fen {fen} moves a7a8q"));
    let mut next = start;
    next.play_uci("a7a8q").unwrap();
    assert_eq!(engine.search(&next, "go depth 4").depth, 4);
}

#[test]
fn node_limits_are_exact_and_reproducible() {
    let mut engine = Engine::start();
    let start = Game::new();
    let run = |engine: &mut Engine| {
        engine.send("ucinewgame");
        let search = engine.search(&start, "go nodes 30000");
        (search.best_move, search.depth, search.nodes, search.score)
    };
    let first = run(&mut engine);
    assert!(first.1 >= 3 && first.2 <= 30_000);
    assert_eq!(run(&mut engine), first);
}

#[test]
fn time_limits_end_the_search() {
    let mut engine = Engine::start();
    engine.synchronize();
    for go in [
        "go movetime 100",
        "go movetime 1",
        "go wtime 1000 btime 1000 winc 0 binc 0",
        "go wtime 300 btime 300 movestogo 1",
        "go wtime 5 btime 5",
        "go wtime 0 btime 0",
        "go wtime -20 btime -20",
    ] {
        let start = Instant::now();
        engine.search(&Game::new(), go);
        assert!(start.elapsed() < Duration::from_secs(2), "{go}");
    }
}

#[test]
fn infinite_searches_wait_for_stop() {
    let mut engine = Engine::start();
    // A mate in one is solved at once, but must not be reported early.
    let fen = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1";
    engine.send(&format!("position fen {fen}"));
    engine.send("go infinite");
    // The engine answers while searching.
    let mut lines = engine.synchronize();
    std::thread::sleep(Duration::from_millis(100));
    lines.extend(engine.synchronize());
    assert!(!lines.iter().any(|line| line.starts_with("bestmove")));
    engine.send("stop");
    lines.extend(engine.read_until("bestmove"));
    let game = Game::from_position(Position::from_fen(fen).unwrap());
    let search = Search::check(&game, &lines);
    assert_eq!(
        (search.best_move.as_str(), search.score.as_str()),
        ("d1d8", "mate 1")
    );
}

#[test]
fn an_infinite_search_of_a_finished_game_waits_too() {
    let mut engine = Engine::start();
    engine.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    engine.send("go infinite");
    std::thread::sleep(Duration::from_millis(50));
    let early = engine.synchronize();
    assert!(!early.iter().any(|line| line.starts_with("bestmove")));
    engine.send("stop");
    assert_eq!(
        engine.read_until("bestmove").last().unwrap(),
        "bestmove 0000"
    );
}

#[test]
fn every_search_is_answered_once_and_in_order() {
    let mut engine = Engine::start();
    let mut moves = String::new();
    for _ in 0..12 {
        engine.send(&format!("position startpos moves {moves}"));
        engine.send("go infinite");
        engine.send("stop");
        // The next command arrives before the answer.
        let game = game(&moves);
        let lines = engine.read_until("bestmove");
        let search = Search::check(&game, &lines);
        moves += &format!(" {}", search.best_move);
    }
    assert!(engine.synchronize().is_empty());
}

#[test]
fn a_new_search_replaces_an_unfinished_one() {
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.synchronize();
    let fen = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1";
    engine.send(&format!("position fen {fen}"));
    engine.send("go depth 3");
    // Skip progress reports the first search made before it was replaced.
    let lines = engine.read_until("bestmove");
    assert_eq!(lines.last().unwrap(), "bestmove a7a8q");
    // There is no second answer.
    assert!(engine.synchronize().is_empty());
}

#[test]
fn a_stopped_search_is_answered_before_the_next() {
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.send("stop");
    engine.send("position startpos moves e2e4");
    engine.send("go depth 2");
    let first = engine.read_until("bestmove");
    let second = engine.read_until("bestmove");
    // White's moves are illegal in the second position and vice versa.
    Search::check(&Game::new(), &first);
    assert_eq!(Search::check(&game("e2e4"), &second).depth, 2);
}

#[test]
fn unexpected_commands_are_harmless() {
    let mut engine = Engine::start();
    for command in [
        "",
        "   ",
        "stop",
        "stop",
        "nonsense",
        "go2",
        "position",
        "position startpos moves e2e5",
        "position fen 8/8/8/8/8/8/8/8 w - - 0 1",
        "position fen x",
        "setoption",
        "setoption name Hash value 0",
        "setoption name Hash value -3",
        "setoption name Hash value 99999999999999999999",
        "setoption name Ponder value true",
        "setoption name Search Config value alpha_beta=false",
        "\u{0}\u{1}\u{7f} é",
    ] {
        engine.send(command);
    }
    engine
        .input
        .as_mut()
        .unwrap()
        .write_all(b"\xff\xfe\xfd\n")
        .unwrap();
    let lines = engine.synchronize();
    assert!(
        lines.iter().all(|line| line.starts_with("info string")),
        "{lines:#?}"
    );
    assert!(lines.iter().any(|line| line.contains("Ponder")));
    // The position is still the initial one.
    let search = engine.search(&Game::new(), "go depth x nodes 1000 frobnicate");
    assert!(search.depth >= 1);
}

#[test]
fn options_take_effect() {
    let mut engine = Engine::start();
    engine.send("setoption name Hash value 1");
    assert!(engine.synchronize().is_empty());
    let nodes = |engine: &mut Engine| {
        engine.send("setoption name Clear Hash");
        engine.search(&Game::new(), "go depth 4").nodes
    };
    let full = nodes(&mut engine);
    assert_eq!(
        nodes(&mut engine),
        full,
        "a cleared table gives the same search"
    );
    // Without clearing, the table shortens the same search.
    assert!(engine.search(&Game::new(), "go depth 4").nodes < full);

    engine.send("setoption name Search Preset value alpha-beta");
    let plain = nodes(&mut engine);
    assert!(plain > full);
    engine.send("setoption name Search Config value order_captures=true");
    assert_ne!(nodes(&mut engine), plain);

    engine.send("setoption name Evaluator value material");
    engine.send("setoption name Search Preset value full");
    engine.send("position fen 4k3/8/8/8/8/8/8/4K2R w - - 0 1");
    let rook = Position::from_fen("4k3/8/8/8/8/8/8/4K2R w - - 0 1").unwrap();
    let search = engine.search(&Game::from_position(rook), "go depth 2");
    assert_eq!(search.score, "cp 500");
}

#[test]
fn options_are_refused_during_a_search() {
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.send("setoption name Hash value 2");
    let lines = engine.synchronize();
    assert!(lines.iter().any(|line| line.contains("during a search")));
    engine.send("stop");
    engine.read_until("bestmove");
}

#[test]
fn every_go_is_answered_without_iterative_deepening() {
    let mut engine = Engine::start();
    engine.send("setoption name Search Preset value alpha-beta");
    engine.search(&Game::new(), "go movetime 50");
}

#[test]
fn finished_games_have_no_move() {
    let mut engine = Engine::start();
    for (fen, score) in [
        ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "mate 0"),
        ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "cp 0"),
    ] {
        engine.send(&format!("position fen {fen}"));
        let game = Game::from_position(Position::from_fen(fen).unwrap());
        let search = engine.search(&game, "go depth 5");
        assert_eq!(search.best_move, "0000");
        assert_eq!(search.score, score);
    }
}

#[test]
fn drawn_positions_with_legal_moves_still_get_a_move() {
    let mut engine = Engine::start();
    let fen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
    engine.send(&format!("position fen {fen}"));
    let game = Game::from_position(Position::from_fen(fen).unwrap());
    assert_ne!(engine.search(&game, "go depth 5").best_move, "0000");
}

#[test]
fn claimable_draws_are_announced() {
    let mut engine = Engine::start();
    let fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
    let moves = "a1b1 e8d8 b1a1 d8e8 a1b1 e8d8 b1a1";
    engine.send(&format!("position fen {fen} moves {moves}"));
    engine.send("go depth 3");
    let lines = engine.read_until("bestmove");
    assert_eq!(lines.last().unwrap(), "bestmove d8e8");
    assert!(
        lines
            .iter()
            .any(|line| line.contains("draw can be claimed with d8e8"))
    );
}

#[test]
fn a_new_game_forgets_the_old_one() {
    let mut engine = Engine::start();
    let fresh = engine.search(&Game::new(), "go depth 5").nodes;
    engine.send("position startpos moves e2e4");
    engine.search(&game("e2e4"), "go depth 5");
    engine.send("ucinewgame");
    assert_eq!(engine.search(&Game::new(), "go depth 5").nodes, fresh);
}

#[test]
fn the_engine_exits_when_told_or_abandoned() {
    // `quit` during a search.
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.send("quit");
    let lines = engine.wait();
    assert!(
        lines
            .last()
            .is_some_and(|line| line.starts_with("bestmove"))
    );
    // The input ends during an infinite search.
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.finish();
    // The input ends during a finite search, which is completed.
    let mut engine = Engine::start();
    engine.send("go depth 4");
    let lines = engine.finish();
    assert!(lines.iter().any(|line| line.starts_with("info depth 4 ")));
    assert!(lines.last().unwrap().starts_with("bestmove"));
}
