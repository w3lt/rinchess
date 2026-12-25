//! A UCI engine that misbehaves on request, for tests only.
//!
//! The first argument names the behavior. Moves are the first legal one, so
//! games between well-behaved instances are deterministic.

use rinchess_core::{Game, Position};
use std::io::{BufRead, Write};
use std::time::Duration;

fn say(line: &str) {
    let mut output = std::io::stdout().lock();
    if writeln!(output, "{line}")
        .and_then(|()| output.flush())
        .is_err()
    {
        // The arena is gone or has closed the pipe.
        std::process::exit(0);
    }
}

fn hang() -> ! {
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let behavior = arguments.next().unwrap_or_default();
    let parameter = arguments.next().unwrap_or_default();
    let is = |name: &str| behavior == name;
    if is("exit-at-once") {
        eprintln!("cannot open the network file");
        std::process::exit(3);
    }
    if is("flood-stderr") {
        for i in 0..200_000 {
            eprintln!("debug line {i}");
        }
    }
    let mut game = Game::new();
    let mut searches = 0;
    let mut late_answer = None;
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { return };
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.first().copied().unwrap_or_default() {
            "uci" => {
                if is("no-uciok") {
                    continue;
                }
                if is("garbage") {
                    say("");
                    say("Welcome! uciok is a word I like");
                    say("option name Broken type");
                    say("info score cp");
                    let mut output = std::io::stdout().lock();
                    let _ = output.write_all(b"\xff\xfe\x00 binary\n");
                    let _ = output.write_all(&vec![b'z'; 1 << 20]);
                    let _ = output.write_all(b"\n");
                }
                say("id name Mock 1.0");
                say("id author the tests");
                say("option name Hash type spin default 16 min 1 max 1024");
                say("option name Style type combo default Solid var Solid var Risky");
                say("option name Threads type spin default 1 min 1 max 1");
                say("uciok");
            }
            "isready" if is("no-readyok") => {}
            "isready" => {
                if is("complains") {
                    say("info string Style is only a suggestion");
                }
                say("readyok");
            }
            "ucinewgame" if is("dies-on-new-game") => std::process::exit(4),
            "position" => game = position(&words),
            "go" => {
                searches += 1;
                let mv = game
                    .position()
                    .legal_moves()
                    .first()
                    .map(ToString::to_string);
                let best = format!("bestmove {}", mv.unwrap_or_else(|| "0000".to_owned()));
                // Misbehaves from the third search on, so that a game is under
                // way.
                if searches < 3 {
                    say(&best);
                    continue;
                }
                match behavior.as_str() {
                    "illegal" => say("bestmove e2e5"),
                    "malformed" => say("bestmove castle!"),
                    "no-move" => say("bestmove"),
                    "crash" => {
                        eprintln!("assertion failed: depth < MAX");
                        std::process::abort();
                    }
                    "closes-output" => std::process::exit(0),
                    "hang" => hang(),
                    "ignores-stop" => {}
                    "waits-for-stop" => late_answer = Some(best),
                    "flood" => loop {
                        say("info depth 1 score cp 1 nodes 1 pv e2e4");
                    },
                    "chatty" => {
                        for i in 0..20_000 {
                            say(&format!("info depth 3 seldepth 4 score cp {i} nodes {i}"));
                        }
                        say(&best);
                    }
                    "slow" => {
                        let millis = parameter.parse().unwrap_or(100);
                        std::thread::sleep(Duration::from_millis(millis));
                        say(&best);
                    }
                    _ => {
                        say("info depth 5 score cp 13 nodes 1000 time 1 pv e2e4");
                        say(&best);
                        if is("answers-twice") {
                            say("bestmove a1a1");
                        }
                    }
                }
            }
            "stop" => {
                if let Some(answer) = late_answer.take() {
                    say(&answer);
                }
            }
            "quit" if is("ignores-quit") => hang(),
            "quit" => return,
            _ => {}
        }
    }
    if is("ignores-quit") {
        hang();
    }
}

fn position(words: &[&str]) -> Game {
    let moves = words
        .iter()
        .position(|&word| word == "moves")
        .unwrap_or(words.len());
    let mut game = match words.get(1) {
        Some(&"fen") => Position::from_fen(&words[2..moves].join(" "))
            .map(Game::from_position)
            .expect("the arena sends valid positions"),
        _ => Game::new(),
    };
    for mv in words.iter().skip(moves + 1) {
        game.play_uci(mv).expect("the arena sends legal moves");
    }
    game
}
