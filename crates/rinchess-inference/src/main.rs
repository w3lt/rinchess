//! A trained agent as a UCI executable.
//!
//! Protocol messages go to standard output and diagnostics to standard error.

mod session;

use rinchess_inference::{Agent, Options};
use std::path::Path;
use std::process::ExitCode;

const HELP: &str = "\
Plays a trained agent with the protocol UCI.

    rinchess-agent <FILE>

FILE is written by training/examples/export_agent.py. Every move is one
evaluation of the network without any search, so limits of time, depth, and
nodes change nothing.
";

fn main() -> ExitCode {
    let mut arguments = std::env::args_os().skip(1);
    let (Some(file), None) = (arguments.next(), arguments.next()) else {
        eprint!("{HELP}");
        return ExitCode::from(2);
    };
    if file == "--help" || file == "-h" {
        print!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let path = Path::new(&file);
    let result = Agent::load(path, Options::default())
        .map_err(|error| format!("{}: {error}", path.display()))
        .and_then(|agent| session::run(agent, std::io::stdin().lock()));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rinchess-agent: {error}");
            ExitCode::FAILURE
        }
    }
}
