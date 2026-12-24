//! The RinChess engine as a UCI executable.
//!
//! The program is silent until a GUI talks to it. Protocol messages go to
//! standard output and diagnostics to standard error.

mod command;
mod options;
mod report;
mod session;
mod worker;

use std::process::ExitCode;

fn main() -> ExitCode {
    match session::run(std::io::stdin().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rinchess: {error}");
            ExitCode::FAILURE
        }
    }
}
