//! The command line of RinChess Arena.
//!
//! Progress and problems go to standard error, results to standard output.

mod cli;

use std::process::ExitCode;

fn main() -> ExitCode {
    let arguments = std::env::args().skip(1).collect();
    match cli::execute(arguments) {
        Ok(status) => ExitCode::from(status as u8),
        Err(error) => {
            eprintln!("rinchess-arena: {}", error.message);
            ExitCode::from(error.status as u8)
        }
    }
}
