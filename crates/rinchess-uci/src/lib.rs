//! What every UCI engine of RinChess needs: commands, messages, and positions.
//!
//! The executable `rinchess` plays with the classical search. `rinchess-agent`
//! of `rinchess-inference` plays trained agents. Both read and write UCI with
//! this library, so they understand the same commands.
//!
//! ```
//! use rinchess_uci::command::{Command, parse};
//! use rinchess_uci::position::set_up;
//!
//! let command = parse("position startpos moves e2e4 e7e5").unwrap();
//! let Some(Command::Position { fen, moves }) = command else {
//!     panic!("another command");
//! };
//! let game = set_up(fen.as_deref(), &moves).unwrap();
//! assert_eq!(game.position().fullmove_number(), 2);
//! ```

pub mod command;
pub mod io;
pub mod position;
