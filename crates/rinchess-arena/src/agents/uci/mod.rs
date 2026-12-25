//! External engines that speak the Universal Chess Interface.
//!
//! - `process` runs the executable and moves lines without ever blocking.
//! - `protocol` interprets single lines.
//! - [`UciAgent`] implements the conversation.

mod client;
mod process;
mod protocol;

pub use client::{FileStamp, UciAgent};
pub use protocol::{OptionKind, UciOption};
