//! Reading commands and writing messages.

use crate::command::{self, Command};
use std::io::{self, BufRead, Write};

/// Writes one protocol message and flushes it, since GUIs wait for it.
///
/// If the GUI is gone there is nobody left to talk to. That is not an error
/// here: the session ends when it finds its input closed.
pub fn send(message: &str) {
    let mut output = io::stdout().lock();
    let _ = writeln!(output, "{message}").and_then(|()| output.flush());
}

/// Reports a problem with a command in a way that GUIs show or ignore.
pub fn complain(message: &str) {
    send(&format!("info string {message}"));
}

/// The commands of a GUI, one per line.
#[derive(Debug)]
pub struct Commands<R> {
    input: R,
    line: Vec<u8>,
}

impl<R: BufRead> Commands<R> {
    /// Reads commands from here.
    pub fn new(input: R) -> Self {
        Self {
            input,
            line: Vec::new(),
        }
    }

    /// Waits for the next command. Returns `Ok(None)` at the end of the input.
    /// Lines that mean nothing are reported and skipped.
    ///
    /// # Errors
    ///
    /// Fails if the input cannot be read.
    pub fn next_command(&mut self) -> Result<Option<Command>, String> {
        loop {
            self.line.clear();
            match self.input.read_until(b'\n', &mut self.line) {
                Ok(0) => return Ok(None),
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(format!("cannot read commands: {error}")),
            }
            // Invalid UTF-8 cannot be part of a valid command.
            match command::parse(&String::from_utf8_lossy(&self.line)) {
                Ok(Some(command)) => return Ok(Some(command)),
                Ok(None) => {}
                Err(message) => complain(&message),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_that_mean_nothing_are_skipped() {
        let mut commands = Commands::new(&b"\nuci\r\n\xff\xfe\nfrobnicate\n\n go depth 3"[..]);
        assert_eq!(commands.next_command(), Ok(Some(Command::Uci)));
        let Ok(Some(Command::Go(go))) = commands.next_command() else {
            panic!("the last line needs no line break");
        };
        assert_eq!(go.depth, Some(3));
        assert_eq!(commands.next_command(), Ok(None));
        assert_eq!(commands.next_command(), Ok(None));
    }

    #[test]
    fn broken_input_is_an_error() {
        struct Broken(bool);
        impl io::Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                let kind = if std::mem::take(&mut self.0) {
                    io::ErrorKind::Interrupted
                } else {
                    io::ErrorKind::BrokenPipe
                };
                Err(kind.into())
            }
        }
        let mut commands = Commands::new(io::BufReader::new(Broken(true)));
        let error = commands.next_command().unwrap_err();
        assert!(error.starts_with("cannot read commands"), "{error}");
    }
}
