//! Taking arguments apart.

use super::CliError;
use std::path::PathBuf;
use std::str::FromStr;

/// The arguments of one command. Each is taken once; what remains is an error.
pub(super) struct Arguments(pub(super) Vec<String>);

impl Arguments {
    /// Takes a flag and returns whether it was given.
    pub(super) fn flag(&mut self, name: &str) -> bool {
        let index = self.0.iter().position(|argument| argument == name);
        index.map(|index| self.0.remove(index)).is_some()
    }

    /// Takes an option with its value.
    pub(super) fn option<T: FromStr>(&mut self, name: &str) -> Result<Option<T>, CliError> {
        let Some(index) = self.0.iter().position(|argument| argument == name) else {
            return Ok(None);
        };
        if index + 1 >= self.0.len() {
            return Err(CliError::usage(format!("{name} needs a value")));
        }
        self.0.remove(index);
        let value = self.0.remove(index);
        match value.parse() {
            Ok(value) => Ok(Some(value)),
            Err(_) => Err(CliError::usage(format!(
                "{value:?} is not a valid value for {name}"
            ))),
        }
    }

    /// Takes the only positional argument. Must be called last.
    pub(super) fn path(self, what: &str) -> Result<PathBuf, CliError> {
        if let Some(unknown) = self.0.iter().find(|argument| argument.starts_with('-')) {
            return Err(CliError::usage(format!("unknown option {unknown}")));
        }
        match <[String; 1]>::try_from(self.0) {
            Ok([path]) => Ok(path.into()),
            Err(_) => Err(CliError::usage(format!("expected exactly one {what}"))),
        }
    }
}
