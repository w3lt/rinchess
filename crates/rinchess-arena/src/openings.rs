//! Opening suites: the positions from which games start.

use crate::digest::sha256_hex;
use rinchess_core::{DrawClaim, Game, Position};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;

/// The version of the suite format this crate reads.
pub const SUITE_SCHEMA_VERSION: u32 = 1;

/// The FEN of the initial position.
pub const INITIAL_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// A start of a game: a position and the moves played from it.
///
/// The moves belong to the game, so they count for repetitions and appear in
/// exported games. A FEN alone cannot tell which positions occurred before it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Opening {
    /// Unique within the suite, and stored with every game.
    pub id: String,
    /// The usual name.
    pub name: String,
    /// A keyword such as `open` or `gambit`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// The position before the first move, or the initial position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fen: Option<String>,
    /// Moves in UCI notation, separated by spaces.
    #[serde(default)]
    pub moves: String,
}

impl Opening {
    /// Returns the game after the opening moves.
    ///
    /// # Errors
    ///
    /// Describes why the position or a move is invalid.
    pub fn game(&self) -> Result<Game, String> {
        let position = match &self.fen {
            Some(fen) => Position::from_fen(fen).map_err(|error| error.to_string())?,
            None => Position::startpos(),
        };
        let mut game = Game::from_position(position);
        for text in self.moves.split_whitespace() {
            game.play_uci(text)
                .map_err(|error| format!("{text}: {error}"))?;
        }
        Ok(game)
    }

    /// Returns the position before the first opening move.
    pub fn initial_fen(&self) -> &str {
        self.fen.as_deref().unwrap_or(INITIAL_FEN)
    }

    /// Returns whether a draw can be claimed before anyone has moved.
    pub fn is_claimable_draw(&self) -> bool {
        self.game().is_ok_and(|game| {
            [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule]
                .into_iter()
                .any(|claim| game.can_claim_draw(claim))
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SuiteFile {
    schema_version: u32,
    name: String,
    #[serde(default, rename = "description")]
    _description: Option<String>,
    #[serde(rename = "opening")]
    openings: Vec<Opening>,
}

/// A validated collection of openings.
#[derive(Clone, Debug)]
pub struct OpeningSuite {
    /// The name given in the file.
    pub name: String,
    /// The checksum of the file.
    pub sha256: String,
    /// The openings in file order.
    pub openings: Vec<Opening>,
    /// Things that are allowed but may surprise.
    pub warnings: Vec<String>,
}

/// Why a suite cannot be used. Lists every problem that was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuiteError {
    /// One message per problem.
    pub problems: Vec<String>,
}

impl fmt::Display for SuiteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.problems.join("\n"))
    }
}

impl std::error::Error for SuiteError {}

impl OpeningSuite {
    /// Returns the suite used if none is configured.
    pub fn initial_position() -> Self {
        Self {
            name: "initial position".to_owned(),
            sha256: sha256_hex(INITIAL_FEN.as_bytes()),
            openings: vec![Opening {
                id: "initial".to_owned(),
                name: "Initial position".to_owned(),
                category: None,
                fen: None,
                moves: String::new(),
            }],
            warnings: Vec::new(),
        }
    }

    /// Reads and validates a suite.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn load(path: &Path) -> Result<Self, SuiteError> {
        let fail = |error: &dyn fmt::Display| SuiteError {
            problems: vec![format!("{}: {error}", path.display())],
        };
        let text = std::fs::read_to_string(path).map_err(|error| fail(&error))?;
        Self::parse(&text).map_err(|error| SuiteError {
            problems: error
                .problems
                .iter()
                .map(|problem| format!("{}: {problem}", path.display()))
                .collect(),
        })
    }

    /// Validates the text of a suite.
    ///
    /// # Errors
    ///
    /// Lists all problems found.
    pub fn parse(text: &str) -> Result<Self, SuiteError> {
        let single = |problem: String| SuiteError {
            problems: vec![problem],
        };
        let file: SuiteFile = toml::from_str(text).map_err(|error| single(error.to_string()))?;
        if file.schema_version != SUITE_SCHEMA_VERSION {
            return Err(single(format!(
                "schema_version {} is not supported, only {SUITE_SCHEMA_VERSION}",
                file.schema_version
            )));
        }
        if file.openings.is_empty() {
            return Err(single("the suite is empty".to_owned()));
        }
        let mut problems = Vec::new();
        let mut warnings = Vec::new();
        let mut ids = std::collections::HashSet::new();
        let mut positions = std::collections::HashMap::new();
        for opening in &file.openings {
            let id = &opening.id;
            if !crate::config::is_name(id) {
                problems.push(format!("opening id {id:?} contains unsuitable characters"));
            }
            if !crate::config::is_label(&opening.name) {
                problems.push(format!("opening {id}: unsuitable name {:?}", opening.name));
            }
            if !ids.insert(id.clone()) {
                problems.push(format!("opening id {id:?} is not unique"));
            }
            match opening.game() {
                Err(error) => problems.push(format!("opening {id}: {error}")),
                Ok(game) => {
                    if let Some(reason) = game.termination() {
                        problems.push(format!("opening {id}: the game is over: {reason}"));
                    }
                    let key = game.position().repetition_key();
                    if let Some(other) = positions.insert(key, id.clone()) {
                        warnings.push(format!("openings {other} and {id} reach the same position"));
                    }
                }
            }
        }
        if !problems.is_empty() {
            return Err(SuiteError { problems });
        }
        Ok(Self {
            name: file.name,
            sha256: sha256_hex(text.as_bytes()),
            openings: file.openings,
            warnings,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn suite(openings: &str) -> Result<OpeningSuite, SuiteError> {
        OpeningSuite::parse(&format!("schema_version = 1\nname = \"t\"\n{openings}"))
    }

    fn one(rest: &str) -> String {
        format!("[[opening]]\nid = \"a\"\nname = \"A\"\n{rest}\n")
    }

    #[test]
    fn every_kind_of_opening_is_accepted() {
        for rest in [
            "",
            "moves = \"e2e4 e7e5\"",
            "fen = \"4k3/P7/8/8/8/8/8/4K3 w - - 0 1\"",
            "fen = \"4k3/P7/8/8/8/8/8/4K3 w - - 0 1\"\nmoves = \"a7a8q e8e7\"",
        ] {
            assert!(suite(&one(rest)).is_ok(), "{rest}");
        }
    }

    #[test]
    fn history_is_preserved() {
        let shuffled = suite(&one("moves = \"g1f3 g8f6 f3g1 f6g8\"")).unwrap();
        assert_eq!(shuffled.openings[0].game().unwrap().repetition_count(), 2);
    }

    #[test]
    fn invalid_and_finished_openings_are_rejected() {
        for (rest, expected) in [
            ("moves = \"e2e5\"", "illegal move"),
            ("moves = \"hello\"", "malformed"),
            ("fen = \"8/8/8/8/8/8/8/8 w - - 0 1\"", "exactly one king"),
            ("moves = \"f2f3 e7e5 g2g4 d8h4\"", "checkmate"),
            ("fen = \"4k3/8/8/8/8/8/8/4K3 w - - 0 1\"", "dead position"),
            ("fen = \"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1\"", "stalemate"),
        ] {
            let error = suite(&one(rest)).unwrap_err().to_string();
            assert!(error.contains(expected), "{rest}: {error}");
        }
    }

    #[test]
    fn duplicates_are_found() {
        let twice = format!("{0}{0}", one(""));
        assert!(
            suite(&twice)
                .unwrap_err()
                .to_string()
                .contains("not unique")
        );
        let transposed = one("moves = \"g1f3 g8f6 b1c3\"")
            + &one("moves = \"b1c3 g8f6 g1f3\"").replace("\"a\"", "\"b\"");
        assert!(suite(&transposed).unwrap().warnings[0].contains("same position"));
    }

    #[test]
    fn claimable_openings_are_recognized() {
        let moves = "g1f3 g8f6 f3g1 f6g8 ".repeat(2);
        let suite = suite(&one(&format!("moves = \"{moves}\""))).unwrap();
        assert!(suite.openings[0].is_claimable_draw());
        assert!(!OpeningSuite::initial_position().openings[0].is_claimable_draw());
    }
}
