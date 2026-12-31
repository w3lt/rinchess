//! The agent and the games that `training/tests/inference_fixture.py` made.
#![allow(dead_code)] // Each test uses a part.

use rinchess_core::Game;
use rinchess_uci::position::set_up;
use serde::Deserialize;
use std::path::PathBuf;
use std::{env, fs, process};

/// As in `rinchess_rl.inference`. They must not be raised to make a test pass.
pub const VALUE_LIMIT: f32 = 1e-5;

/// A position and what PyTorch says about it.
#[derive(Deserialize)]
pub struct Case {
    pub fen: Option<String>,
    pub moves: String,
    pub actions: String,
    pub values: Vec<f32>,
    pub best: String,
}

impl Case {
    pub fn game(&self) -> Game {
        let moves: Vec<_> = self.moves.split(' ').filter(|mv| !mv.is_empty()).collect();
        let moves: Vec<_> = moves.into_iter().map(str::to_owned).collect();
        set_up(self.fen.as_deref(), &moves).unwrap()
    }

    /// Returns the command that sets the position up.
    pub fn command(&self) -> String {
        let start = match &self.fen {
            Some(fen) => format!("fen {fen}"),
            None => "startpos".to_owned(),
        };
        format!("position {start} moves {}", self.moves)
    }
}

pub fn data(name: &str) -> PathBuf {
    [env!("CARGO_MANIFEST_DIR"), "tests/data", name]
        .iter()
        .collect()
}

pub fn cases() -> Vec<Case> {
    let text = fs::read_to_string(data("tiny.json")).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&text).unwrap();
    assert!(cases.len() > 90);
    cases
}

/// A file that is removed when the test ends.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str, content: &[u8]) -> Self {
        let path = env::temp_dir().join(format!("rinchess-{}-{name}.onnx", process::id()));
        fs::write(&path, content).unwrap();
        Self(path)
    }

    /// Writes the agent with some bytes replaced. The length must stay, because
    /// the format contains it.
    pub fn patched(name: &str, old: &str, new: &str) -> Self {
        assert_eq!(old.len(), new.len());
        let mut content = fs::read(data("tiny.onnx")).unwrap();
        let mut count = 0;
        for start in 0..=content.len() - old.len() {
            if content[start..].starts_with(old.as_bytes()) {
                content[start..start + old.len()].copy_from_slice(new.as_bytes());
                count += 1;
            }
        }
        assert!(count > 0, "{old} does not occur");
        Self::new(name, &content)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
