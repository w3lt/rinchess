//! Families of openings for training, kept apart from those for evaluation.

use crate::config::ClassicalConfig;
use rinchess_arena::openings::OpeningSuite;
use rinchess_core::{Game, RepetitionKey};
use rinchess_rl::dataset::{Split, is_start};
use rinchess_rl::digest::sha256_hex;
use rinchess_rl::rng::Rng;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// The openings of evaluation suites.
#[derive(Clone, Debug, Default)]
pub struct Evaluation {
    /// The name and checksum of each suite.
    pub suites: Vec<(String, String)>,
    /// The position that each opening leads to.
    ends: HashMap<RepetitionKey, String>,
    /// All positions on the way there, except the initial one.
    lines: HashMap<RepetitionKey, String>,
}

impl Evaluation {
    /// Adds an opening suite of the arena.
    ///
    /// # Errors
    ///
    /// Fails if the file is not a valid suite.
    pub fn add(&mut self, path: &Path) -> Result<(), String> {
        let suite = OpeningSuite::load(path).map_err(|error| error.to_string())?;
        for opening in &suite.openings {
            let full = opening.game()?;
            let mut game = full.clone();
            while game.moves().len() > 0 {
                let key = game.position().repetition_key();
                self.lines.entry(key).or_insert_with(|| opening.id.clone());
                game.undo();
            }
            let end = full.position().repetition_key();
            self.ends.insert(end, opening.id.clone());
        }
        self.suites.push((suite.name, suite.sha256));
        Ok(())
    }

    /// Returns the evaluation opening that passes through the current position.
    pub fn line_through(&self, game: &Game) -> Option<&str> {
        let key = game.position().repetition_key();
        self.lines.get(&key).map(String::as_str)
    }

    /// Returns the evaluation openings whose final positions occur in a game, in
    /// the order in which they occur.
    pub fn openings_in(&self, fen: Option<&str>, moves: &[String]) -> Vec<String> {
        let start = match fen.map(str::parse) {
            Some(Ok(position)) => Game::from_position(position),
            Some(Err(_)) => return Vec::new(),
            None => Game::new(),
        };
        let mut game = start;
        let mut found = Vec::new();
        let mut look = |game: &Game| {
            if let Some(id) = self.ends.get(&game.position().repetition_key())
                && !found.contains(id)
            {
                found.push(id.clone());
            }
        };
        if self.ends.is_empty() {
            return found;
        }
        look(&game);
        for text in moves {
            if game.play_uci(text).is_err() {
                break;
            }
            look(&game);
        }
        found
    }
}

/// A family of related openings: everything that begins with certain moves.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FamilyConfig {
    /// The name.
    pub id: String,
    /// The first moves in UCI notation.
    pub moves: String,
    /// What the family may be used for, decided before any game is played.
    #[serde(default = "train")]
    pub split: Split,
}

const fn train() -> Split {
    Split::Train
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpeningsFile {
    schema_version: u32,
    #[serde(rename = "family")]
    families: Vec<FamilyConfig>,
}

/// All families.
#[derive(Clone, Debug, Default)]
pub struct Openings {
    /// The checksum of the file.
    pub sha256: String,
    /// The families in the order of the file.
    pub families: Vec<FamilyConfig>,
    /// The families that begin with moves of an evaluation opening.
    pub shared: HashSet<String>,
}

/// An opening derived from a family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Variation {
    /// The name in the arena.
    pub id: String,
    /// The position of the family in the file.
    pub family: usize,
    /// The moves in UCI notation, separated by spaces.
    pub moves: String,
}

impl Openings {
    /// Reads and validates a file.
    ///
    /// # Errors
    ///
    /// Lists all problems. It is an error if a family that is not for training
    /// begins like an evaluation opening.
    pub fn load(path: &Path, evaluation: &Evaluation) -> Result<Self, Vec<String>> {
        let text = fs::read_to_string(path)
            .map_err(|error| vec![format!("{}: {error}", path.display())])?;
        let file: OpeningsFile = toml::from_str(&text).map_err(|error| vec![error.to_string()])?;
        let mut problems = Vec::new();
        if file.schema_version != 1 {
            problems.push("openings: schema_version must be 1".to_owned());
        }
        let mut ids = HashSet::new();
        let mut shared = HashSet::new();
        let mut ends = HashMap::new();
        for family in &file.families {
            let id = &family.id;
            let is_plain = |c: char| c.is_ascii_alphanumeric() || c == '-';
            if id.is_empty() || id.len() > 40 || !id.chars().all(is_plain) {
                problems.push(format!("family {id:?}: unsuitable id"));
            }
            if !ids.insert(id) {
                problems.push(format!("family {id} appears twice"));
            }
            if family.split == Split::Control {
                problems.push(format!("family {id}: control is not for games"));
            }
            let mut game = Game::new();
            for text in family.moves.split_whitespace() {
                if let Err(error) = game.play_uci(text) {
                    problems.push(format!("family {id}: {text}: {error}"));
                }
            }
            if !is_start(&game) || game.moves().len() == 0 {
                problems.push(format!("family {id}: there must be moves, but no end"));
            }
            if let Some(other) = ends.insert(game.position().repetition_key(), id) {
                problems.push(format!("families {other} and {id} are the same"));
            }
            if let Some(opening) = evaluation.line_through(&game) {
                shared.insert(id.clone());
                if family.split != Split::Train {
                    problems.push(format!(
                        "family {id} cannot be held out: the evaluation opening {opening} begins \
                         with it"
                    ));
                }
            }
        }
        // One family inside another would connect their splits.
        for family in &file.families {
            let mut game = Game::new();
            for text in family.moves.split_whitespace() {
                if game.play_uci(text).is_err() {
                    break;
                }
                match ends.get(&game.position().repetition_key()) {
                    Some(other) if **other != family.id => {
                        problems.push(format!("family {} continues family {other}", family.id));
                    }
                    _ => {}
                }
            }
        }
        if !problems.is_empty() {
            return Err(problems);
        }
        Ok(Self {
            sha256: sha256_hex(text.as_bytes()),
            families: file.families,
            shared,
        })
    }

    /// Derives different openings from every family by adding random moves. The
    /// first variation of all families comes first, then the second, and so on.
    ///
    /// # Errors
    ///
    /// Fails if a family does not have enough different continuations.
    pub fn variations(
        &self,
        seed: u64,
        config: &ClassicalConfig,
    ) -> Result<Vec<Variation>, String> {
        let mut variations = Vec::new();
        let mut seen = HashSet::new();
        for number in 0..config.openings_per_family {
            for (index, family) in self.families.iter().enumerate() {
                let stream = format!("opening|{}", family.id);
                let mut rng = Rng::for_item(seed, &stream, u64::from(number));
                let game = (0..100)
                    .map(|_| extend(&family.moves, config, &mut rng))
                    .find(|game| is_start(game) && seen.insert(game.position().repetition_key()))
                    .ok_or_else(|| format!("family {} has too few continuations", family.id))?;
                let moves: Vec<String> = game.moves().map(|mv| mv.to_string()).collect();
                variations.push(Variation {
                    id: format!("{}.{number}", family.id),
                    family: index,
                    moves: moves.join(" "),
                });
            }
        }
        Ok(variations)
    }
}

fn extend(moves: &str, config: &ClassicalConfig, rng: &mut Rng) -> Game {
    let mut game = Game::new();
    for text in moves.split_whitespace() {
        game.play_uci(text).expect("families were validated");
    }
    let range = config.max_random_plies - config.min_random_plies;
    let plies = config.min_random_plies + rng.below(range as usize + 1) as u32;
    for _ in 0..plies {
        let moves = game.position().legal_moves();
        if game.termination().is_some() {
            break;
        }
        game.play(moves[rng.below(moves.len())])
            .expect("the move is legal");
    }
    game
}
