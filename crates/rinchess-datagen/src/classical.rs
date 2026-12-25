//! Games between configurations of the classical engine.
//!
//! The games are played by the runner of the arena and stored in its format, so
//! they are durable, verified, and resumable like any experiment. Other finished
//! experiments can be imported in the same way.

use crate::config::{Definition, EngineConfig};
use crate::openings::Variation;
use crate::{Attempt, Candidate, possible_starts, split_of};
use rinchess_arena::agents::StandardFactory;
use rinchess_arena::config::Experiment;
use rinchess_arena::openings::INITIAL_FEN;
use rinchess_arena::record::{EndClass, GameRecord};
use rinchess_arena::report;
use rinchess_arena::runner::{self, Event, SessionEnd};
use rinchess_arena::schedule::Schedule;
use rinchess_arena::store::{Session, Store};
use rinchess_core::Game;
use rinchess_rl::dataset::Split;
use rinchess_rl::digest::sha256_hex;
use rinchess_rl::rng::Rng;
use rinchess_search::SearchControl;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// The directory of the arena experiment within the output.
pub const ARENA: &str = "arena";
const SUITE: &str = "arena-openings.toml";

/// A game and where it belongs.
#[derive(Clone, Debug)]
pub struct SourceGame {
    record: GameRecord,
    group: String,
    category: String,
    split: Split,
}

/// Why the games are not available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GamesError {
    /// Stopped from outside. Finished games are kept.
    Interrupted,
    /// Anything else.
    Failed(String),
}

fn failed(error: impl ToString) -> GamesError {
    GamesError::Failed(error.to_string())
}

/// Plays all games that are missing and returns all, in the order of the
/// schedule.
///
/// # Errors
///
/// Fails if a stored experiment does not fit the definition, a game could not be
/// held, or a file cannot be written.
pub fn play(
    definition: &Definition,
    output: &Path,
    workers: usize,
    cancel: &SearchControl,
    on_game: &mut dyn FnMut(usize, usize),
) -> Result<Vec<SourceGame>, GamesError> {
    let config = &definition.config;
    if definition.openings.families.is_empty() {
        return Ok(Vec::new());
    }
    let variations = definition
        .openings
        .variations(config.seed, &config.classical)
        .map_err(failed)?;
    let suite = suite_text(&variations);
    let path = output.join(SUITE);
    // The same definition gives the same text, so an existing file is replaced
    // by itself.
    fs::write(&path, suite).map_err(failed)?;
    let text = experiment_text(definition, variations.len());
    let experiment = Experiment::parse(&text, output).map_err(failed)?;
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let (factory, engines) = StandardFactory::new(&experiment.config, cancel).map_err(failed)?;

    let directory = output.join(ARENA);
    if directory.exists() && !directory.join("manifest.json").exists() {
        // Interrupted while it was being created, before any game.
        fs::remove_dir_all(&directory).map_err(failed)?;
    }
    let store = if directory.exists() {
        let store = Store::open(&directory).map_err(failed)?;
        store
            .check_compatible(&experiment, &schedule, &engines)
            .map_err(failed)?;
        store
    } else {
        Store::create(&directory, &experiment, &schedule, &engines).map_err(failed)?
    };
    let store = if store.completed().iter().all(|&is_done| is_done) {
        store
    } else {
        let mut writer = store.begin_session(Session::now(workers)).map_err(failed)?;
        let (_, mut results) = report::collect(writer.store()).map_err(failed)?;
        let total = schedule.games.len();
        let session = runner::run(
            &experiment.config,
            &factory,
            &mut writer,
            &mut results,
            workers,
            cancel,
            |event| {
                if let Event::Finished { results, .. } = event {
                    on_game(results.completed(), total);
                }
            },
        )
        .map_err(failed)?;
        if session.end == SessionEnd::Cancelled {
            return Err(GamesError::Interrupted);
        }
        if session.void > 0 {
            return Err(failed(format!("{} games could not be held", session.void)));
        }
        writer.into_store()
    };

    let families: HashMap<&str, usize> = variations
        .iter()
        .map(|variation| (variation.id.as_str(), variation.family))
        .collect();
    let games = records(&store)?.into_iter().map(|record| {
        let family = &definition.openings.families[families[record.opening_id.as_str()]];
        SourceGame {
            group: format!("family:{}", family.id),
            category: family.id.clone(),
            split: family.split,
            record,
        }
    });
    Ok(games.collect())
}

/// Reads the games of finished arena experiments.
///
/// Games from the same opening form a group. Openings that an evaluation suite
/// contains are only used for training.
///
/// # Errors
///
/// Fails if an experiment is damaged.
pub fn import(definition: &Definition) -> Result<Vec<SourceGame>, GamesError> {
    let mut games = Vec::new();
    for path in &definition.imports {
        let store = Store::open(path).map_err(failed)?;
        for record in records(&store)? {
            let opening = record.opening().game().map_err(failed)?;
            let group = format!("opening:{}", record.opening_id);
            let is_shared =
                opening.moves().len() > 0 && definition.evaluation.line_through(&opening).is_some();
            let split = if is_shared {
                Split::Train
            } else {
                split_of(definition.config.seed, &group, &definition.config.split)
            };
            games.push(SourceGame {
                category: record.opening_id.clone(),
                group,
                split,
                record,
            });
        }
    }
    Ok(games)
}

/// Returns a checksum of the games in an experiment for each import.
///
/// # Errors
///
/// Fails if an experiment cannot be read.
pub fn import_checksums(definition: &Definition) -> Result<Vec<String>, String> {
    let checksum = |path: &std::path::PathBuf| {
        let path = path.join("games.jsonl");
        let text = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(sha256_hex(&text))
    };
    definition.imports.iter().map(checksum).collect()
}

fn records(store: &Store) -> Result<Vec<GameRecord>, GamesError> {
    let mut records = Vec::new();
    // This verifies the checksum and replays every game.
    store
        .for_each_game(|index, record| records.push((index, record)))
        .map_err(failed)?;
    records.sort_by_key(|(index, _)| *index);
    Ok(records.into_iter().map(|(_, record)| record).collect())
}

/// Turns one game into a candidate, or explains why not.
pub fn attempt(definition: &Definition, game: &SourceGame) -> Attempt {
    let config = &definition.config;
    let record = &game.record;
    match record.reason.class() {
        EndClass::Regular => {}
        EndClass::CutOff if config.classical.keep_truncated => {}
        EndClass::CutOff => return Attempt::rejected("truncated-game"),
        EndClass::Forfeit => return Attempt::rejected("forfeited-game"),
        EndClass::EngineFailure => return Attempt::rejected("engine-failure"),
    }
    let fen = (record.initial_fen != INITIAL_FEN).then(|| record.initial_fen.clone());
    let opening = record.opening_moves.split_whitespace();
    let first = opening.clone().count();
    let moves: Vec<String> = opening
        .chain(record.moves.split_whitespace())
        .map(str::to_owned)
        .collect();
    let mut plies = match possible_starts(fen.as_deref(), &moves, first) {
        Ok(plies) if !plies.is_empty() => plies,
        Ok(_) => return Attempt::rejected("no-start"),
        Err(_) => return Attempt::rejected("invalid-game"),
    };
    let stream = format!("classical-starts|{}|{}", record.opening_moves, record.moves);
    Rng::for_stream(config.seed, &stream).shuffle(&mut plies);
    Attempt {
        candidate: Some(Candidate {
            fen,
            moves,
            plies,
            group: game.group.clone(),
            split: game.split,
            category: Some(game.category.clone()),
            generator: Some(format!(
                "{} vs {}",
                record.white.engine, record.black.engine
            )),
        }),
        rejections: Default::default(),
    }
}

fn suite_text(variations: &[Variation]) -> String {
    let mut text = String::from("schema_version = 1\nname = \"Training openings\"\n");
    for Variation { id, moves, .. } in variations {
        let _ = write!(
            text,
            "\n[[opening]]\nid = \"{id}\"\nname = \"{id}\"\nmoves = \"{moves}\"\n"
        );
        debug_assert!(
            moves
                .split(' ')
                .try_fold(Game::new(), |mut game, text| {
                    game.play_uci(text).ok()?;
                    Some(game)
                })
                .is_some()
        );
    }
    text
}

fn experiment_text(definition: &Definition, openings: usize) -> String {
    let classical = &definition.config.classical;
    let mut text = format!(
        "schema_version = 1\nname = \"training-games\"\nseed = {}\n\
         [tournament]\nformat = \"round-robin\"\npairs = {openings}\nmax_plies = {}\n\
         [openings]\npath = \"{SUITE}\"\n[recording]\nanalysis = \"off\"\n\
         [limits]\ntype = \"nodes\"\nnodes = {}\n",
        definition.config.seed, classical.max_plies, classical.engines[0].nodes
    );
    for engine in &classical.engines {
        let EngineConfig { evaluator, nodes } = engine;
        let _ = write!(
            text,
            "[[engines]]\nname = \"{}\"\ntype = \"native\"\nevaluator = \"{evaluator}\"\n\
             hash_mib = 4\nlimits = {{ type = \"nodes\", nodes = {nodes} }}\n",
            engine.name()
        );
    }
    text
}
