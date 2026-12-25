//! Accepts candidates, writes shards, and resumes.
//!
//! Attempts are made in parallel but judged one after the other in the order of
//! their numbers. Shards and `progress.json` are written atomically, so the
//! program can be killed at any time. The manifest is written last: a directory
//! without one is not a dataset.

use crate::classical::{self, GamesError, SourceGame};
use crate::config::Definition;
use crate::{Attempt, Candidate, Rejections, random, synthetic};
use rayon::prelude::*;
use rinchess_arena::digest::sha256_file;
use rinchess_arena::environment::{Environment, utc_now};
use rinchess_rl::dataset::{
    DATASET_SCHEMA_VERSION, Dataset, FORMAT, Family, MANIFEST, Manifest, Mark, Shard, Source,
    Split, Trajectory, content_sha256, parse_shard, shard_text, start_id,
};
use rinchess_rl::digest::sha256_hex;
use rinchess_rl::rng::Rng;
use rinchess_search::SearchControl;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::{self, File, TryLockError};
use std::io::Write as _;
use std::path::Path;

/// The version of the procedures. Must change whenever the same configuration
/// gives different content.
pub const GENERATOR_VERSION: u32 = 1;
/// How many attempts are made before they are judged. Does not affect content.
const CHUNK: u64 = 256;
const PROGRESS: &str = "progress.json";
const LOCK: &str = ".lock";

/// Why no dataset was generated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GenerateError {
    /// Stopped from outside. Can be resumed.
    Interrupted,
    /// The output exists and was not to be resumed, or belongs to something
    /// else.
    Refused(String),
    /// Anything else.
    Failed(String),
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Interrupted => f.write_str("interrupted"),
            Self::Refused(problem) | Self::Failed(problem) => f.write_str(problem),
        }
    }
}

impl std::error::Error for GenerateError {}

fn failed(error: impl ToString) -> GenerateError {
    GenerateError::Failed(error.to_string())
}

/// How to generate.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// The directory to create.
    pub output: &'a Path,
    /// Whether to continue in an existing directory.
    pub resume: bool,
    /// The number of threads. Does not affect the content.
    pub workers: usize,
    /// Stops the generation.
    pub cancel: &'a SearchControl,
}

/// What an unfinished directory contains.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Progress {
    definition_sha256: String,
    /// The program, because another one could make other choices.
    binary_sha256: String,
    shards: Vec<Shard>,
    /// The next attempt for each source.
    next: BTreeMap<Source, u64>,
    rejections: BTreeMap<String, Rejections>,
}

struct Generator<'a> {
    definition: &'a Definition,
    options: Options<'a>,
    progress: Progress,
    trajectories: Vec<Trajectory>,
    /// All starts so far, and for endgames also their groups.
    seen: HashSet<String>,
}

/// Generates a dataset, or continues to.
///
/// # Errors
///
/// Fails if the output cannot be used, a source cannot provide its share, or a
/// file cannot be written.
pub fn generate(
    definition: &Definition,
    options: Options<'_>,
    report: &mut dyn FnMut(&str),
) -> Result<Manifest, GenerateError> {
    let output = options.output;
    let description = describe(definition).map_err(failed)?;
    let definition_sha256 = sha256_hex(description.to_string().as_bytes());
    let binary_sha256 = std::env::current_exe()
        .and_then(|path| sha256_file(&path))
        .map_err(failed)?;

    if output.exists() {
        check_directory(output, options.resume)?;
    } else {
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(failed)?;
        }
        fs::create_dir(output).map_err(failed)?;
        // Marks the directory as ours before anything else is in it.
        let progress = Progress {
            definition_sha256: definition_sha256.clone(),
            binary_sha256: binary_sha256.clone(),
            ..Progress::default()
        };
        write(output, PROGRESS, &to_json(&progress))?;
    }
    let lock = File::create(output.join(LOCK)).map_err(failed)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            return Err(GenerateError::Refused(format!(
                "{} is in use by another process",
                output.display()
            )));
        }
        Err(TryLockError::Error(error)) => return Err(failed(error)),
    }
    let text = fs::read_to_string(output.join(PROGRESS)).map_err(failed)?;
    let progress: Progress = serde_json::from_str(&text)
        .map_err(|error| GenerateError::Refused(format!("{PROGRESS}: {error}")))?;
    if progress.definition_sha256 != definition_sha256 {
        return Err(GenerateError::Refused(
            "the configuration, the openings, or an imported experiment differs from what the \
             directory was started with"
                .to_owned(),
        ));
    }
    if progress.binary_sha256 != binary_sha256 {
        return Err(GenerateError::Refused(
            "the directory was started by another build of this program".to_owned(),
        ));
    }

    let mut generator = Generator {
        definition,
        options,
        progress,
        trajectories: Vec::new(),
        seen: HashSet::new(),
    };
    generator.load()?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.workers.max(1))
        .build()
        .map_err(failed)?;
    let quotas = definition.quotas();
    for (source, quota) in Source::ALL.into_iter().zip(quotas) {
        generator.run(source, quota, &pool, report)?;
    }
    let manifest = generator.finish(description, definition_sha256)?;
    fs::remove_file(output.join(PROGRESS)).map_err(failed)?;
    Ok(manifest)
}

/// Refuses to touch anything that is not an unfinished dataset.
fn check_directory(output: &Path, resume: bool) -> Result<(), GenerateError> {
    let refuse = |problem: &str| {
        Err(GenerateError::Refused(format!(
            "{} {problem}",
            output.display()
        )))
    };
    if output.join(MANIFEST).exists() {
        return refuse("is already a complete dataset");
    }
    if !output.join(PROGRESS).exists() {
        return refuse("already exists and is not an unfinished dataset");
    }
    if !resume {
        return refuse("contains an unfinished dataset; use --resume to continue");
    }
    Ok(())
}

/// Everything that determines the content, without paths.
fn describe(definition: &Definition) -> Result<serde_json::Value, String> {
    let evaluation: Vec<_> = definition
        .evaluation
        .suites
        .iter()
        .map(|(name, sha256)| json!({ "name": name, "sha256": sha256 }))
        .collect();
    Ok(json!({
        "generator_version": GENERATOR_VERSION,
        "configuration": definition.config,
        "openings_sha256": definition.openings.sha256,
        "evaluation_suites": evaluation,
        "imported_games_sha256": classical::import_checksums(definition)?,
    }))
}

fn to_json(value: &impl Serialize) -> String {
    serde_json::to_string_pretty(value).expect("only plain data") + "\n"
}

/// Replaces a file in one step, durably.
fn write(directory: &Path, name: &str, text: &str) -> Result<(), GenerateError> {
    let temporary = directory.join(format!("{name}.tmp"));
    let mut file = File::create(&temporary).map_err(failed)?;
    file.write_all(text.as_bytes()).map_err(failed)?;
    file.sync_all().map_err(failed)?;
    fs::rename(&temporary, directory.join(name)).map_err(failed)?;
    File::open(directory)
        .and_then(|directory| directory.sync_all())
        .map_err(failed)
}

impl Generator<'_> {
    /// Reads the shards that are complete.
    fn load(&mut self) -> Result<(), GenerateError> {
        for shard in &self.progress.shards {
            let path = self.options.output.join(&shard.file);
            let text = fs::read_to_string(&path)
                .map_err(|error| failed(format!("{}: {error}", path.display())))?;
            let trajectories = parse_shard(shard, &text).map_err(failed)?;
            for trajectory in &trajectories {
                let moves: Vec<&str> = trajectory.moves.split_whitespace().collect();
                for mark in &trajectory.starts {
                    let prefix = moves[..mark.ply as usize].iter().copied();
                    self.seen
                        .insert(start_id(trajectory.fen.as_deref(), prefix));
                }
                if trajectory.source == Source::Synthetic {
                    self.seen.insert(trajectory.group.clone());
                }
            }
            self.trajectories.extend(trajectories);
        }
        Ok(())
    }

    fn run(
        &mut self,
        source: Source,
        quota: u32,
        pool: &rayon::ThreadPool,
        report: &mut dyn FnMut(&str),
    ) -> Result<(), GenerateError> {
        let mut missing = self.missing(source, quota);
        if missing.iter().sum::<u32>() == 0 {
            return Ok(());
        }
        let name = source.as_str();
        let definition = self.definition;
        let config = &definition.config;
        let games = match source {
            Source::Classical => self.games(report)?,
            _ => Vec::new(),
        };
        let (limit, per_game) = match source {
            Source::Standard => {
                self.standard(quota)?;
                report(&format!("{name}: {quota} starts"));
                return Ok(());
            }
            // Generous, but bounded.
            Source::Synthetic => (20 * u64::from(quota) + 1_000, 1),
            Source::Random => (20 * u64::from(quota) + 1_000, config.random.starts_per_game),
            Source::Classical => (games.len() as u64, config.classical.starts_per_game),
        };
        let attempt = |number: u64| -> Attempt {
            match source {
                Source::Random => random::attempt(config, number),
                Source::Classical => classical::attempt(definition, &games[number as usize]),
                _ => synthetic::attempt(config, number),
            }
        };
        let mut next = self.progress.next.get(&source).copied().unwrap_or(0);
        let mut buffer: Vec<Trajectory> = Vec::new();
        let mut buffered = 0;
        while missing.iter().sum::<u32>() > 0 {
            if self.options.cancel.is_stopped() {
                return Err(GenerateError::Interrupted);
            }
            if next >= limit {
                return Err(failed(format!(
                    "{name}: {missing:?} starts for training, validation, and test are missing \
                     after {limit} attempts; rejections: {:?}",
                    self.progress.rejections.get(name)
                )));
            }
            let end = (next + CHUNK).min(limit);
            let attempts: Vec<Attempt> =
                pool.install(|| (next..end).into_par_iter().map(attempt).collect());
            for attempt in attempts {
                if missing.iter().sum::<u32>() == 0 {
                    break;
                }
                next += 1;
                let rejections = self.progress.rejections.entry(name.to_owned()).or_default();
                for (reason, count) in attempt.rejections {
                    *rejections.entry(reason).or_default() += count;
                }
                let Some(candidate) = attempt.candidate else {
                    continue;
                };
                let place = candidate.split as usize;
                match self.accept(source, candidate, missing[place].min(per_game)) {
                    Ok(trajectory) => {
                        let count = trajectory.starts.len() as u32;
                        missing[place] -= count;
                        buffered += count;
                        buffer.push(trajectory);
                    }
                    Err(reason) => {
                        let rejections =
                            self.progress.rejections.entry(name.to_owned()).or_default();
                        *rejections.entry(reason.to_owned()).or_default() += 1;
                    }
                }
                if buffered >= config.shard_starts {
                    self.flush(source, &mut buffer, next)?;
                    buffered = 0;
                    let rest: u32 = missing.iter().sum();
                    report(&format!("{name}: {} of {quota} starts", quota - rest));
                }
            }
        }
        if !buffer.is_empty() {
            self.flush(source, &mut buffer, next)?;
            report(&format!("{name}: {quota} of {quota} starts"));
        }
        Ok(())
    }

    /// Returns how many starts are missing for training, validation, and test.
    fn missing(&self, source: Source, quota: u32) -> [u32; 3] {
        let mut missing = match source {
            Source::Standard => [quota, 0, 0],
            _ => self.definition.split_quotas(quota),
        };
        for trajectory in self.trajectories.iter().filter(|t| t.source == source) {
            let place = match trajectory.split {
                Split::Control => 0,
                split => split as usize,
            };
            missing[place] -= trajectory
                .starts
                .iter()
                .map(|mark| mark.copies)
                .sum::<u32>();
        }
        missing
    }

    fn standard(&mut self, quota: u32) -> Result<(), GenerateError> {
        let id = start_id(None, std::iter::empty());
        self.seen.insert(id.clone());
        let trajectory = Trajectory {
            id,
            source: Source::Standard,
            split: Split::Control,
            group: "standard".to_owned(),
            category: None,
            generator: None,
            evaluation_overlap: Vec::new(),
            fen: None,
            moves: String::new(),
            starts: vec![Mark {
                ply: 0,
                copies: quota,
            }],
        };
        self.flush(Source::Standard, &mut vec![trajectory], 0)
    }

    fn games(&self, report: &mut dyn FnMut(&str)) -> Result<Vec<SourceGame>, GenerateError> {
        let mut last = 0;
        let mut on_game = |done: usize, total: usize| {
            if done == total || done >= last + 100 {
                last = done;
                report(&format!("classical: {done} of {total} games played"));
            }
        };
        let options = &self.options;
        let played = classical::play(
            self.definition,
            options.output,
            options.workers.max(1),
            options.cancel,
            &mut on_game,
        );
        let convert = |error| match error {
            GamesError::Interrupted => GenerateError::Interrupted,
            GamesError::Failed(problem) => failed(problem),
        };
        let mut games = played.map_err(convert)?;
        games.extend(classical::import(self.definition).map_err(convert)?);
        // The schedule goes through one opening after the other. Not all games
        // may be needed, so they are used in a random order.
        Rng::for_stream(self.definition.config.seed, "classical-order").shuffle(&mut games);
        Ok(games)
    }

    /// Chooses up to `limit` new starts of a candidate.
    fn accept(
        &mut self,
        source: Source,
        candidate: Candidate,
        limit: u32,
    ) -> Result<Trajectory, &'static str> {
        if limit == 0 {
            return Err("split-is-full");
        }
        if source == Source::Synthetic && !self.seen.insert(candidate.group.clone()) {
            return Err("equivalent-position");
        }
        let mut plies = Vec::new();
        for ply in candidate.plies {
            if plies.len() as u32 == limit {
                break;
            }
            let moves = candidate.moves[..ply as usize].iter().map(String::as_str);
            if self.seen.insert(start_id(candidate.fen.as_deref(), moves)) {
                plies.push(ply);
            }
        }
        plies.sort_unstable();
        let last = *plies.last().ok_or("duplicate-start")?;
        let moves = &candidate.moves[..last as usize];
        let evaluation = &self.definition.evaluation;
        Ok(Trajectory {
            id: start_id(candidate.fen.as_deref(), moves.iter().map(String::as_str)),
            source,
            split: candidate.split,
            group: candidate.group,
            category: candidate.category,
            generator: candidate.generator,
            evaluation_overlap: evaluation.openings_in(candidate.fen.as_deref(), moves),
            fen: candidate.fen,
            moves: moves.join(" "),
            starts: plies
                .into_iter()
                .map(|ply| Mark { ply, copies: 1 })
                .collect(),
        })
    }

    /// Writes a shard and then notes that it is complete.
    fn flush(
        &mut self,
        source: Source,
        buffer: &mut Vec<Trajectory>,
        next: u64,
    ) -> Result<(), GenerateError> {
        let number = self.progress.shards.len();
        let file = format!("starts-{number:04}-{}.jsonl", source.as_str());
        let text = shard_text(buffer);
        write(self.options.output, &file, &text)?;
        let shard = Shard::describe(file, source, buffer, &text);
        self.progress.shards.push(shard);
        self.progress.next.insert(source, next);
        write(self.options.output, PROGRESS, &to_json(&self.progress))?;
        self.trajectories.append(buffer);
        Ok(())
    }

    fn finish(
        self,
        description: serde_json::Value,
        definition_sha256: String,
    ) -> Result<Manifest, GenerateError> {
        let families = self.families();
        // Everything is verified before it is called a dataset.
        let dataset = Dataset::new(self.trajectories).map_err(failed)?;
        let config = &self.definition.config;
        let manifest = Manifest {
            format: FORMAT.to_owned(),
            schema_version: DATASET_SCHEMA_VERSION,
            generator_version: GENERATOR_VERSION,
            name: config.name.clone(),
            created_at: utc_now(),
            seed: config.seed,
            definition_sha256,
            content_sha256: content_sha256(&self.progress.shards),
            starts: dataset.len() as u64,
            config: description,
            environment: environment(self.options.workers, &self.progress.binary_sha256),
            shards: self.progress.shards,
            rejections: self.progress.rejections,
            families,
            statistics: dataset.statistics(),
        };
        write(self.options.output, MANIFEST, &to_json(&manifest))?;
        Ok(manifest)
    }

    fn families(&self) -> Vec<Family> {
        let mut families: BTreeMap<&str, Family> = BTreeMap::new();
        let classical = self
            .trajectories
            .iter()
            .filter(|trajectory| trajectory.source == Source::Classical);
        for trajectory in classical {
            let id = trajectory.category.as_deref().unwrap_or_default();
            let family = families.entry(id).or_insert_with(|| Family {
                id: id.to_owned(),
                split: trajectory.split,
                trajectories: 0,
                starts: 0,
                evaluation_overlaps: 0,
                supports_held_out_claims: false,
            });
            family.trajectories += 1;
            family.starts += trajectory.starts.len() as u64;
            family.evaluation_overlaps += u64::from(!trajectory.evaluation_overlap.is_empty());
        }
        let mut families: Vec<Family> = families.into_values().collect();
        for family in &mut families {
            family.supports_held_out_claims =
                matches!(family.split, Split::Validation | Split::Test)
                    && family.evaluation_overlaps == 0
                    && !self.definition.openings.shared.contains(&family.id);
        }
        families
    }
}

/// Describes the program and the machine without identifying either.
fn environment(workers: usize, binary_sha256: &str) -> BTreeMap<String, String> {
    let environment = Environment::collect();
    BTreeMap::from([
        ("git_commit".to_owned(), environment.git_commit),
        ("git_dirty".to_owned(), environment.git_dirty),
        ("rustc".to_owned(), environment.rustc),
        ("profile".to_owned(), environment.profile),
        ("os".to_owned(), environment.os),
        ("arch".to_owned(), environment.arch),
        ("cpu".to_owned(), environment.cpu.unwrap_or_default()),
        ("workers".to_owned(), workers.to_string()),
        ("binary_sha256".to_owned(), binary_sha256.to_owned()),
    ])
}
