//! Datasets are reproducible, resumable, verified, and divided without leaks.

mod common;

use common::{CONFIGS, TempDir};
use rinchess_core::Game;
use rinchess_datagen::config::Definition;
use rinchess_datagen::generate::{GenerateError, Options, generate};
use rinchess_datagen::openings::{Evaluation, Openings};
use rinchess_rl::dataset::{Dataset, Manifest, Source, Split, is_start};
use rinchess_rl::digest::sha256_hex;
use rinchess_search::SearchControl;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

const SMALL: &str = include_str!("../../../training/configs/starts-small.toml");

fn definition(text: &str) -> Definition {
    Definition::parse(text, Path::new(CONFIGS)).unwrap_or_else(|error| panic!("{error}\n{text}"))
}

/// Small enough to run often: 100 starts and shards of 12.
fn tiny() -> String {
    SMALL
        .replace("starts = 400", "starts = 100\nshard_starts = 12")
        .replace("max_plies = 300", "max_plies = 120")
}

fn run(definition: &Definition, output: &Path, workers: usize) -> Result<Manifest, GenerateError> {
    let options = Options {
        output,
        resume: false,
        workers,
        cancel: &SearchControl::new(),
    };
    generate(definition, options, &mut |_| {})
}

fn resume(definition: &Definition, output: &Path) -> Result<Manifest, GenerateError> {
    let options = Options {
        output,
        resume: true,
        workers: 3,
        cancel: &SearchControl::new(),
    };
    generate(definition, options, &mut |_| {})
}

/// Stops after a number of progress messages.
fn interrupt(definition: &Definition, output: &Path, resume: bool, messages: usize) -> usize {
    let cancel = SearchControl::new();
    let options = Options {
        output,
        resume,
        workers: 2,
        cancel: &cancel,
    };
    let mut seen = 0;
    let result = generate(definition, options, &mut |_| {
        seen += 1;
        if seen == messages {
            cancel.stop();
        }
    });
    match result {
        Err(GenerateError::Interrupted) => {}
        // Everything was already generated when it was stopped.
        Ok(_) => panic!("too many messages: {seen}"),
        Err(error) => panic!("{error}"),
    }
    seen
}

/// Everything except for times and the machine.
fn content(manifest: &Manifest) -> serde_json::Value {
    let mut value = serde_json::to_value(manifest).unwrap();
    let object = value.as_object_mut().unwrap();
    object.remove("created_at").unwrap();
    object.remove("environment").unwrap();
    value
}

#[test]
fn threads_and_interruptions_do_not_change_the_content() {
    let definition = definition(&tiny());
    let directory = TempDir::new();
    let expected = run(&definition, &directory.path("one"), 1).unwrap();
    let other = run(&definition, &directory.path("four"), 4).unwrap();
    assert_eq!(content(&other), content(&expected));

    let output = directory.path("interrupted");
    interrupt(&definition, &output, false, 3);
    assert!(Dataset::open(&output).is_err(), "it is not a dataset yet");
    for messages in [2, 4, 2] {
        interrupt(&definition, &output, true, messages);
    }
    // What a process leaves behind if it is killed while writing.
    fs::write(output.join("starts-0009-classical.jsonl.tmp"), "{\"id\"").unwrap();
    let resumed = resume(&definition, &output).unwrap();
    assert_eq!(content(&resumed), content(&expected));
    for shard in &expected.shards {
        let read = |name: &str| fs::read(directory.path(name).join(&shard.file)).unwrap();
        assert_eq!(read("one"), read("interrupted"));
    }
    let another_seed = tiny().replace("seed = 20261225", "seed = 1");
    let another = run(&self::definition(&another_seed), &directory.path("seed"), 2).unwrap();
    assert_ne!(another.content_sha256, expected.content_sha256);
}

#[test]
fn a_dataset_has_the_promised_properties() {
    let definition = definition(&tiny().replace("starts = 100", "starts = 300"));
    let directory = TempDir::new();
    let written = run(&definition, &directory.path("data"), 4).unwrap();
    let (dataset, manifest) = Dataset::open(&directory.path("data")).unwrap();
    assert_eq!(manifest, written);
    assert_eq!(manifest.statistics, dataset.statistics());
    let count = |source: Source| manifest.statistics.sources[source.as_str()].starts;
    assert_eq!(Source::ALL.map(count), [45, 75, 60, 120]);
    assert_eq!(dataset.len(), 300);

    let mut groups: HashMap<&str, Split> = HashMap::new();
    let mut per_game: HashMap<&str, u32> = HashMap::new();
    for trajectory in dataset.trajectories() {
        let split = *groups.entry(&trajectory.group).or_insert(trajectory.split);
        assert_eq!(split, trajectory.split, "{}", trajectory.group);
        per_game.insert(&trajectory.id, trajectory.starts.len() as u32);
        match trajectory.source {
            Source::Standard => assert_eq!(trajectory.split, Split::Control),
            Source::Synthetic => {
                assert!(trajectory.moves.is_empty());
                let fen = trajectory.fen.as_ref().unwrap();
                assert!(fen.ends_with(" - - 0 1"), "{fen}");
                let pieces = fen.split(' ').next().unwrap();
                let pieces = pieces.chars().filter(char::is_ascii_alphabetic).count();
                assert!((3..=7).contains(&pieces));
            }
            Source::Random => assert!(trajectory.starts.len() <= 2),
            Source::Classical => {
                assert!(trajectory.starts.len() <= 5);
                let id = trajectory.category.as_ref().unwrap();
                let families = &definition.openings.families;
                let family = families.iter().find(|family| family.id == *id).unwrap();
                assert_eq!(family.split, trajectory.split);
                assert!(trajectory.moves.starts_with(&family.moves));
            }
        }
        let mut game = match &trajectory.fen {
            Some(fen) => Game::from_position(fen.parse().unwrap()),
            None => Game::new(),
        };
        let mut plies = vec![is_start(&game)];
        for text in trajectory.moves.split_whitespace() {
            game.play_uci(text).unwrap();
            plies.push(is_start(&game));
        }
        assert!(
            trajectory
                .starts
                .iter()
                .all(|mark| plies[mark.ply as usize])
        );
    }
    for overlap in &manifest.statistics.overlaps {
        assert_eq!(overlap.histories, 0);
    }
    let endgames = &manifest.statistics.sources["synthetic"].categories;
    assert_eq!(endgames.len(), 6, "{endgames:?}");
    // Nothing reveals where it was generated, and no result is recorded.
    let text = fs::read_to_string(directory.path("data").join("manifest.json")).unwrap();
    for private in [env!("CARGO_MANIFEST_DIR"), "/Users/", "/home/", "../"] {
        assert!(!text.contains(private), "{private}");
    }
    for shard in &manifest.shards {
        let text = fs::read_to_string(directory.path("data").join(&shard.file)).unwrap();
        assert!(!text.contains("result") && !text.contains("max-plies"));
    }
}

#[test]
fn each_source_can_be_used_alone() {
    let directory = TempDir::new();
    let mixture = "standard = 0.15\nsynthetic = 0.25\nrandom = 0.20\nclassical = 0.40";
    for source in Source::ALL {
        let name = source.as_str();
        let text = tiny()
            .replace(mixture, &format!("{name} = 1"))
            .replace("starts = 100", "starts = 40");
        let manifest = run(&definition(&text), &directory.path(name), 4).unwrap();
        assert_eq!(manifest.starts, 40);
        assert_eq!(Vec::from_iter(manifest.statistics.sources.keys()), [name]);
        assert_eq!(
            directory.path(name).join("arena").exists(),
            name == "classical"
        );
    }
}

#[test]
fn quotas_are_exact() {
    let text = fs::read_to_string(Path::new(CONFIGS).join("starts-10k.toml")).unwrap();
    let definition = definition(&text);
    assert_eq!(definition.quotas(), [1_500, 2_500, 2_000, 4_000]);
    assert_eq!(definition.split_quotas(4_000), [3_600, 200, 200]);
    let odd = self::definition(&text.replace("starts = 10000", "starts = 7"));
    assert_eq!(odd.quotas(), [1, 2, 1, 3]);
}

#[test]
fn foreign_and_incompatible_directories_are_refused() {
    let definition = definition(&tiny().replace("starts = 100", "starts = 30"));
    let directory = TempDir::new();
    let refused = |result: Result<Manifest, GenerateError>, expected: &str| match result {
        Err(GenerateError::Refused(problem)) => assert!(problem.contains(expected), "{problem}"),
        other => panic!("{other:?}"),
    };

    let foreign = directory.path("foreign");
    fs::create_dir(&foreign).unwrap();
    fs::write(foreign.join("thesis.txt"), "important").unwrap();
    refused(run(&definition, &foreign, 1), "not an unfinished dataset");
    refused(resume(&definition, &foreign), "not an unfinished dataset");
    assert_eq!(fs::read_dir(&foreign).unwrap().count(), 1);

    let output = directory.path("data");
    interrupt(&definition, &output, false, 1);
    refused(run(&definition, &output, 1), "--resume");
    let other = self::definition(&tiny());
    refused(resume(&other, &output), "differs from what the directory");
    let progress = fs::read_to_string(output.join("progress.json")).unwrap();
    let value: serde_json::Value = serde_json::from_str(&progress).unwrap();
    let binary = value["binary_sha256"].as_str().unwrap();
    let changed = progress.replace(binary, &sha256_hex(b"another program"));
    fs::write(output.join("progress.json"), changed).unwrap();
    refused(resume(&definition, &output), "another build");
    fs::write(output.join("progress.json"), &progress).unwrap();

    // A damaged shard is noticed when the generation continues.
    let shard = output.join("starts-0000-standard.jsonl");
    let text = fs::read_to_string(&shard).unwrap();
    fs::write(&shard, text.replace("standard", "Standard")).unwrap();
    let error = resume(&definition, &output).unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
    fs::write(&shard, text).unwrap();

    resume(&definition, &output).unwrap();
    refused(resume(&definition, &output), "complete dataset");
    refused(run(&definition, &output, 1), "complete dataset");
}

/// Changes a line of a shard and updates all checksums, like a faulty generator.
fn forge(directory: &Path, shard: usize, change: impl Fn(&mut serde_json::Value)) -> String {
    let path = directory.join("manifest.json");
    let original = fs::read_to_string(&path).unwrap();
    let mut manifest: Manifest = serde_json::from_str(&original).unwrap();
    let file = directory.join(&manifest.shards[shard].file);
    let old = fs::read_to_string(&file).unwrap();
    let mut lines: Vec<String> = old.lines().map(str::to_owned).collect();
    let mut line: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
    change(&mut line);
    lines[0] = line.to_string();
    let new = lines.join("\n") + "\n";
    manifest.shards[shard].sha256 = sha256_hex(new.as_bytes());
    manifest.shards[shard].bytes = new.len() as u64;
    manifest.content_sha256 = rinchess_rl::dataset::content_sha256(&manifest.shards);
    fs::write(&file, new).unwrap();
    fs::write(&path, serde_json::to_string(&manifest).unwrap()).unwrap();
    let error = Dataset::open(directory).unwrap_err().to_string();
    fs::write(&file, old).unwrap();
    fs::write(&path, original).unwrap();
    Dataset::open(directory).unwrap();
    error
}

#[test]
fn damaged_datasets_are_rejected() {
    let directory = TempDir::new();
    let output = directory.path("data");
    let manifest = run(&definition(&tiny()), &output, 4).unwrap();
    let place = |source: Source| {
        let mut shards = manifest.shards.iter();
        shards.position(|shard| shard.source == source).unwrap()
    };
    let random = place(Source::Random);
    let file = output.join(&manifest.shards[random].file);
    let text = fs::read_to_string(&file).unwrap();
    for damaged in [&text[..text.len() / 2], &text.replacen("e", "f", 1)] {
        fs::write(&file, damaged).unwrap();
        let error = Dataset::open(&output).unwrap_err().to_string();
        assert!(error.contains("checksum"), "{error}");
    }
    fs::write(&file, &text).unwrap();

    use rinchess_rl::dataset::start_id;
    let set_moves = |line: &mut serde_json::Value, moves: String| {
        line["id"] = start_id(None, moves.split_whitespace()).into();
        line["moves"] = moves.into();
    };
    let illegal = forge(&output, random, |line| {
        let moves = line["moves"].as_str().unwrap();
        set_moves(line, format!("e2e5 {moves}"));
    });
    assert!(illegal.contains("e2e5"), "{illegal}");
    let suffix = forge(&output, random, |line| {
        let mut game = Game::new();
        let moves = line["moves"].as_str().unwrap().to_owned();
        for text in moves.split_whitespace() {
            game.play_uci(text).unwrap();
        }
        let next = game.position().legal_moves()[0];
        set_moves(line, format!("{moves} {next}"));
    });
    assert!(suffix.contains("after the last start"), "{suffix}");
    let renamed = forge(&output, random, |line| {
        line["id"] = "0123456789abcdef".into()
    });
    assert!(renamed.contains("identifier"), "{renamed}");
    let terminal = forge(&output, place(Source::Synthetic), |line| {
        let fen = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1";
        line["id"] = start_id(Some(fen), std::iter::empty()).into();
        line["fen"] = fen.into();
    });
    assert!(terminal.contains("terminal"), "{terminal}");
    let unknown = forge(&output, random, |line| line["result"] = "1-0".into());
    assert!(unknown.contains("unknown field"), "{unknown}");
}

#[test]
fn a_group_or_start_in_two_splits_is_noticed() {
    let directory = TempDir::new();
    let output = directory.path("data");
    run(&definition(&tiny()), &output, 4).unwrap();
    let (dataset, _) = Dataset::open(&output).unwrap();
    let all = dataset.trajectories().to_vec();
    let mut classical = all.iter().filter(|t| t.source == Source::Classical);
    let first = classical.next().unwrap().clone();

    let mut divided = first.clone();
    divided.split = match first.split {
        Split::Train => Split::Test,
        _ => Split::Train,
    };
    let mut same_group = all.clone();
    let place = same_group
        .iter()
        .position(|t| t.source == Source::Random)
        .unwrap();
    same_group[place].group = first.group.clone();
    same_group[place].split = divided.split;
    let error = Dataset::new(same_group).unwrap_err().to_string();
    assert!(error.contains("is in the splits"), "{error}");

    divided.group = "another".to_owned();
    let mut twice = all;
    twice.push(divided);
    let error = Dataset::new(twice).unwrap_err().to_string();
    assert!(error.contains("is also in"), "{error}");
}

#[test]
fn starts_that_cannot_be_found_are_an_error() {
    let directory = TempDir::new();
    let text = tiny().replace(
        "endgames = [\"KQK\", \"KRK\", \"KPK\", \"KBNK\", \"KRKP\", \"KRPKR\"]\nmax_attempts = 1000",
        "endgames = [\"KQK\"]\nmax_attempts = 1",
    );
    assert_ne!(text, tiny());
    let text = text
        .replace("standard = 0.15\n", "")
        .replace("random = 0.20\nclassical = 0.40", "")
        // More than there are different positions.
        .replace("starts = 100", "starts = 200000");
    let definition = definition(&text);
    // Only the error matters, so the bound is reached with a small quota.
    assert_eq!(definition.quotas()[1], 200_000);
    let small = Definition {
        config: rinchess_datagen::config::DatasetConfig {
            starts: 400,
            split: rinchess_datagen::config::SplitConfig {
                train: 0.0,
                validation: 0.0,
                test: 1.0,
            },
            ..definition.config.clone()
        },
        ..definition
    };
    // All groups belong to the test split, so this still succeeds ...
    let manifest = run(&small, &directory.path("ok"), 2).unwrap();
    assert!(manifest.rejections["synthetic"]["gave-up-KQK"] > 0);
    // ... but not if the games are exhausted.
    let games = tiny()
        .replace("starts = 100", "starts = 100000")
        .replace("standard = 0.15\nsynthetic = 0.25\nrandom = 0.20\n", "")
        .replace("nodes = 50", "nodes = 1")
        .replace("max_plies = 120", "max_plies = 6");
    let error = run(&self::definition(&games), &directory.path("few"), 4).unwrap_err();
    let text = error.to_string();
    assert!(text.contains("are missing"), "{text}");
    assert!(text.contains("truncated-game"), "{text}");
}

#[test]
fn truncated_games_and_imports_are_only_used_as_moves() {
    let directory = TempDir::new();
    let mixture = "standard = 0.15\nsynthetic = 0.25\nrandom = 0.20\nclassical = 0.40";
    let games = tiny()
        .replace(mixture, "classical = 1")
        .replace("starts = 100", "starts = 60")
        .replace("max_plies = 120", "max_plies = 20\nkeep_truncated = true");
    let first = run(&definition(&games), &directory.path("games"), 4).unwrap();
    assert!(!first.rejections["classical"].contains_key("truncated-game"));

    // The experiment of the first dataset is imported into another one.
    let arena = directory.path("games").join("arena");
    let import = tiny()
        .replace(mixture, "classical = 1")
        .replace("starts = 100", "starts = 60")
        .replace(
            "openings = \"openings.toml\"",
            &format!("imports = [\"{}\"]\nkeep_truncated = true", arena.display()),
        );
    let definition = definition(&import);
    let output = directory.path("imported");
    let manifest = run(&definition, &output, 4).unwrap();
    assert_eq!(manifest.starts, 60);
    assert!(!output.join("arena").exists());
    let text = fs::read_to_string(output.join("manifest.json")).unwrap();
    assert!(!text.contains("games/arena"), "no paths");
    let (dataset, _) = Dataset::open(&output).unwrap();
    let mut groups = dataset.trajectories().iter().map(|t| &t.group);
    assert!(groups.all(|group| group.starts_with("opening:")));

    // A modified game is not accepted.
    let path = arena.join("games.jsonl");
    let games = fs::read_to_string(&path).unwrap();
    fs::write(&path, games.replacen("e2e4", "e2e3", 1)).unwrap();
    let error = run(&definition, &directory.path("damaged"), 1).unwrap_err();
    assert!(matches!(error, GenerateError::Failed(_)), "{error}");
}

#[test]
fn evaluation_openings_stay_separate() {
    let configs = Path::new(CONFIGS);
    let mut evaluation = Evaluation::default();
    let suite = configs.join("../../experiments/openings/default.toml");
    evaluation.add(&suite).unwrap();
    let openings = Openings::load(&configs.join("openings.toml"), &evaluation).unwrap();
    assert!(openings.shared.is_empty(), "{:?}", openings.shared);
    let count = |split| {
        openings
            .families
            .iter()
            .filter(|f| f.split == split)
            .count()
    };
    assert_eq!(
        [Split::Train, Split::Validation, Split::Test].map(count),
        [36, 2, 2]
    );

    // An opening of the suite is recognized wherever it occurs.
    let moves = "e2e4 e7e5 f2f4 e5f4 g1f3 d7d6 d2d4 g7g5 f1c4 f8g7 e1g1";
    let moves: Vec<String> = moves.split(' ').map(str::to_owned).collect();
    assert_eq!(
        evaluation.openings_in(None, &moves),
        ["kings-gambit-accepted"]
    );
    assert!(evaluation.openings_in(None, &moves[..9]).is_empty());

    let directory = TempDir::new();
    let load = |text: &str| {
        let path = directory.path("families.toml");
        fs::write(&path, format!("schema_version = 1\n{text}")).unwrap();
        Openings::load(&path, &evaluation).map_err(|problems| problems.join("\n"))
    };
    let family = |id: &str, moves: &str, split: &str| {
        format!("[[family]]\nid = \"{id}\"\nmoves = \"{moves}\"\nsplit = \"{split}\"\n")
    };
    // For training it is only flagged, but it cannot be held out.
    let used = load(&family("open", "e2e4 e7e5 g1f3 b8c6 f1b5", "train")).unwrap();
    assert_eq!(used.shared, HashSet::from(["open".to_owned()]));
    let error = load(&family("open", "e2e4 e7e5 g1f3 b8c6 f1b5", "test")).unwrap_err();
    assert!(error.contains("cannot be held out"), "{error}");
    let nested = family("a", "g2g4 d7d5", "train") + &family("b", "g2g4 d7d5 f1g2", "test");
    let error = load(&nested).unwrap_err();
    assert!(error.contains("family b continues family a"), "{error}");
}

#[test]
fn mistakes_in_configurations_are_listed() {
    let problems = |text: &str| {
        let error = Definition::parse(text, Path::new(CONFIGS)).unwrap_err();
        error.to_string()
    };
    let several = tiny()
        .replace("train = 0.90", "train = 0.95")
        .replace("standard = 0.15", "standard = -1");
    let text = problems(&several);
    assert!(
        text.contains("add up to 1") && text.contains("negative"),
        "{text}"
    );
    assert!(problems(&tiny().replace("seed =", "sede =")).contains("sede"));
    assert!(problems(&tiny().replace("\"KQK\"", "\"KQQQK\"")).contains("KQQQK"));
    assert!(problems(&tiny().replace("schema_version = 1", "schema_version = 2")).contains('1'));
}
