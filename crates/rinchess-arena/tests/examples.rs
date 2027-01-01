//! The experiments in this repository are valid.

use rinchess_arena::config::{Experiment, MaxPliesPolicy};
use rinchess_arena::openings::OpeningSuite;
use std::fs;
use std::path::Path;

#[test]
fn all_experiments_in_the_repository_are_valid() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments");
    let mut count = 0;
    for directory in ["configs", "examples"] {
        let base = root.join(directory);
        for entry in fs::read_dir(&base).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|extension| extension != "toml") {
                continue;
            }
            // The engines and trained agents are not built or not provided here,
            // so any file has to stand in for them.
            let text: String = fs::read_to_string(&path)
                .unwrap()
                .lines()
                .map(|line| match line.split(" = ").next() {
                    Some("command") => "command = \"../README.md\"\n".to_owned(),
                    Some("fingerprint_files") => {
                        "fingerprint_files = [\"../README.md\"]\n".to_owned()
                    }
                    Some("working_dir") => "working_dir = \"..\"\n".to_owned(),
                    _ => format!("{line}\n"),
                })
                .collect();
            let experiment = Experiment::parse(&text, &base)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let name = path.file_stem().unwrap().to_str().unwrap();
            assert_eq!(experiment.config.name, name);
            count += 1;
        }
    }
    assert!(count >= 8, "{count}");
}

#[test]
fn both_variants_of_experiment_a_differ_only_in_the_policy() {
    let configs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/configs");
    let load = |name: &str| {
        let text = fs::read_to_string(configs.join(name)).unwrap();
        Experiment::parse(&text, &configs).unwrap().config
    };
    let default = load("classical-vs-material.toml");
    let mut other = load("classical-vs-material-draw.toml");
    assert_eq!(default.statistics.max_plies, MaxPliesPolicy::Exclude);
    assert_eq!(other.statistics.max_plies, MaxPliesPolicy::Draw);
    other.name.clone_from(&default.name);
    other.statistics.max_plies = MaxPliesPolicy::Exclude;
    assert_eq!(other, default);
}

#[test]
fn the_documented_format_is_accepted() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments");
    let guide = fs::read_to_string(root.join("README.md")).unwrap();
    let blocks: Vec<&str> = guide
        .split("```toml\n")
        .skip(1)
        .map(|text| text.split("```").next().unwrap())
        .collect();
    assert_eq!(blocks.len(), 2);
    let text = blocks[0]
        .replace("\"openings.toml\"", "\"openings/default.toml\"")
        .replace("\"path/to/engine\"", "\"README.md\"");
    let experiment = Experiment::parse(&text, &root).unwrap();
    // The document claims to show the defaults. Leaving them out must not change
    // anything.
    let short: String = text
        .lines()
        .filter(|line| {
            let key = line.split(" = ").next().unwrap();
            line.starts_with('[')
                || line.contains("# required")
                || [
                    "type", "name", "nodes", "pairs", "path", "search", "options",
                ]
                .contains(&key)
                || key == "description"
        })
        .map(|line| format!("{line}\n"))
        .collect();
    assert!(short.lines().count() < text.lines().count() - 20);
    assert_eq!(
        Experiment::parse(&short, &root).unwrap().config,
        experiment.config
    );

    let suite = std::env::temp_dir().join(format!("arena-suite-{}.toml", std::process::id()));
    fs::write(&suite, blocks[1]).unwrap();
    let parsed = OpeningSuite::load(&suite);
    fs::remove_file(&suite).unwrap();
    assert_eq!(parsed.unwrap().openings.len(), 2);
}
