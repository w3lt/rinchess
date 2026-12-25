//! The executable `rinchess-datagen`.

use rinchess_datagen::config::Definition;
use rinchess_datagen::generate::{GenerateError, Options, generate};
use rinchess_rl::dataset::{Dataset, Manifest};
use rinchess_search::SearchControl;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP: &str = "\
Generates starting positions for reinforcement learning.

rinchess-datagen generate <config.toml> --output <directory> [--resume] [--workers <n>]
    Creates a dataset. The directory must not exist. After an interruption,
    --resume continues with the same configuration and program. The number of
    workers, by default all cores but at most 4, does not affect the content.
rinchess-datagen verify <directory>
    Checks all checksums, replays all games, and prints a summary.
rinchess-datagen help

Exit statuses: 0 success, 1 failure, 2 invalid arguments, configuration, or
output directory.
";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.first().map(String::as_str) {
        Some("generate") => run_generate(&arguments[1..]),
        Some("verify") => match &arguments[1..] {
            [directory] => verify(Path::new(directory)),
            _ => Err((2, "verify needs one directory".to_owned())),
        },
        Some("help" | "--help" | "-h") => {
            print!("{HELP}");
            Ok(())
        }
        _ => Err((2, format!("unknown command\n\n{HELP}"))),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err((status, message)) => {
            eprintln!("rinchess-datagen: {message}");
            ExitCode::from(status)
        }
    }
}

type Failure = (u8, String);

fn run_generate(arguments: &[String]) -> Result<(), Failure> {
    let invalid = |message: &str| (2, message.to_owned());
    let mut config = None;
    let mut output = None;
    let mut resume = false;
    let mut workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    let mut rest = arguments.iter();
    while let Some(argument) = rest.next() {
        match argument.as_str() {
            "--output" => {
                output = Some(
                    rest.next()
                        .ok_or_else(|| invalid("--output needs a value"))?,
                );
            }
            "--workers" => {
                workers = rest
                    .next()
                    .and_then(|text| text.parse().ok())
                    .filter(|workers| (1..=256).contains(workers))
                    .ok_or_else(|| invalid("--workers needs a number from 1 to 256"))?;
            }
            "--resume" => resume = true,
            option if option.starts_with('-') => {
                return Err((2, format!("unknown option {option}")));
            }
            path if config.is_none() => config = Some(PathBuf::from(path)),
            _ => return Err(invalid("there must be one configuration")),
        }
    }
    let config = config.ok_or_else(|| invalid("a configuration is needed"))?;
    let output = PathBuf::from(output.ok_or_else(|| invalid("--output is needed"))?);
    let definition = Definition::load(&config).map_err(|error| (2, error.to_string()))?;
    let options = Options {
        output: &output,
        resume,
        workers,
        cancel: &SearchControl::new(),
    };
    let manifest = generate(&definition, options, &mut |line| eprintln!("{line}")).map_err(
        |error| match error {
            GenerateError::Refused(message) => (2, message),
            error => (1, error.to_string()),
        },
    )?;
    summarize(&manifest);
    Ok(())
}

fn verify(directory: &Path) -> Result<(), Failure> {
    let (dataset, manifest) = Dataset::open(directory).map_err(|error| (1, error.to_string()))?;
    if dataset.statistics() != manifest.statistics {
        return Err((1, "the statistics in the manifest are wrong".to_owned()));
    }
    summarize(&manifest);
    Ok(())
}

fn summarize(manifest: &Manifest) {
    println!("{}: {} starts", manifest.name, manifest.starts);
    println!("content {}", manifest.content_sha256);
    for (name, source) in &manifest.statistics.sources {
        println!(
            "{name}: {} starts from {} games or positions, {} different positions, splits {:?}, \
             plies {:?}",
            source.starts,
            source.trajectories,
            source.unique_positions,
            source.splits,
            source.plies
        );
    }
    for overlap in &manifest.statistics.overlaps {
        println!(
            "{} and {} share {} placements, {} positions, {} histories",
            overlap.splits[0],
            overlap.splits[1],
            overlap.placements,
            overlap.canonical_positions,
            overlap.histories
        );
    }
    let bytes: u64 = manifest.shards.iter().map(|shard| shard.bytes).sum();
    println!(
        "{bytes} bytes in {} shards, {:.1} per start",
        manifest.shards.len(),
        bytes as f64 / manifest.starts as f64
    );
}
