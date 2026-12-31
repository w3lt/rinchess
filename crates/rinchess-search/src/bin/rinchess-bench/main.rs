//! Reproducible comparisons of search configurations.
//!
//! See `benchmarks/README.md` for the method and examples.

mod ablation;
mod measure;
mod output;
mod positions;
mod system;

use measure::{Budget, Experiment, Variant};
use rinchess_search::{SearchConfig, StandardEvaluator};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

const USAGE: &str = "\
Usage: rinchess-bench run (--depth N | --nodes N | --movetime MS) [options]
       rinchess-bench ablation [options]

Common options:
  --positions FILE      position collection [benchmarks/positions/research.txt]
  --evaluator NAME      classical or material [classical]
  --repeat N            number of measurements [1, ablation 5]

Options of run:
  --config 'TEXT'       a preset name and/or key=value settings; repeatable,
                        optionally with a label: 'label: TEXT' [full]
  --category NAME       only positions of this category; repeatable
  --warm                keep the transposition table between searches
  --format json|csv     output format [json]
  --output FILE         output file [standard output]

Options of ablation:
  --depth N             common depth for all configurations [4]
  --deep-depth N        depth for the optimized configurations [6]
  --nodes N             node budget of the third experiment [500000]
  --output-dir DIR      directory for the results [benchmarks/results]
";

fn main() -> ExitCode {
    match execute(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("rinchess-bench: {message}");
            ExitCode::FAILURE
        }
    }
}

fn execute(mut arguments: impl Iterator<Item = String>) -> Result<(), String> {
    match arguments.next().as_deref() {
        Some("run") => run(arguments),
        Some("ablation") => ablate(arguments),
        Some("help" | "--help" | "-h") => {
            print!("{USAGE}");
            Ok(())
        }
        _ => Err(format!("expected a command\n\n{USAGE}")),
    }
}

/// Returns the argument of an option.
fn argument<T: FromStr>(
    option: &str,
    arguments: &mut impl Iterator<Item = String>,
) -> Result<T, String> {
    let value = arguments
        .next()
        .ok_or_else(|| format!("{option} needs a value"))?;
    value
        .parse()
        .map_err(|_| format!("invalid value {value:?} for {option}"))
}

/// The options shared by all commands.
struct Common {
    positions: PathBuf,
    evaluator: StandardEvaluator,
    repetitions: Option<u32>,
}

impl Common {
    fn new() -> Self {
        Self {
            positions: PathBuf::from("benchmarks/positions/research.txt"),
            evaluator: StandardEvaluator::default(),
            repetitions: None,
        }
    }

    /// Handles a common option, or returns an error for an unknown one.
    fn accept(
        &mut self,
        option: &str,
        arguments: &mut impl Iterator<Item = String>,
    ) -> Result<(), String> {
        match option {
            "--positions" => self.positions = argument(option, arguments)?,
            "--evaluator" => self.evaluator = argument(option, arguments)?,
            "--repeat" => self.repetitions = Some(argument::<u32>(option, arguments)?.max(1)),
            _ => return Err(format!("unknown option {option:?}\n\n{USAGE}")),
        }
        Ok(())
    }
}

/// Parses `[label:] configuration`. The label defaults to the text itself.
fn variant(text: &str) -> Result<Variant, String> {
    let (label, config) = text.split_once(':').unwrap_or((text, text));
    let config: SearchConfig = config.parse().map_err(|error| format!("{text}: {error}"))?;
    Ok(Variant {
        label: label.trim().to_owned(),
        config,
    })
}

fn run(mut arguments: impl Iterator<Item = String>) -> Result<(), String> {
    let mut common = Common::new();
    let mut budgets = Vec::new();
    let mut variants = Vec::new();
    let mut categories: Vec<String> = Vec::new();
    let mut warm = false;
    let mut format = "json".to_owned();
    let mut file: Option<PathBuf> = None;
    while let Some(option) = arguments.next() {
        let option = option.as_str();
        match option {
            "--depth" => budgets.push(Budget::Depth(argument(option, &mut arguments)?)),
            "--nodes" => budgets.push(Budget::Nodes(argument(option, &mut arguments)?)),
            "--movetime" => {
                let millis = argument(option, &mut arguments)?;
                budgets.push(Budget::Time(Duration::from_millis(millis)));
            }
            "--config" => {
                variants.push(variant(&argument::<String>(option, &mut arguments)?)?);
            }
            "--category" => categories.push(argument(option, &mut arguments)?),
            "--warm" => warm = true,
            "--format" => format = argument(option, &mut arguments)?,
            "--output" => file = Some(argument(option, &mut arguments)?),
            _ => common.accept(option, &mut arguments)?,
        }
    }
    let [budget] = budgets[..] else {
        return Err("exactly one of --depth, --nodes, and --movetime is needed".to_owned());
    };
    let writer = match format.as_str() {
        "json" => output::json,
        "csv" => output::csv,
        _ => return Err(format!("unknown format {format:?}")),
    };
    if variants.is_empty() {
        variants.push(variant("full")?);
    }
    let mut positions = positions::load(&common.positions)?;
    positions.retain(|position| categories.is_empty() || categories.contains(&position.category));
    if positions.is_empty() {
        return Err("no position is selected".to_owned());
    }

    let records = measure::run(&Experiment {
        positions: &positions,
        variants: &variants,
        evaluator: &common.evaluator,
        budget,
        repetitions: common.repetitions.unwrap_or(1),
        warm,
    })?;
    let text = writer(&system::Metadata::collect(), &records);
    match file {
        Some(path) => write(&path, &text),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn ablate(mut arguments: impl Iterator<Item = String>) -> Result<(), String> {
    let mut common = Common::new();
    let mut plan = ablation::Plan::default();
    let mut directory = PathBuf::from("benchmarks/results");
    while let Some(option) = arguments.next() {
        let option = option.as_str();
        match option {
            "--depth" => plan.depth = argument(option, &mut arguments)?,
            "--deep-depth" => plan.deep_depth = argument(option, &mut arguments)?,
            "--nodes" => plan.nodes = argument(option, &mut arguments)?,
            "--output-dir" => directory = argument(option, &mut arguments)?,
            _ => common.accept(option, &mut arguments)?,
        }
    }
    if let Some(repetitions) = common.repetitions {
        plan.repetitions = repetitions;
    }
    let positions = positions::load(&common.positions)?;
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
    for (name, text) in ablation::run(&plan, &common.positions, &positions, &common.evaluator)? {
        write(&directory.join(name), &text)?;
    }
    Ok(())
}

fn write(path: &Path, text: &str) -> Result<(), String> {
    std::fs::write(path, text)
        .map_err(|error| format!("cannot write {}: {error}", path.display()))?;
    eprintln!("wrote {}", path.display());
    Ok(())
}
