//! Commands and their arguments.

mod progress;

use progress::Progress;
use rinchess_arena::agent::{Agent, Budget, GameContext, MoveLimits};
use rinchess_arena::agents::uci::{OptionKind, UciAgent};
use rinchess_arena::agents::{EngineIdentity, StandardFactory};
use rinchess_arena::config::{
    ConfigError, Experiment, LimitConfig, OptionList, ProcessConfig, UciConfig,
};
use rinchess_arena::controller::VoidGame;
use rinchess_arena::environment::utc_now;
use rinchess_arena::estimate::Estimate;
use rinchess_arena::report::{self, ExportFormat};
use rinchess_arena::runner::{self, SessionEnd};
use rinchess_arena::schedule::Schedule;
use rinchess_arena::stats::Summary;
use rinchess_arena::store::{Session, Store, StoreError, StoreWriter};
use rinchess_core::{Color, Game};
use rinchess_search::SearchControl;
use signal_hook::consts::{SIGINT, SIGTERM};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

const HELP: &str = "\
RinChess Arena: reproducible tournaments between chess engines

Usage:
  rinchess-arena validate <experiment.toml>
      Check an experiment, including that all engines start.
  rinchess-arena run <experiment.toml> [options]
      Play an experiment and store its results in a new directory.
        --dry-run                    show the schedule without playing
        --output <directory>         default: results/<name>-<time>
        --concurrency <n>            override the number of workers
        --allow-oversubscription     permit more threads than cores
        --progress <seconds>         time between progress lines, default 10
  rinchess-arena resume <directory> [--concurrency <n>]
                 [--allow-oversubscription] [--progress <seconds>]
      Play the games that are missing.
  rinchess-arena report <directory>
      Regenerate the report and all other derived files.
  rinchess-arena export <directory> --format <pgn|csv> [--output <file>]
      Write all games, by default to standard output.
  rinchess-arena inspect-engine <executable> [-- <arguments>]
      Show what a UCI engine says about itself, and let it search once.
  rinchess-arena help | --version

Interrupting a run (Ctrl-C or SIGTERM) keeps all completed games.

Exit status:
  0  success
  1  failure, such as an unreadable file
  2  invalid arguments or an invalid experiment
  3  finished, but some games could not be held or an engine failed
  4  interrupted; continue with resume
";

/// The exit status of the program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Status {
    Success = 0,
    Failure = 1,
    Invalid = 2,
    GamesFailed = 3,
    Interrupted = 4,
}

/// Why a command failed.
#[derive(Debug)]
pub(crate) struct CliError {
    pub(crate) status: Status,
    pub(crate) message: String,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        let message = format!("{}\nTry `rinchess-arena help`.", message.into());
        Self {
            status: Status::Invalid,
            message,
        }
    }

    fn failure(message: impl ToString) -> Self {
        Self {
            status: Status::Failure,
            message: message.to_string(),
        }
    }
}

impl From<ConfigError> for CliError {
    fn from(error: ConfigError) -> Self {
        Self {
            status: Status::Invalid,
            message: error.to_string(),
        }
    }
}

impl From<StoreError> for CliError {
    fn from(error: StoreError) -> Self {
        let status = match error {
            StoreError::Incompatible(_) => Status::Invalid,
            _ => Status::Failure,
        };
        Self {
            status,
            message: error.to_string(),
        }
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::failure(error)
    }
}

/// The arguments of one command. Each is taken once; what remains is an error.
struct Arguments(Vec<String>);

impl Arguments {
    fn flag(&mut self, name: &str) -> bool {
        let index = self.0.iter().position(|argument| argument == name);
        index.map(|index| self.0.remove(index)).is_some()
    }

    fn option<T: FromStr>(&mut self, name: &str) -> Result<Option<T>, CliError> {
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
    fn path(self, what: &str) -> Result<PathBuf, CliError> {
        if let Some(unknown) = self.0.iter().find(|argument| argument.starts_with('-')) {
            return Err(CliError::usage(format!("unknown option {unknown}")));
        }
        match <[String; 1]>::try_from(self.0) {
            Ok([path]) => Ok(path.into()),
            Err(_) => Err(CliError::usage(format!("expected exactly one {what}"))),
        }
    }
}

/// Runs the command described by the arguments.
pub(crate) fn execute(arguments: Vec<String>) -> Result<Status, CliError> {
    let mut arguments = Arguments(arguments);
    let is_separate = |argument: &String| argument == "--";
    let own = arguments
        .0
        .iter()
        .position(is_separate)
        .unwrap_or(arguments.0.len());
    if arguments.0[..own]
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        print!("{HELP}");
        return Ok(Status::Success);
    }
    if arguments.0.is_empty() {
        return Err(CliError::usage("a command is needed"));
    }
    let command = arguments.0.remove(0);
    match command.as_str() {
        "validate" => validate(&arguments.path("experiment file")?),
        "run" => run(arguments),
        "resume" => resume(arguments),
        "report" => {
            let store = Store::open(&arguments.path("result directory")?)?;
            let summary = report::write_all(&store)?;
            print_summary(&store, &summary);
            Ok(Status::Success)
        }
        "export" => export(arguments),
        "inspect-engine" => inspect(arguments),
        "help" => {
            print!("{HELP}");
            Ok(Status::Success)
        }
        "--version" | "-V" => {
            println!("rinchess-arena {}", env!("CARGO_PKG_VERSION"));
            Ok(Status::Success)
        }
        other => Err(CliError::usage(format!("unknown command {other:?}"))),
    }
}

/// Creates a handle that is stopped by SIGINT or SIGTERM.
fn cancel_on_signals() -> Result<SearchControl, CliError> {
    let cancel = SearchControl::new();
    let mut signals = signal_hook::iterator::Signals::new([SIGINT, SIGTERM])?;
    let control = cancel.clone();
    std::thread::Builder::new()
        .name("signals".to_owned())
        .spawn(move || {
            for _ in &mut signals {
                if !control.is_stopped() {
                    eprintln!("Interrupted. Ending the engines; completed games are safe.");
                }
                control.stop();
            }
        })?;
    Ok(cancel)
}

/// Starts all engines once, which proves that they work.
fn prepare(
    experiment: &Experiment,
    cancel: &SearchControl,
) -> Result<(StandardFactory, Vec<EngineIdentity>), CliError> {
    StandardFactory::new(&experiment.config, cancel).map_err(|error| CliError {
        status: if cancel.is_stopped() {
            Status::Interrupted
        } else {
            Status::Invalid
        },
        message: error.to_string(),
    })
}

fn describe(experiment: &Experiment, engines: &[EngineIdentity]) {
    eprintln!(
        "Experiment {}, seed {}",
        experiment.config.name, experiment.config.seed
    );
    for engine in engines {
        eprintln!(
            "  {}: {} [{}], {}",
            engine.name, engine.program, engine.fingerprint, engine.limits
        );
        for problem in engine.skipped_options.iter().chain(&engine.messages) {
            eprintln!("    note: {problem}");
        }
    }
    for warning in &experiment.warnings {
        eprintln!("Warning: {warning}");
    }
}

fn validate(path: &Path) -> Result<Status, CliError> {
    let experiment = Experiment::load(path)?;
    let (_, engines) = prepare(&experiment, &cancel_on_signals()?)?;
    describe(&experiment, &engines);
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let workers = experiment.config.tournament.concurrency;
    eprintln!("{}", Estimate::new(&experiment.config, &schedule, workers));
    println!("The experiment is valid.");
    Ok(Status::Success)
}

/// The options shared by `run` and `resume`.
struct PlayOptions {
    concurrency: Option<usize>,
    allow_oversubscription: bool,
    progress: Duration,
}

impl PlayOptions {
    fn take(arguments: &mut Arguments) -> Result<Self, CliError> {
        let concurrency = arguments.option("--concurrency")?;
        if concurrency.is_some_and(|workers| !(1..=1024).contains(&workers)) {
            return Err(CliError::usage("--concurrency must be between 1 and 1024"));
        }
        Ok(Self {
            concurrency,
            allow_oversubscription: arguments.flag("--allow-oversubscription"),
            progress: Duration::from_secs(arguments.option("--progress")?.unwrap_or(10)),
        })
    }

    /// Returns the number of workers after checking that the machine has enough
    /// cores.
    fn workers(&self, experiment: &Experiment, schedule: &Schedule) -> Result<usize, CliError> {
        let workers = self
            .concurrency
            .unwrap_or(experiment.config.tournament.concurrency);
        let estimate = Estimate::new(&experiment.config, schedule, workers);
        eprintln!("{estimate}");
        if estimate.is_oversubscribed() && !self.allow_oversubscription {
            return Err(CliError {
                status: Status::Invalid,
                message: format!(
                    "{} searching threads on {} cores would distort the results; reduce \
                     --concurrency or use --allow-oversubscription",
                    estimate.threads, estimate.cores
                ),
            });
        }
        Ok(workers)
    }
}

fn run(mut arguments: Arguments) -> Result<Status, CliError> {
    let options = PlayOptions::take(&mut arguments)?;
    let is_dry = arguments.flag("--dry-run");
    let output: Option<PathBuf> = arguments.option("--output")?;
    let experiment = Experiment::load(&arguments.path("experiment file")?)?;
    let directory = output.unwrap_or_else(|| {
        let time: String = utc_now()
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .collect();
        Path::new("results").join(format!("{}-{time}", experiment.config.name))
    });
    if directory.exists() && !is_dry {
        return Err(CliError {
            status: Status::Invalid,
            message: format!(
                "{} already exists; choose another --output or use resume",
                directory.display()
            ),
        });
    }
    let cancel = cancel_on_signals()?;
    let (factory, engines) = prepare(&experiment, &cancel)?;
    describe(&experiment, &engines);
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let workers = options.workers(&experiment, &schedule)?;
    if is_dry {
        return print_schedule(&schedule);
    }
    let writer = Store::create(&directory, &experiment, &schedule, &engines)?
        .begin_session(Session::now(workers))?;
    play(&experiment, &factory, writer, workers, &options, &cancel)
}

fn resume(mut arguments: Arguments) -> Result<Status, CliError> {
    let options = PlayOptions::take(&mut arguments)?;
    let store = Store::open(&arguments.path("result directory")?)?;
    let experiment = store.experiment()?;
    let cancel = cancel_on_signals()?;
    let (factory, engines) = prepare(&experiment, &cancel)?;
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    store.check_compatible(&experiment, &schedule, &engines)?;
    describe(&experiment, &engines);
    let workers = options.workers(&experiment, &schedule)?;
    let last = store
        .manifest()
        .sessions
        .last()
        .map(|session| session.workers);
    let is_timed = experiment
        .config
        .engines
        .iter()
        .any(|e| experiment.config.limits_of(e).is_timed());
    if is_timed && last.is_some_and(|last| last != workers) {
        eprintln!("Warning: another number of workers changes the conditions of timed games");
    }
    let writer = store.begin_session(Session::now(workers))?;
    play(&experiment, &factory, writer, workers, &options, &cancel)
}

fn play(
    experiment: &Experiment,
    factory: &StandardFactory,
    mut writer: StoreWriter,
    workers: usize,
    options: &PlayOptions,
    cancel: &SearchControl,
) -> Result<Status, CliError> {
    eprintln!("Results: {}", writer.store().directory().display());
    let (_, mut results) = report::collect(writer.store())?;
    let schedule = writer.store().schedule().clone();
    let mut progress = Progress::new(&schedule, results.completed(), options.progress);
    let mut void_games: Vec<VoidGame> = Vec::new();
    let session = runner::run(
        &experiment.config,
        factory,
        &mut writer,
        &mut results,
        workers,
        cancel,
        |event| {
            if let runner::Event::Void(game) = &event
                && void_games.len() < 10
            {
                void_games.push((*game).clone());
            }
            progress.handle(&event);
        },
    )?;
    // The lock is held until the derived files are written.
    let summary = report::write_all(writer.store())?;
    print_summary(writer.store(), &summary);
    let store = writer.into_store();
    if session.void > 0 {
        eprintln!(
            "\n{} games could not be held and have no result:",
            session.void
        );
        for game in &void_games {
            eprintln!(
                "  {}: {}: {}",
                game.game_id,
                game.engine.as_deref().unwrap_or("arena"),
                game.message
            );
        }
        if session.void > void_games.len() as u64 {
            eprintln!("  and others, see failures.jsonl");
        }
    }
    if session.end == SessionEnd::Cancelled {
        eprintln!(
            "\nContinue with: rinchess-arena resume {}",
            store.directory().display()
        );
        return Ok(Status::Interrupted);
    }
    let has_failures = session.void > 0 || summary.engine_failures > 0;
    Ok(if has_failures {
        Status::GamesFailed
    } else {
        Status::Success
    })
}

fn print_schedule(schedule: &Schedule) -> Result<Status, CliError> {
    let mut output = BufWriter::new(io::stdout().lock());
    writeln!(output, "game\tround\topening\twhite\tblack")?;
    for game in &schedule.games {
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{}",
            game.id, game.round, game.opening_id, game.white, game.black
        )?;
    }
    output.flush()?;
    Ok(Status::Success)
}

fn print_summary(store: &Store, summary: &Summary) {
    println!(
        "\n{}: {} of {} games completed, {} excluded",
        store.manifest().experiment_id,
        summary.completed_games,
        summary.scheduled_games,
        summary.excluded_games
    );
    let reasons: Vec<_> = summary
        .reasons
        .iter()
        .map(|(reason, count)| format!("{reason} {count}"))
        .collect();
    println!("Endings: {}", reasons.join(", "));
    if summary.pairings.is_empty() {
        println!(
            "White +{} ={} -{}, {} cut off",
            summary.white_wins, summary.draws, summary.black_wins, summary.cut_offs
        );
    }
    for pairing in &summary.pairings {
        println!("\n{} vs {}", pairing.engine, pairing.opponent);
        for line in report::basis(pairing).lines() {
            println!("  {line}");
        }
        for line in report::estimate(pairing).lines() {
            println!("  {line}");
        }
        if let Some(counts) = pairing.pentanomial {
            println!("  complete pairs scoring 0, 0.5, 1, 1.5, 2: {counts:?}");
        }
    }
    if let Some(sprt) = &summary.sprt {
        println!(
            "\nSPRT [{}, {}]: LLR {:.3} in ({:.3}, {:.3}) after {} complete pairs, {} excluded, {}",
            sprt.elo0,
            sprt.elo1,
            sprt.llr,
            sprt.lower_bound,
            sprt.upper_bound,
            sprt.pairs,
            sprt.excluded_pairs,
            sprt.stopping_reason
        );
    }
    println!(
        "\nReport: {}",
        store.directory().join("report.md").display()
    );
}

fn export(mut arguments: Arguments) -> Result<Status, CliError> {
    let format: Option<String> = arguments.option("--format")?;
    let format = match format.as_deref() {
        Some("pgn") => ExportFormat::Pgn,
        Some("csv") => ExportFormat::Csv,
        _ => return Err(CliError::usage("--format must be pgn or csv")),
    };
    let output: Option<PathBuf> = arguments.option("--output")?;
    let store = Store::open(&arguments.path("result directory")?)?;
    match output {
        Some(path) => {
            let file = File::create_new(&path)
                .map_err(|error| CliError::failure(format!("{}: {error}", path.display())))?;
            let mut file = BufWriter::new(file);
            report::export(&store, format, &mut file)?;
            file.flush()?;
        }
        None => {
            let mut output = BufWriter::new(io::stdout().lock());
            report::export(&store, format, &mut output)?;
            output.flush()?;
        }
    }
    Ok(Status::Success)
}

fn inspect(mut arguments: Arguments) -> Result<Status, CliError> {
    let args = match arguments.0.iter().position(|argument| argument == "--") {
        Some(index) => {
            let args = arguments.0.split_off(index + 1);
            arguments.0.pop();
            args
        }
        None => Vec::new(),
    };
    let command = std::path::absolute(arguments.path("executable")?)?;
    let config = UciConfig {
        name: "engine".to_owned(),
        command,
        args,
        working_dir: None,
        fingerprint_files: Vec::new(),
        keep_alive: false,
        limits: None,
        options: OptionList::default(),
        optional_options: OptionList::default(),
    };
    let limits = LimitConfig::Movetime { movetime_ms: 100 };
    let timeouts = ProcessConfig::default();
    let mut agent =
        UciAgent::start(&config, timeouts, cancel_on_signals()?).map_err(CliError::failure)?;
    let identity =
        EngineIdentity::uci(&config, &agent, limits.to_string()).map_err(CliError::failure)?;
    println!("Name:    {}", identity.program);
    println!(
        "Author:  {}",
        identity.author.as_deref().unwrap_or("not given")
    );
    println!("SHA-256: {}", identity.binary_sha256);
    println!("Options:");
    for option in agent.options() {
        let default = option.default().unwrap_or_default();
        let details = match &option.kind {
            OptionKind::Check { .. } => format!("check, default {default}"),
            OptionKind::Spin { min, max, .. } => {
                let bound = |bound: Option<i64>| bound.map_or("?".to_owned(), |b| b.to_string());
                format!(
                    "spin, default {default}, {} to {}",
                    bound(*min),
                    bound(*max)
                )
            }
            OptionKind::Combo { values, .. } => {
                format!("combo, default {default}, one of {}", values.join(", "))
            }
            OptionKind::Button => "button".to_owned(),
            OptionKind::String { .. } => format!("string, default {default:?}"),
        };
        println!("  {}: {details}", option.name);
    }
    let context = GameContext {
        game_id: "inspection",
        color: Color::White,
        seed: 0,
        initial_fen: None,
    };
    let budget = Budget::Movetime(Duration::from_millis(100));
    let limits = MoveLimits {
        budget,
        watchdog: Duration::from_secs(5),
    };
    let decision = agent
        .new_game(&context)
        .and_then(|()| agent.decide(&Game::new(), &limits))
        .map_err(|error| CliError::failure(format!("test search: {error}")))?;
    println!("Test search of 100 ms: {:?}", decision.action);
    println!(
        "  {}",
        serde_json::to_string(&decision.info).unwrap_or_default()
    );
    Ok(Status::Success)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(text: &str) -> Arguments {
        Arguments(text.split_whitespace().map(str::to_owned).collect())
    }

    #[test]
    fn options_may_appear_anywhere() {
        let mut arguments = arguments("--concurrency 3 a.toml --dry-run --progress 1");
        let options = PlayOptions::take(&mut arguments).unwrap();
        assert_eq!(
            (options.concurrency, options.progress),
            (Some(3), Duration::from_secs(1))
        );
        assert!(arguments.flag("--dry-run"));
        assert_eq!(arguments.path("file").unwrap(), Path::new("a.toml"));
    }

    #[test]
    fn mistakes_are_reported() {
        let status = |text: &str| execute(arguments(text).0).unwrap_err().status;
        for text in [
            "",
            "play a.toml",
            "run",
            "run a.toml b.toml",
            "run a.toml --fast",
            "run a.toml --concurrency",
            "run a.toml --concurrency 0",
            "run a.toml --concurrency many",
            "run missing.toml",
            "export results --format doc",
        ] {
            assert_eq!(status(text), Status::Invalid, "{text}");
        }
        assert_eq!(status("report missing"), Status::Failure);
    }
}
