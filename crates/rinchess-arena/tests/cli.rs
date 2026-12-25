//! The executable from the outside: commands, exit statuses, and signals.

mod common;

use common::{DEFAULT_SUITE, MOCK, TempDir};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn arena(arguments: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rinchess-arena"));
    command.args(arguments);
    command
}

fn run(arguments: &[&str]) -> (i32, Output) {
    let output = arena(arguments).output().unwrap();
    (output.status.code().unwrap(), output)
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn write_config(directory: &TempDir, pairs: u32, engine: &str, nodes: u32) -> PathBuf {
    let path = directory.path("experiment.toml");
    let text = format!(
        "schema_version = 1\nname = \"cli\"\nseed = 3\n\
         [tournament]\nformat = \"match\"\npairs = {pairs}\nmax_plies = 40\n\
         [openings]\npath = \"{DEFAULT_SUITE}\"\n\
         [limits]\ntype = \"nodes\"\nnodes = {nodes}\n\
         [process]\nsearch_timeout_ms = 60000\nstop_timeout_ms = 300\n\
         [[engines]]\nname = \"Native\"\ntype = \"native\"\nhash_mib = 1\n{engine}\n"
    );
    fs::write(&path, text).unwrap();
    path
}

const RANDOM: &str = "[[engines]]\nname = \"Random\"\ntype = \"random\"";

fn mock(behavior: &str) -> String {
    format!(
        "[[engines]]\nname = \"Mock\"\ntype = \"uci\"\ncommand = \"{MOCK}\"\nargs = [\"{behavior}\"]"
    )
}

#[test]
fn a_complete_experiment() {
    let directory = TempDir::new();
    let config = write_config(&directory, 2, RANDOM, 100);
    let config = config.to_str().unwrap();
    let results = directory.path("out/one");
    let results = results.to_str().unwrap();

    let (status, output) = run(&["validate", config]);
    assert_eq!(status, 0, "{}", text(&output.stderr));
    let (status, output) = run(&["run", config, "--dry-run", "--output", results]);
    assert_eq!(status, 0);
    assert_eq!(text(&output.stdout).lines().count(), 1 + 4);
    assert!(!Path::new(results).exists(), "a dry run writes nothing");

    let (status, output) = run(&["run", config, "--output", results]);
    assert_eq!(status, 0, "{}", text(&output.stderr));
    assert!(text(&output.stdout).contains("4 of 4 games completed"));
    assert!(text(&output.stderr).contains("4/4 games, 0 left"));
    let (status, output) = run(&["run", config, "--output", results]);
    assert_eq!(status, 2);
    assert!(text(&output.stderr).contains("already exists"));

    fs::remove_file(Path::new(results).join("report.md")).unwrap();
    assert_eq!(run(&["report", results]).0, 0);
    assert!(Path::new(results).join("report.md").exists());
    let (status, output) = run(&["export", results, "--format", "pgn"]);
    assert_eq!(
        (status, text(&output.stdout).matches("[Event ").count()),
        (0, 4)
    );
    let (_, output) = run(&["export", results, "--format", "csv"]);
    assert_eq!(text(&output.stdout).lines().count(), 1 + 4);
    let (status, output) = run(&["resume", results]);
    assert_eq!(status, 0);
    assert!(text(&output.stderr).contains("4 of 4 games are already complete"));
}

#[test]
fn invalid_experiments_are_explained() {
    let directory = TempDir::new();
    let config = write_config(&directory, 100, RANDOM, 0);
    let (status, output) = run(&["validate", config.to_str().unwrap()]);
    assert_eq!(status, 2);
    let message = text(&output.stderr);
    assert!(message.contains("nodes must be positive"), "{message}");
    assert!(message.contains("needs 100 openings"), "{message}");
}

#[test]
fn engine_failures_are_visible_in_the_exit_status() {
    let directory = TempDir::new();
    for (behavior, message) in [("crash", "engine-crash"), ("dies-on-new-game", "not held")] {
        let config = write_config(&directory, 1, &mock(behavior), 100);
        let results = directory.path(behavior);
        let arguments = [
            "run",
            config.to_str().unwrap(),
            "--output",
            results.to_str().unwrap(),
        ];
        let (status, output) = run(&arguments);
        assert_eq!(status, 3, "{}", text(&output.stderr));
        assert!(
            text(&output.stderr).contains(message),
            "{}",
            text(&output.stderr)
        );
    }
    let config = write_config(&directory, 1, &mock("no-uciok"), 100);
    let config_text = fs::read_to_string(&config).unwrap();
    let config_text = config_text.replace("[process]", "[process]\nstartup_timeout_ms = 200");
    fs::write(&config, config_text).unwrap();
    let (status, output) = run(&["validate", config.to_str().unwrap()]);
    assert_eq!(status, 2);
    assert!(
        text(&output.stderr).contains("no uciok"),
        "{}",
        text(&output.stderr)
    );
}

#[test]
fn oversubscription_needs_permission() {
    let directory = TempDir::new();
    let config = write_config(&directory, 1, RANDOM, 10);
    let config = config.to_str().unwrap();
    let arguments = ["run", config, "--dry-run", "--concurrency", "1000"];
    let (status, output) = run(&arguments);
    assert_eq!(status, 2);
    assert!(text(&output.stderr).contains("oversubscription"));
    assert_eq!(
        run(&[&arguments[..], &["--allow-oversubscription"]].concat()).0,
        0
    );
}

#[test]
fn engines_can_be_inspected() {
    let (status, output) = run(&["inspect-engine", MOCK, "--", "complains"]);
    assert_eq!(status, 0, "{}", text(&output.stderr));
    let output = text(&output.stdout);
    assert!(output.contains("Mock 1.0") && output.contains("Hash: spin, default 16, 1 to 1024"));
    assert_eq!(run(&["inspect-engine", MOCK, "--", "exit-at-once"]).0, 1);
}

fn wait(child: &mut Child) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status.code().expect("the arena ends in order");
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            panic!("the arena did not end");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn lines(path: &Path) -> usize {
    fs::read_to_string(path).map_or(0, |text| text.lines().count())
}

#[test]
fn signals_end_a_run_in_order_and_it_can_be_resumed() {
    for signal in ["INT", "TERM"] {
        let directory = TempDir::new();
        // The engine hangs in its third search, so the run cannot end by itself
        // for a minute.
        let marker = format!("hang-{signal}");
        let config = write_config(&directory, 2, &mock("hang"), 100);
        let config_text = fs::read_to_string(&config).unwrap();
        // The behavior is the first argument; the second identifies the process.
        let config_text = config_text.replace("[\"hang\"]", &format!("[\"hang\", \"{marker}\"]"));
        fs::write(&config, config_text).unwrap();
        let results = directory.path("r");
        let mut child = arena(&[
            "run",
            config.to_str().unwrap(),
            "--output",
            results.to_str().unwrap(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
        let is_running = || {
            let output = Command::new("ps")
                .args(["-A", "-o", "stat=,args="])
                .output()
                .unwrap();
            text(&output.stdout)
                .lines()
                .any(|line| line.contains(MOCK) && line.contains(&marker) && !line.starts_with('Z'))
        };
        let deadline = Instant::now() + Duration::from_secs(20);
        while !(results.join("games.jsonl").exists() && is_running()) {
            assert!(Instant::now() < deadline, "the run did not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        std::thread::sleep(Duration::from_millis(200));
        let begin = Instant::now();
        let id = child.id().to_string();
        assert!(
            Command::new("kill")
                .args([&format!("-{signal}"), &id])
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(wait(&mut child), 4, "{signal}");
        assert!(begin.elapsed() < Duration::from_secs(10));
        assert!(!is_running(), "{signal} left an engine behind");
        assert_eq!(
            lines(&results.join("games.jsonl")),
            0,
            "no result for the abandoned game"
        );
        assert!(results.join("report.md").exists());
    }
}

#[test]
fn a_killed_run_loses_only_the_games_in_progress() {
    let directory = TempDir::new();
    let config = write_config(&directory, 20, RANDOM, 3_000);
    let results = directory.path("r");
    let games = results.join("games.jsonl");
    let mut child = arena(&[
        "run",
        config.to_str().unwrap(),
        "--output",
        results.to_str().unwrap(),
    ])
    .stdout(Stdio::null())
    .stderr(Stdio::null())
    .spawn()
    .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while lines(&games) < 3 {
        assert!(Instant::now() < deadline, "no games were finished");
        std::thread::sleep(Duration::from_millis(2));
    }
    child.kill().unwrap();
    child.wait().unwrap();
    let (status, output) = run(&["resume", results.to_str().unwrap()]);
    assert_eq!(status, 0, "{}", text(&output.stderr));
    assert_eq!(lines(&games), 40);
    assert!(text(&output.stdout).contains("40 of 40 games completed"));
}
