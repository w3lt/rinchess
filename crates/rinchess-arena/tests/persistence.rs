//! Interruption, recovery, and detection of anything that must not be mixed.

mod common;

use common::{DEFAULT_SUITE, MOCK, TempDir, experiment, native_match, play, play_with, records};
use rinchess_arena::agents::StandardFactory;
use rinchess_arena::config::Experiment;
use rinchess_arena::report::{self, ExportFormat};
use rinchess_arena::runner::{Event, SessionEnd};
use rinchess_arena::schedule::Schedule;
use rinchess_arena::store::{Session, Store, StoreError};
use rinchess_search::SearchControl;
use std::fs;
use std::io::Write;
use std::path::Path;

const DERIVED: [&str; 5] = [
    "summary.json",
    "summary.csv",
    "report.md",
    "games.pgn",
    "games.csv",
];

/// Plays some games and then interrupts the experiment.
fn interrupted(experiment: &Experiment, path: &Path, after: usize) {
    let cancel = SearchControl::new();
    let mut finished = 0;
    let outcome = play_with(experiment, path, 2, None, &cancel, |event| {
        if matches!(event, Event::Finished { .. }) {
            finished += 1;
            if finished == after {
                cancel.stop();
            }
        }
    })
    .unwrap();
    assert_eq!(outcome.session.end, SessionEnd::Cancelled);
    assert!((after..12).contains(&outcome.records().len()));
}

#[test]
fn interrupted_experiments_continue_without_duplicates() {
    let experiment = native_match(6, 1_000);
    let directory = TempDir::new();
    let (whole, parts) = (directory.path("whole"), directory.path("parts"));
    let expected: Vec<_> = play(&experiment, &whole, 2)
        .unwrap()
        .records()
        .into_iter()
        .map(|record| (record.game_id, record.moves, record.result))
        .collect();
    interrupted(&experiment, &parts, 3);
    let outcome = play(&experiment, &parts, 1).unwrap();
    let found: Vec<_> = outcome
        .records()
        .into_iter()
        .map(|record| (record.game_id, record.moves, record.result))
        .collect();
    assert_eq!(found, expected);
    assert_eq!(outcome.store.manifest().sessions.len(), 2);
    let again = play(&experiment, &parts, 1).unwrap();
    assert_eq!(again.session.finished, 0, "nothing is left");
}

#[test]
fn an_incomplete_last_line_is_replaced() {
    let experiment = native_match(2, 200);
    let directory = TempDir::new();
    let path = directory.path("r");
    play(&experiment, &path, 1).unwrap();
    let games = path.join("games.jsonl");
    let text = fs::read(&games).unwrap();
    // Every way the last write could have been cut short.
    let last = text[..text.len() - 1]
        .iter()
        .rposition(|&byte| byte == b'\n')
        .unwrap()
        + 1;
    for end in [last + 1, last + 500, text.len() - 1] {
        fs::write(&games, &text[..end]).unwrap();
        let store = Store::open(&path).unwrap();
        assert_eq!(store.completed().iter().filter(|&&done| done).count(), 3);
        let outcome = play(&experiment, &path, 1).unwrap();
        assert_eq!(
            (outcome.session.finished, outcome.records().len()),
            (1, 4),
            "cut at {end}"
        );
    }
}

#[test]
fn damaged_records_are_found() {
    let directory = TempDir::new();
    let path = directory.path("r");
    play(&native_match(2, 200), &path, 1).unwrap();
    let games = path.join("games.jsonl");
    let text = fs::read_to_string(&games).unwrap();
    let first = text.lines().next().unwrap();
    for (damaged, expected) in [
        (text.replacen("\"plies\":", "\"plies\":1", 1), "checksum"),
        (
            text.replacen("\"schema_version\":1", "\"schema_version\":", 1),
            "checksum",
        ),
        (text.replacen(first, "", 1), "too short"),
        (
            text.replacen(
                first,
                "{\"game_id\":\"not a record, but long enough for one\"}",
                1,
            ),
            "checksum",
        ),
        (format!("{text}{first}\n"), "twice"),
    ] {
        fs::write(&games, damaged).unwrap();
        let error = Store::open(&path).unwrap_err();
        assert!(matches!(error, StoreError::Corrupt { .. }));
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

#[test]
fn records_of_another_experiment_are_rejected() {
    let directory = TempDir::new();
    let (one, two) = (directory.path("one"), directory.path("two"));
    play(&native_match(1, 100), &one, 1).unwrap();
    play(&native_match(1, 200), &two, 1).unwrap();
    fs::copy(one.join("games.jsonl"), two.join("games.jsonl")).unwrap();
    let error = Store::open(&two).unwrap_err().to_string();
    assert!(
        error.contains("contradicts the schedule or the manifest"),
        "{error}"
    );
}

#[test]
fn modified_configurations_and_schedules_are_rejected() {
    let directory = TempDir::new();
    let path = directory.path("r");
    play(&native_match(1, 200), &path, 1).unwrap();
    let config = path.join("config.toml");
    let text = fs::read_to_string(&config).unwrap();
    fs::write(&config, text.replace("nodes = 200", "nodes = 300")).unwrap();
    let store = Store::open(&path).unwrap();
    assert!(store.config().unwrap_err().to_string().contains("modified"));
    let error = play(&store.experiment().unwrap(), &path, 1).err().unwrap();
    assert!(
        error.to_string().contains("the configuration was modified"),
        "{error}"
    );
    // The number of workers is no part of the experiment.
    fs::write(&config, text.replace("concurrency = 1", "concurrency = 3")).unwrap();
    assert!(Store::open(&path).unwrap().config().is_ok());

    let schedule = path.join("schedule.json");
    let text = fs::read_to_string(&schedule).unwrap();
    fs::write(&schedule, text.replacen("\"round\": 1", "\"round\": 2", 1)).unwrap();
    assert!(
        Store::open(&path)
            .unwrap_err()
            .to_string()
            .contains("modified")
    );
}

/// A match on files that the test may modify.
fn with_own_files(directory: &TempDir) -> Experiment {
    fs::copy(DEFAULT_SUITE, directory.path("suite.toml")).unwrap();
    fs::copy(MOCK, directory.path("engine")).unwrap();
    experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = 1\nmax_plies = 4\n\
         [openings]\npath = \"{}\"\n[limits]\ntype = \"depth\"\ndepth = 1\n\
         [[engines]]\nname = \"A\"\ntype = \"uci\"\ncommand = \"{}\"\n\
         [[engines]]\nname = \"B\"\ntype = \"random\"\n",
        directory.path("suite.toml").display(),
        directory.path("engine").display()
    ))
}

#[test]
fn modified_files_are_rejected_when_resuming() {
    let directory = TempDir::new();
    let experiment = with_own_files(&directory);
    let path = directory.path("r");
    play(&experiment, &path, 1).unwrap();
    let reload = || Store::open(&path).unwrap().experiment().unwrap();
    assert!(play(&reload(), &path, 1).is_ok(), "nothing has changed yet");

    let suite = directory.path("suite.toml");
    let text = fs::read_to_string(&suite).unwrap();
    fs::write(&suite, format!("{text}\n# a comment\n")).unwrap();
    let error = play(&reload(), &path, 1).err().unwrap().to_string();
    assert!(error.contains("the opening suite was modified"), "{error}");
    fs::write(&suite, text).unwrap();

    // Bytes after the end of an executable do not keep it from running.
    let engine = directory.path("engine");
    fs::OpenOptions::new()
        .append(true)
        .open(&engine)
        .unwrap()
        .write_all(b"x")
        .unwrap();
    // On some systems a modified executable is not even started.
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    if let Ok((_, engines)) = StandardFactory::new(&experiment.config, &SearchControl::new()) {
        let store = Store::open(&path).unwrap();
        let error = store
            .check_compatible(&reload(), &schedule, &engines)
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("the executable of engine A changed"),
            "{error}"
        );
    }
}

#[test]
fn existing_experiments_are_not_overwritten() {
    let directory = TempDir::new();
    let path = directory.path("r");
    let experiment = native_match(1, 100);
    play(&experiment, &path, 1).unwrap();
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let error = Store::create(&path, &experiment, &schedule, &[]).unwrap_err();
    assert!(matches!(error, StoreError::Io { .. }));
    assert_eq!(records(&Store::open(&path).unwrap()).len(), 2);
}

#[test]
fn only_one_process_can_write() {
    let directory = TempDir::new();
    let path = directory.path("r");
    play(&native_match(1, 100), &path, 1).unwrap();
    let writer = Store::open(&path)
        .unwrap()
        .begin_session(Session::now(1))
        .unwrap();
    let error = Store::open(&path)
        .unwrap()
        .begin_session(Session::now(1))
        .unwrap_err();
    assert!(matches!(error, StoreError::Locked(_)), "{error}");
    assert!(Store::open(&path).is_ok(), "reading is always possible");
    drop(writer);
    assert!(
        Store::open(&path)
            .unwrap()
            .begin_session(Session::now(1))
            .is_ok()
    );
}

#[test]
fn a_game_cannot_be_stored_twice() {
    let directory = TempDir::new();
    let path = directory.path("r");
    let record = play(&native_match(1, 100), &path, 1)
        .unwrap()
        .records()
        .remove(0);
    let mut writer = Store::open(&path)
        .unwrap()
        .begin_session(Session::now(1))
        .unwrap();
    assert!(
        writer
            .append(&record)
            .unwrap_err()
            .to_string()
            .contains("already complete")
    );
    let mut impossible = record;
    impossible.moves += " a1a8";
    assert!(writer.append(&impossible).is_err());
}

#[test]
fn derived_files_can_be_regenerated_exactly() {
    let directory = TempDir::new();
    let path = directory.path("r");
    let outcome = play(&native_match(3, 300), &path, 3).unwrap();
    report::write_all(&outcome.store).unwrap();
    let read = || DERIVED.map(|name| fs::read_to_string(path.join(name)).unwrap());
    let before = read();
    for name in DERIVED {
        fs::remove_file(path.join(name)).unwrap();
    }
    report::write_all(&Store::open(&path).unwrap()).unwrap();
    assert_eq!(read(), before);
    // Games are exported in the order of the schedule, not of completion.
    let mut pgn = Vec::new();
    report::export(&outcome.store, ExportFormat::Pgn, &mut pgn).unwrap();
    let pgn = String::from_utf8(pgn).unwrap();
    let ids: Vec<_> = pgn
        .lines()
        .filter(|line| line.starts_with("[GameId"))
        .collect();
    assert_eq!(ids.len(), 6);
    assert!(ids.is_sorted());
}

#[test]
fn results_can_be_evaluated_without_the_engines() {
    let directory = TempDir::new();
    let experiment = with_own_files(&directory);
    let path = directory.path("r");
    play(&experiment, &path, 1).unwrap();
    fs::remove_file(directory.path("engine")).unwrap();
    fs::remove_file(directory.path("suite.toml")).unwrap();
    report::write_all(&Store::open(&path).unwrap()).unwrap();
}

#[test]
fn stored_files_do_not_reveal_where_the_project_is() {
    let directory = TempDir::new();
    let mut experiment = with_own_files(&directory);
    experiment.config.tournament.concurrency = 1;
    let path = directory.path("r");
    play(&experiment, &path, 1).unwrap();
    for name in [
        "config.toml",
        "manifest.json",
        "schedule.json",
        "games.jsonl",
    ] {
        let text = fs::read_to_string(path.join(name)).unwrap();
        assert!(
            !text.contains(directory.path("").to_str().unwrap()),
            "{name}"
        );
    }
    assert!(
        fs::read_to_string(path.join("config.toml"))
            .unwrap()
            .contains("\"../engine\"")
    );
}
