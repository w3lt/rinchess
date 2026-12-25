//! Which games enter the statistics: raw results against paired inference.

mod common;

use common::{DEFAULT_SUITE, TempDir, experiment, play};
use rinchess_arena::config::{Experiment, MaxPliesPolicy};
use rinchess_arena::record::{EndReason, GameRecord, GameResult};
use rinchess_arena::report;
use rinchess_arena::schedule::Schedule;
use rinchess_arena::sprt::{SprtStatus, log_likelihood_ratio};
use rinchess_arena::stats::{Collector, Summary, Tally};

/// Results of the first engine in both games of each pair. `*` is a cut-off
/// game, `!` a crash of the opponent, and `?` a game that is missing.
const PAIRS: [&str; 20] = [
    "WW", "*W", "WW", "WD", "WW", "WL", "WW", "**", "WW", "WD", "WW", "WW", "W*", "WW", "WL", "WW",
    "WD", "WW", "WW", "WW",
];

fn paired_match(pairs: usize, max_plies: u32, statistics: &str) -> Experiment {
    experiment(&format!(
        "[tournament]\nformat = \"match\"\npairs = {pairs}\nmax_plies = {max_plies}\n\
         [openings]\npath = \"{DEFAULT_SUITE}\"\n[limits]\ntype = \"depth\"\ndepth = 1\n\
         {statistics}\n[sprt]\nelo0 = 0\nelo1 = 5\n\
         [[engines]]\nname = \"A\"\ntype = \"random\"\n\
         [[engines]]\nname = \"B\"\ntype = \"random\"\n"
    ))
}

/// Summarizes invented results. Everything else in the records is real.
fn summarize(pairs: &[&str], statistics: &str) -> Summary {
    let experiment = paired_match(pairs.len(), 1, statistics);
    let directory = TempDir::new();
    let records = play(&experiment, &directory.path("r"), 2)
        .unwrap()
        .records();
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let mut results = Collector::new(&experiment.config, &schedule);
    let outcomes = pairs.iter().flat_map(|pair| pair.chars());
    for (index, (mut record, outcome)) in records.into_iter().zip(outcomes).enumerate() {
        if outcome != '?' {
            invent(&mut record, outcome);
            results.add(index, &record);
        }
    }
    results.summary(&schedule)
}

fn invent(record: &mut GameRecord, outcome: char) {
    let is_white = record.white.engine == "A";
    let (result, reason) = match outcome {
        '*' => (GameResult::Unfinished, EndReason::MaxPlies),
        'D' => (GameResult::Draw, EndReason::Stalemate),
        'W' | 'L' => (win((outcome == 'W') == is_white), EndReason::Checkmate),
        '!' => (win(is_white), EndReason::EngineCrash),
        _ => panic!("{outcome}"),
    };
    (record.result, record.reason) = (result, reason);
}

fn win(is_white: bool) -> GameResult {
    if is_white {
        GameResult::WhiteWins
    } else {
        GameResult::BlackWins
    }
}

const fn tally(wins: u64, draws: u64, losses: u64, cut_offs: u64) -> Tally {
    Tally {
        wins,
        draws,
        losses,
        cut_offs,
    }
}

#[test]
fn cut_off_games_leave_paired_inference_by_default() {
    let summary = summarize(&PAIRS, "");
    let pairing = &summary.pairings[0];
    // Raw results show every game.
    assert_eq!(pairing.tally, tally(31, 3, 2, 4));
    assert_eq!(summary.participants[0].tally, pairing.tally);
    assert_eq!((summary.cut_offs, summary.excluded_games), (4, 4));
    // Games that were finished count for the average score, but not for the
    // inference if their partner was cut off.
    assert_eq!(summary.participants[0].score, Some(32.5 / 36.0));
    assert_eq!(pairing.inference_tally, tally(29, 3, 2, 0));
    assert_eq!(pairing.pentanomial, Some([0, 0, 2, 3, 12]));
    assert_eq!(
        (pairing.complete_pairs, pairing.incomplete_pairs),
        (Some(17), Some(3)),
        "a pair with two cut-off games is reported too"
    );
    let estimate = pairing.estimate.as_ref().unwrap();
    assert_eq!((estimate.games, estimate.clusters), (34, 17));
    assert_eq!(estimate.score, 30.5 / 34.0);
    assert!(estimate.score_interval.is_some());
}

#[test]
fn excluded_pairs_have_no_influence_on_the_estimate() {
    let without: Vec<&str> = PAIRS
        .iter()
        .map(|pair| if pair.contains('*') { "??" } else { pair })
        .collect();
    let expected = summarize(&without, "");
    let found = summarize(&PAIRS, "");
    // This includes the bounds of the bootstrap intervals.
    assert_eq!(found.pairings[0].estimate, expected.pairings[0].estimate);
    assert_eq!(
        found.pairings[0].pentanomial,
        expected.pairings[0].pentanomial
    );
}

#[test]
fn sequential_tests_pass_over_excluded_pairs() {
    let sprt = summarize(&PAIRS, "").sprt.unwrap();
    assert_eq!(sprt.pentanomial, [0, 0, 2, 3, 12]);
    assert_eq!((sprt.pairs, sprt.excluded_pairs), (17, 3));
    assert_eq!(sprt.status, SprtStatus::Undecided);
    assert_eq!(sprt.unused_pairs, 0, "excluded pairs do not block it");
    assert_eq!(
        sprt.llr,
        log_likelihood_ratio(&[0, 0, 2, 3, 12], sprt.elo0, sprt.elo1)
    );
}

#[test]
fn half_points_for_cut_off_games_are_an_option() {
    let summary = summarize(&PAIRS, "[statistics]\nmax_plies = \"draw\"");
    let pairing = &summary.pairings[0];
    assert_eq!(
        pairing.tally,
        tally(31, 3, 2, 4),
        "raw results are the same"
    );
    assert_eq!(pairing.inference_tally, pairing.tally);
    assert_eq!(summary.excluded_games, 0);
    assert_eq!(pairing.pentanomial, Some([0, 0, 3, 5, 12]));
    assert_eq!(
        (pairing.complete_pairs, pairing.incomplete_pairs),
        (Some(20), Some(0))
    );
    assert_eq!(pairing.estimate.as_ref().unwrap().score, 34.5 / 40.0);
    let sprt = summary.sprt.unwrap();
    assert_eq!(sprt.pentanomial, [0, 0, 3, 5, 12]);
    assert_eq!((sprt.pairs, sprt.excluded_pairs), (20, 0));
}

#[test]
fn engine_failures_and_missing_games_are_told_apart_from_the_inference_too() {
    let summary = summarize(&["WW", "!W", "LL", "D?", "??"], "");
    let pairing = &summary.pairings[0];
    assert_eq!(pairing.tally, tally(4, 1, 2, 0), "a crash is a raw loss");
    assert_eq!(pairing.inference_tally, tally(2, 0, 2, 0));
    assert_eq!(pairing.pentanomial, Some([1, 0, 0, 0, 1]));
    assert_eq!(
        (pairing.complete_pairs, pairing.incomplete_pairs),
        (Some(2), Some(2)),
        "a pair that has not begun is not incomplete"
    );
    assert_eq!(summary.excluded_games, 1);
}

#[test]
fn reports_show_both_raw_results_and_the_inference_subset() {
    let directory = TempDir::new();
    let read = |name: &str, statistics: &str| {
        // One ply is never enough to finish a game of the default suite.
        let path = directory.path(name);
        let outcome = play(&paired_match(3, 1, statistics), &path, 1).unwrap();
        report::write_all(&outcome.store).unwrap();
        let file = |name: &str| std::fs::read_to_string(path.join(name)).unwrap();
        (file("report.md"), file("summary.csv"))
    };
    let (text, csv) = read("exclude", "");
    for expected in [
        "Games are cut off after 1 plies and excluded",
        "- Raw results, all completed games: +0 =0 -0 *6",
        "- Paired inference: 0 complete pairs, 0 games: +0 =0 -0",
        "Left out of the inference: 3 pairs with an excluded or missing game",
        "- no complete results",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
    let row = |csv: &str| csv.lines().nth(1).unwrap().to_owned();
    assert!(row(&csv).starts_with("A,B,6,0,0,0,6,,"), "{csv}");
    assert!(row(&csv).ends_with(",0,0,0,0,0,0,3,0,0,0,0,0"), "{csv}");

    let (text, csv) = read("draw", "[statistics]\nmax_plies = \"draw\"");
    for expected in [
        "Games are cut off after 1 plies and counted as half a point",
        "- Raw results, all completed games: +0 =0 -0 *6",
        "- Paired inference: 3 complete pairs, 6 games: +0 =0 -0 *6",
        "- score 50.0%",
    ] {
        assert!(text.contains(expected), "{expected}\n{text}");
    }
    assert!(row(&csv).ends_with(",3,0,0,3,0,0,0,6,0,0,0,6"), "{csv}");
}

#[test]
fn the_default_policy_is_to_exclude() {
    let policy = |text| paired_match(1, 1, text).config.statistics.max_plies;
    assert_eq!(policy(""), MaxPliesPolicy::Exclude);
    assert_eq!(
        policy("[statistics]\nbootstrap_samples = 1000"),
        MaxPliesPolicy::Exclude
    );
    assert_eq!(
        policy("[statistics]\nmax_plies = \"draw\""),
        MaxPliesPolicy::Draw
    );
}
