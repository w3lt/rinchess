//! Files derived from the stored games.

use crate::config::{ExperimentConfig, Format, Inclusion, MaxPliesPolicy};
use crate::environment::Environment;
use crate::pgn;
use crate::stats::{Collector, PairingSummary, Summary, Tally};
use crate::store::{Store, StoreError};
use serde::Serialize;
use std::fmt::Write as _;
use std::io::{self, Write};

#[derive(Serialize)]
struct SummaryFile<'a> {
    experiment_id: &'a str,
    definition_sha256: &'a str,
    #[serde(flatten)]
    summary: &'a Summary,
}

/// Reads all games of an experiment and collects their results.
///
/// # Errors
///
/// Fails if the stored data is damaged.
pub fn collect(store: &Store) -> Result<(ExperimentConfig, Collector), StoreError> {
    let config = store.config()?;
    let mut results = Collector::new(&config, store.schedule());
    store.for_each_game(|index, record| results.add(index, &record))?;
    Ok((config, results))
}

/// Regenerates all derived files and returns the statistics.
///
/// # Errors
///
/// Fails if the stored data is damaged or a file cannot be written.
pub fn write_all(store: &Store) -> Result<Summary, StoreError> {
    let (config, results) = collect(store)?;
    let summary = results.summary(store.schedule());
    let file = SummaryFile {
        experiment_id: &store.manifest().experiment_id,
        definition_sha256: &store.manifest().definition_sha256,
        summary: &summary,
    };
    let mut json = serde_json::to_string_pretty(&file).expect("a summary is plain data");
    json.push('\n');
    store.write_derived("summary.json", &json)?;
    store.write_derived("summary.csv", &summary_csv(&summary))?;
    store.write_derived("report.md", &markdown(store, &config, &summary))?;
    for (name, format) in [
        ("games.pgn", ExportFormat::Pgn),
        ("games.csv", ExportFormat::Csv),
    ] {
        let path = store.directory().join(name);
        let failed = |error| StoreError::Io {
            path: path.clone(),
            error,
        };
        let mut file = io::BufWriter::new(std::fs::File::create(&path).map_err(failed)?);
        export(store, format, &mut file)?;
        file.flush().map_err(|error| StoreError::Io {
            path: path.clone(),
            error,
        })?;
    }
    Ok(summary)
}

/// A format for exporting games.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    /// Portable Game Notation.
    Pgn,
    /// One line per game with its result and totals.
    Csv,
}

const CSV_HEADER: &str = "game_id,pair_id,round,opening_id,white,black,result,reason,plies,\
    duration_ms,white_time_ms,black_time_ms,white_nodes,black_nodes,white_average_depth,\
    black_average_depth,white_remaining_ms,black_remaining_ms\n";

/// Writes all games in the order of the schedule.
///
/// # Errors
///
/// Fails if the stored data is damaged or the output cannot be written.
pub fn export(
    store: &Store,
    format: ExportFormat,
    output: &mut dyn Write,
) -> Result<(), StoreError> {
    let config = store.config()?;
    let mut failure = None;
    let mut write = |text: &str| {
        if failure.is_none() {
            failure = output.write_all(text.as_bytes()).err();
        }
    };
    if format == ExportFormat::Csv {
        write(CSV_HEADER);
    }
    // Games are stored as they finish. Those that finished early wait here, so
    // the output does not depend on the number of workers. Only as many wait as
    // were being played at the same time, or are missing.
    let mut waiting = std::collections::BTreeMap::new();
    let completed = store.completed();
    let next_after = |index: usize| (index..completed.len()).find(|&index| completed[index]);
    let mut next = next_after(0);
    let mut problem = None;
    store.for_each_game(|index, record| {
        let text = match format {
            ExportFormat::Pgn => pgn::export(&record, &config).unwrap_or_else(|error| {
                problem = Some(error);
                String::new()
            }),
            ExportFormat::Csv => csv_line(&record),
        };
        waiting.insert(index, text);
        while let Some(index) = next
            && let Some(text) = waiting.remove(&index)
        {
            write(&text);
            next = next_after(index + 1);
        }
    })?;
    if let Some(problem) = problem {
        return Err(StoreError::Corrupt {
            path: store.directory().to_owned(),
            problem,
        });
    }
    match failure {
        Some(error) => Err(StoreError::Io {
            path: "output".into(),
            error,
        }),
        None => Ok(()),
    }
}

/// Quotes a CSV field if necessary (RFC 4180).
fn csv_field(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

/// Unavailable values are empty fields.
fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(String::new, |value| value.to_string())
}

fn csv_line(record: &crate::record::GameRecord) -> String {
    let (white, black) = (&record.white, &record.black);
    let nodes = |side: &crate::record::SideRecord| {
        optional((side.totals.node_reports > 0).then_some(side.totals.nodes))
    };
    let depth = |side: &crate::record::SideRecord| {
        let totals = side.totals;
        let average = totals.depth_sum as f64 / f64::from(totals.depth_reports.max(1));
        optional((totals.depth_reports > 0).then(|| format!("{average:.2}")))
    };
    let millis = |micros: u64| format!("{:.3}", micros as f64 / 1_000.0);
    let fields = [
        record.game_id.clone(),
        optional(record.pair_id.as_ref()),
        record.round.to_string(),
        record.opening_id.clone(),
        csv_field(&white.engine),
        csv_field(&black.engine),
        record.result.to_string(),
        record.reason.to_string(),
        record.plies.to_string(),
        millis(record.duration_us),
        millis(white.totals.time_us),
        millis(black.totals.time_us),
        nodes(white),
        nodes(black),
        depth(white),
        depth(black),
        optional(white.remaining_ms),
        optional(black.remaining_ms),
    ];
    fields.join(",") + "\n"
}

fn summary_csv(summary: &Summary) -> String {
    let mut text = String::from(
        "engine,opponent,games,wins,draws,losses,cut_offs,score,elo,score_low,score_high,elo_low,\
         elo_high,pairs,pair_0,pair_0.5,pair_1,pair_1.5,pair_2,incomplete_pairs,inference_games,\
         inference_wins,inference_draws,inference_losses,inference_cut_offs\n",
    );
    for pairing in &summary.pairings {
        let tally = pairing.tally;
        let estimate = pairing.estimate.as_ref();
        let scores = estimate.and_then(|estimate| estimate.score_interval);
        let elos = estimate.and_then(|estimate| estimate.elo_interval);
        let mut fields = vec![
            csv_field(&pairing.engine),
            csv_field(&pairing.opponent),
            tally.games().to_string(),
            tally.wins.to_string(),
            tally.draws.to_string(),
            tally.losses.to_string(),
            tally.cut_offs.to_string(),
            optional(estimate.map(|estimate| estimate.score)),
            optional(estimate.map(|estimate| estimate.elo)),
            optional(scores.map(|scores| scores.0)),
            optional(scores.map(|scores| scores.1)),
            optional(elos.map(|elos| elos.0)),
            optional(elos.map(|elos| elos.1)),
            optional(pairing.complete_pairs),
        ];
        match pairing.pentanomial {
            Some(counts) => fields.extend(counts.map(|count| count.to_string())),
            None => fields.extend(std::iter::repeat_n(String::new(), 5)),
        }
        let used = pairing.inference_tally;
        fields.push(optional(pairing.incomplete_pairs));
        fields.extend(
            [
                used.games(),
                used.wins,
                used.draws,
                used.losses,
                used.cut_offs,
            ]
            .map(|count| count.to_string()),
        );
        text += &fields.join(",");
        text.push('\n');
    }
    text
}

fn percent(score: f64) -> String {
    format!("{:.1}%", 100.0 * score)
}

fn number(value: Option<f64>, digits: usize) -> String {
    value.map_or_else(|| "n/a".to_owned(), |value| format!("{value:.digits$}"))
}

/// Writes `+wins =draws -losses`, and cut-off games if there are any.
pub fn tally(tally: Tally) -> String {
    let mut text = format!("+{} ={} -{}", tally.wins, tally.draws, tally.losses);
    if tally.cut_offs > 0 {
        let _ = write!(text, " *{}", tally.cut_offs);
    }
    text
}

/// Contrasts all completed games of a pairing with those that the estimate is
/// based on, in two or three lines.
pub fn basis(pairing: &PairingSummary) -> String {
    let used = pairing.inference_tally;
    let mut text = format!(
        "Raw results, all completed games: {}\n",
        tally(pairing.tally)
    );
    match pairing.complete_pairs {
        Some(pairs) => {
            let _ = write!(text, "Paired inference: {pairs} complete pairs, ");
        }
        None => text += "Inference: ",
    }
    let _ = write!(text, "{} games: {}", used.games(), tally(used));
    if let Some(count) = pairing.incomplete_pairs.filter(|&count| count > 0) {
        let _ = write!(
            text,
            "\nLeft out of the inference: {count} pair{} with an excluded or missing game",
            if count == 1 { "" } else { "s" }
        );
    }
    text
}

/// Describes the estimate of a pairing in one or two lines.
pub fn estimate(pairing: &PairingSummary) -> String {
    let Some(estimate) = &pairing.estimate else {
        return "no complete results".to_owned();
    };
    let mut text = format!(
        "score {}, relative Elo {}",
        percent(estimate.score),
        estimate.elo
    );
    if let (Some(score), Some(elo)) = (estimate.score_interval, estimate.elo_interval) {
        let _ = write!(
            text,
            "\n95% CI: score [{}, {}], Elo [{}, {}] from {} clusters ({})",
            percent(score.0),
            percent(score.1),
            elo.0,
            elo.1,
            estimate.clusters,
            estimate.cluster_unit
        );
    }
    if let Some(note) = &estimate.note {
        let _ = write!(text, "\n{note}");
    }
    text
}

fn environment(environment: &Environment) -> String {
    format!(
        "{} ({} {}), {} logical cores, arena {} ({} build), commit {}{}, {}",
        environment.cpu.as_deref().unwrap_or("unknown processor"),
        environment.os,
        environment.arch,
        environment.logical_cores,
        environment.arena_version,
        environment.profile,
        environment
            .git_commit
            .get(..12)
            .unwrap_or(&environment.git_commit),
        if environment.git_dirty == "true" {
            " with uncommitted changes"
        } else {
            ""
        },
        environment.rustc,
    )
}

fn markdown(store: &Store, config: &ExperimentConfig, summary: &Summary) -> String {
    let manifest = store.manifest();
    let mut text = String::new();
    let mut line = |content: String| {
        text += &content;
        text.push('\n');
    };
    line(format!("# {}\n", manifest.experiment_id));
    if let Some(description) = &config.description {
        line(format!("{description}\n"));
    }
    line(
        "Generated from `games.jsonl`. Elo values are logistic, relative to the named opponent \
         under the conditions below, and not comparable with any rating list.\n"
            .to_owned(),
    );

    line("## Conditions\n".to_owned());
    line(format!("- Budget: {}", config.limits));
    for engine in &config.engines {
        if let Some(limits) = engine
            .own_limits()
            .filter(|&limits| limits != config.limits)
        {
            line(format!(
                "- **Asymmetric budget**: {} has {limits}",
                engine.name()
            ));
        }
    }
    line(format!(
        "- Openings: {} (SHA-256 `{}`), {}",
        manifest.opening_suite,
        &manifest.opening_suite_sha256[..12],
        if config.is_paired() {
            "each played with both colors"
        } else {
            "not paired"
        }
    ));
    let policy = serde_json::to_string(&config.tournament.draw_policy).unwrap_or_default();
    line(format!("- Draw policy: {}", policy.trim_matches('"')));
    let includes = |inclusion| match inclusion {
        Inclusion::Include => "counted as losses",
        Inclusion::Exclude => "excluded",
    };
    line(format!(
        "- Forfeits on time or by illegal actions are {}; engine failures are {}",
        includes(config.statistics.forfeits),
        includes(config.statistics.engine_failures)
    ));
    if let Some(limit) = config.tournament.max_plies {
        let treatment = match config.statistics.max_plies {
            MaxPliesPolicy::Draw => "counted as half a point",
            MaxPliesPolicy::Exclude => "excluded",
        };
        line(format!(
            "- Games are cut off after {limit} plies and {treatment}"
        ));
    }
    line(format!("- Seed: {}", manifest.seed));
    for session in &manifest.sessions {
        line(format!(
            "- Session {}: {} worker{} on {}",
            session.started_at,
            session.workers,
            if session.workers == 1 { "" } else { "s" },
            environment(&session.environment)
        ));
    }

    line("\n## Engines\n".to_owned());
    line("| Engine | Program | Threads | Binary | Fingerprint |".to_owned());
    line("|---|---|---:|---|---|".to_owned());
    for engine in &manifest.engines {
        line(format!(
            "| {} | {} | {} | `{}` | `{}` |",
            engine.name,
            engine.program.replace('|', "/"),
            engine
                .threads
                .map_or_else(|| "n/a".to_owned(), |threads| threads.to_string()),
            &engine.binary_sha256[..12],
            engine.fingerprint
        ));
    }
    for engine in &manifest.engines {
        for skipped in &engine.skipped_options {
            line(format!("\nSkipped setting of {}: {skipped}", engine.name));
        }
    }

    line("\n## Games\n".to_owned());
    line(format!(
        "{} of {} scheduled games completed, {} of them excluded from the statistics. The results \
         here and under *Participants* are raw: they show all completed games, with `*` for \
         those cut off without a result.",
        summary.completed_games, summary.scheduled_games, summary.excluded_games
    ));
    line(format!(
        "White won {}, Black won {}, {} drawn, {} cut off. Average length: {} plies after the \
         opening.\n",
        summary.white_wins,
        summary.black_wins,
        summary.draws,
        summary.cut_offs,
        number(summary.average_plies, 1)
    ));
    line("| Reason | Games |".to_owned());
    line("|---|---:|".to_owned());
    for (reason, count) in &summary.reasons {
        line(format!("| {reason} | {count} |"));
    }

    line("\n## Participants\n".to_owned());
    if config.tournament.format == Format::SelfPlay {
        line("Both players are the same engine, so its own score is always 50%.\n".to_owned());
    }
    line(
        "| Engine | Score | All | White | Black | ms/move | Nodes/move | Total nodes | Depth | \
         Time forfeits | Illegal | Crashes | Hangs |"
            .to_owned(),
    );
    line("|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|".to_owned());
    for participant in &summary.participants {
        line(format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            participant.name,
            participant.score.map_or_else(|| "n/a".to_owned(), percent),
            tally(participant.tally),
            tally(participant.as_white),
            tally(participant.as_black),
            number(participant.average_move_time_ms, 2),
            number(participant.average_nodes, 0),
            participant
                .total_nodes
                .map_or_else(|| "n/a".to_owned(), |nodes| nodes.to_string()),
            number(participant.average_depth, 2),
            participant.time_forfeits,
            participant.illegal_moves,
            participant.crashes,
            participant.hangs
        ));
    }
    line(
        "\nThe score is the average over the games that are not excluded. It is descriptive. \
         Estimates are given per pairing.\n\nNodes and depths are what each engine reports, \
         averaged over the moves for which it does. Different programs count differently."
            .to_owned(),
    );

    if !summary.pairings.is_empty() {
        line("\n## Pairings\n".to_owned());
    }
    for pairing in &summary.pairings {
        line(format!(
            "### {} against {}\n",
            pairing.engine, pairing.opponent
        ));
        for part in basis(pairing).lines() {
            line(format!("- {part}"));
        }
        if let Some(counts) = pairing.pentanomial {
            line(format!(
                "- Complete pairs scoring 0, 0.5, 1, 1.5, 2: {counts:?}"
            ));
        }
        for part in estimate(pairing).lines() {
            line(format!("- {part}"));
        }
        line(String::new());
    }

    if let Some(sprt) = &summary.sprt {
        line("## Sequential test\n".to_owned());
        line(format!(
            "- Hypotheses: H0 is {:+} Elo, H1 is {:+} Elo; alpha = {}, beta = {}",
            sprt.elo0, sprt.elo1, sprt.alpha, sprt.beta
        ));
        line(format!(
            "- Log-likelihood ratio {:.3} between the bounds {:.3} and {:.3}",
            sprt.llr, sprt.lower_bound, sprt.upper_bound
        ));
        let status = serde_json::to_string(&sprt.status).unwrap_or_default();
        line(format!(
            "- Status: **{}**, {}",
            status.trim_matches('"'),
            sprt.stopping_reason
        ));
        line(format!(
            "- Based on the first {} complete pairs of at most {}, with scores {:?}; {} excluded, \
             {} completed but not used",
            sprt.pairs, sprt.max_pairs, sprt.pentanomial, sprt.excluded_pairs, sprt.unused_pairs
        ));
        line(
            "- The estimates above include pairs completed after the decision and are not \
             corrected for stopping early, which biases them away from zero"
                .to_owned(),
        );
    }
    text
}
