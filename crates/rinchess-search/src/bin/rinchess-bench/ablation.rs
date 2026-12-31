//! The ablation study: what each technique contributes.

use crate::measure::{self, Budget, Experiment, Record, Variant};
use crate::output;
use crate::positions::BenchmarkPosition;
use crate::system::Metadata;
use crate::variant;
use rinchess_search::StandardEvaluator;
use std::fmt::Write;
use std::path::Path;
use std::time::Duration;

/// The size of the study.
pub(crate) struct Plan {
    pub(crate) depth: u32,
    pub(crate) deep_depth: u32,
    pub(crate) nodes: u64,
    pub(crate) repetitions: u32,
}

impl Default for Plan {
    fn default() -> Self {
        Self {
            depth: 4,
            deep_depth: 6,
            nodes: 500_000,
            repetitions: 5,
        }
    }
}

/// The configurations, each adding one technique to the one before. A to G
/// solve the same minimax problem; H and I change it.
const VARIANTS: [(&str, &str); 9] = [
    ("A plain negamax", "plain-negamax"),
    ("B alpha-beta", "alpha-beta"),
    ("C B + move ordering", "alpha-beta-ordering"),
    ("D C + transposition table", "alpha-beta-ordering-tt"),
    (
        "E D + PVS",
        "alpha-beta-ordering-tt principal_variation_search=true",
    ),
    (
        "F E + iterative deepening",
        "alpha-beta-ordering-tt principal_variation_search=true iterative_deepening=true \
         order_pv=true",
    ),
    (
        "G F + aspiration windows",
        "alpha-beta-ordering-tt principal_variation_search=true iterative_deepening=true \
         order_pv=true aspiration_windows=true",
    ),
    (
        "H G + quiescence",
        "alpha-beta-ordering-tt principal_variation_search=true iterative_deepening=true \
         order_pv=true aspiration_windows=true quiescence=true",
    ),
    ("I preset full", "full"),
];
/// The number of variants, from A on, that must agree on every score.
const EQUIVALENT: usize = 7;
/// The first variant fast enough for the deep experiment.
const FIRST_DEEP: usize = 2;

/// Runs the study and returns the files to write: a report and the raw data.
/// `source` is the file that the positions were read from.
pub(crate) fn run(
    plan: &Plan,
    source: &Path,
    positions: &[BenchmarkPosition],
    evaluator: &StandardEvaluator,
) -> Result<Vec<(&'static str, String)>, String> {
    // Collected first, so that files written later do not count as changes.
    let metadata = Metadata::collect();
    let variants = VARIANTS
        .iter()
        .map(|(label, config)| variant(&format!("{label}:{config}")))
        .collect::<Result<Vec<_>, _>>()?;
    let iterative = variants
        .iter()
        .map(|variant| {
            let mut variant = variant.clone();
            variant.config.iterative_deepening = true;
            variant
        })
        .collect::<Vec<_>>();
    let measure = |variants: &'_ [Variant], budget, repetitions| -> Result<Table, String> {
        let records = measure::run(&Experiment {
            positions,
            variants,
            evaluator,
            budget,
            repetitions,
            warm: false,
        })?;
        Table::new(&metadata, variants, &records)
    };

    let common = measure(
        &variants[..EQUIVALENT],
        Budget::Depth(plan.depth),
        plan.repetitions,
    )?;
    common.require_equal_scores(EQUIVALENT)?;
    let deep = measure(
        &variants[FIRST_DEEP..],
        Budget::Depth(plan.deep_depth),
        plan.repetitions,
    )?;
    deep.require_equal_scores(EQUIVALENT - FIRST_DEEP)?;
    let nodes = measure(&iterative, Budget::Nodes(plan.nodes), 1)?;

    let report = report(
        plan,
        &metadata,
        source,
        positions,
        evaluator,
        [&common, &deep, &nodes],
    );
    Ok(vec![
        ("ablation.md", report),
        ("ablation-common-depth.json", common.json),
        ("ablation-deep.json", deep.json),
        ("ablation-fixed-nodes.json", nodes.json),
    ])
}

/// The results of one experiment, summed over all positions.
struct Table {
    rows: Vec<Row>,
    positions: usize,
    json: String,
}

struct Row {
    label: String,
    nodes: u64,
    quiescence_nodes: u64,
    /// The total time of each repetition, ascending.
    times: Vec<Duration>,
    /// Positions with the same score and move as the first variant.
    equal_scores: usize,
    equal_moves: usize,
    /// Completed depths, ascending.
    depths: Vec<u32>,
    cutoffs: u64,
    first_move_cutoffs: u64,
    probes: u64,
    hits: u64,
    usable_hits: u64,
    table_cutoffs: u64,
    occupancy: u32,
}

impl Table {
    fn new(
        metadata: &Metadata,
        variants: &[Variant],
        records: &[Record<'_>],
    ) -> Result<Self, String> {
        let of = |variant: &Variant| {
            let label = variant.label.clone();
            records.iter().filter(move |r| r.variant.label == label)
        };
        let baseline: Vec<_> = of(&variants[0]).filter(|r| r.repetition == 0).collect();
        let mut rows = Vec::new();
        for variant in variants {
            // Everything except time is the same in each repetition.
            let first: Vec<_> = of(variant).filter(|r| r.repetition == 0).collect();
            let sum = |value: fn(&Record<'_>) -> u64| first.iter().map(|r| value(r)).sum::<u64>();
            let agreeing = |same: fn(&Record<'_>, &Record<'_>) -> bool| {
                let pairs = first.iter().zip(&baseline);
                pairs.filter(|(a, b)| same(a, b)).count()
            };
            let repetitions = records.last().map_or(0, |record| record.repetition + 1);
            let mut times: Vec<Duration> = (0..repetitions)
                .map(|repetition| {
                    of(variant)
                        .filter(|r| r.repetition == repetition)
                        .map(|r| r.result.elapsed)
                        .sum()
                })
                .collect();
            times.sort_unstable();
            let mut depths: Vec<_> = first.iter().map(|r| r.result.completed_depth).collect();
            depths.sort_unstable();
            rows.push(Row {
                label: variant.label.clone(),
                nodes: sum(|r| r.result.stats.nodes),
                quiescence_nodes: sum(|r| r.result.stats.quiescence_nodes),
                times,
                equal_scores: agreeing(|a, b| a.result.score == b.result.score),
                equal_moves: agreeing(|a, b| a.result.best_move == b.result.best_move),
                depths,
                cutoffs: sum(|r| r.result.stats.cutoffs),
                first_move_cutoffs: sum(|r| r.result.stats.first_move_cutoffs),
                probes: sum(|r| r.result.stats.table.probes),
                hits: sum(|r| r.result.stats.table.hits),
                usable_hits: sum(|r| r.result.stats.table.usable_hits),
                table_cutoffs: sum(|r| r.result.stats.table.cutoffs),
                occupancy: first
                    .iter()
                    .map(|r| r.result.hash_permille)
                    .max()
                    .unwrap_or(0),
            });
        }
        if baseline.is_empty() {
            return Err("there are no positions".to_owned());
        }
        Ok(Self {
            rows,
            positions: baseline.len(),
            json: output::json(metadata, records),
        })
    }

    /// Fails if any of the first `count` variants disagrees on a score.
    fn require_equal_scores(&self, count: usize) -> Result<(), String> {
        match self.rows[..count]
            .iter()
            .find(|row| row.equal_scores != self.positions)
        {
            Some(row) => Err(format!("{} changed the score of a position", row.label)),
            None => Ok(()),
        }
    }
}

impl Row {
    fn total(&self) -> u64 {
        self.nodes + self.quiescence_nodes
    }

    fn median_time(&self) -> f64 {
        self.times[self.times.len() / 2].as_secs_f64()
    }

    /// Returns the range of the measured times relative to their median.
    fn spread(&self) -> f64 {
        let (first, last) = (self.times[0], self.times[self.times.len() - 1]);
        (last - first).as_secs_f64() / self.median_time()
    }
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        "–".to_owned()
    } else {
        format!("{:.1} %", 100.0 * part as f64 / whole as f64)
    }
}

/// Formats a number with thin separators between groups of three digits.
fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Writes the comparison of node counts, times, and agreement.
fn comparison(out: &mut String, table: &Table) {
    *out += "| Configuration | Nodes | of these quiescence | Nodes vs. first | Median time | \
             Time spread | Speedup | Mnodes/s | Same score | Same move |\n\
             |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    let first = &table.rows[0];
    for row in &table.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {:.2} % | {:.1} ms | {:.1} % | {:.2}× | {:.2} | {}/{} | {}/{} |",
            row.label,
            grouped(row.total()),
            percent(row.quiescence_nodes, row.total()),
            100.0 * row.total() as f64 / first.total() as f64,
            1e3 * row.median_time(),
            100.0 * row.spread(),
            first.median_time() / row.median_time(),
            row.total() as f64 / row.median_time() / 1e6,
            row.equal_scores,
            table.positions,
            row.equal_moves,
            table.positions,
        );
    }
    out.push('\n');
}

/// Writes the quality of ordering and the use of the transposition table.
fn effectiveness(out: &mut String, table: &Table) {
    *out += "| Configuration | Cutoffs by the first move | TT hits | TT usable hits | \
             TT cutoffs | Highest occupancy |\n|---|---:|---:|---:|---:|---:|\n";
    for row in &table.rows {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            row.label,
            percent(row.first_move_cutoffs, row.cutoffs),
            percent(row.hits, row.probes),
            percent(row.usable_hits, row.probes),
            percent(row.table_cutoffs, row.probes),
            if row.probes == 0 {
                "–".to_owned()
            } else {
                percent(row.occupancy.into(), 1000)
            },
        );
    }
    out.push('\n');
}

/// Writes the depths reached.
fn depths(out: &mut String, table: &Table) {
    *out +=
        "| Configuration | Mean depth | Median | Least | Greatest |\n|---|---:|---:|---:|---:|\n";
    for row in &table.rows {
        let count = row.depths.len();
        let sum: u32 = row.depths.iter().sum();
        let _ = writeln!(
            out,
            "| {} | {:.2} | {} | {} | {} |",
            row.label,
            f64::from(sum) / count as f64,
            row.depths[count / 2],
            row.depths[0],
            row.depths[count - 1],
        );
    }
    out.push('\n');
}

fn report(
    plan: &Plan,
    metadata: &Metadata,
    source: &Path,
    positions: &[BenchmarkPosition],
    evaluator: &StandardEvaluator,
    [common, deep, nodes]: [&Table; 3],
) -> String {
    let mut out = format!(
        "# Ablation study\n\n\
         Generated by `rinchess-bench ablation --depth {} --deep-depth {} --nodes {} --repeat {}`. \
         Do not edit; the interpretation is in `benchmarks/README.md`.\n\n\
         ## Conditions\n\n",
        plan.depth, plan.deep_depth, plan.nodes, plan.repetitions
    );
    for (key, name) in [
        ("cpu", "Processor"),
        ("os", "Operating system"),
        ("rustc", "Compiler"),
        ("build", "Build"),
        ("git_revision", "Git revision"),
        ("git_dirty", "Uncommitted changes"),
    ] {
        let _ = writeln!(out, "- {name}: {}", metadata.get(key));
    }
    let _ = write!(
        out,
        "- Positions: {} from `{}`\n\
         - Evaluator: `{evaluator}`\n\
         - Every search is single-threaded and cold: the transposition table is empty and\n  \
           clearing it is not timed.\n\
         - Times are sums over all positions. The median of {} passes is given, with the\n  \
           distance between the fastest and the slowest pass relative to it as the spread.\n\
         - Everything except time was identical in all passes, which the program checks.\n\n\
         | Configuration | Settings |\n|---|---|\n",
        positions.len(),
        source.display(),
        plan.repetitions,
    );
    for (label, config) in VARIANTS {
        let _ = writeln!(out, "| {label} | `{config}` |");
    }

    let _ = write!(
        out,
        "\n## Common depth {}\n\n\
         A to G are different ways to compute the same value, so their scores must agree; the\n\
         program fails otherwise. Different moves are possible where several are equally good.\n\n",
        plan.depth
    );
    comparison(&mut out, common);
    effectiveness(&mut out, common);

    let _ = write!(
        out,
        "## Depth {}\n\n\
         H and I evaluate leaves by quiescence search and therefore solve a different problem.\n\
         Their scores and moves are expected to differ from the others.\n\n",
        plan.deep_depth
    );
    comparison(&mut out, deep);
    effectiveness(&mut out, deep);

    let _ = write!(
        out,
        "## Fixed budget of {} nodes\n\n\
         All configurations use iterative deepening here, because a search without it has no\n\
         result when it is interrupted. Quiescence nodes count toward the budget, so H and I\n\
         spend part of it beyond the nominal depth.\n\n",
        grouped(plan.nodes)
    );
    depths(&mut out, nodes);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_grouped() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1_234_567), "1,234,567");
    }

    #[test]
    fn a_small_study_runs_and_agrees() {
        let position = |id: &str, fen: &str| BenchmarkPosition {
            id: id.to_owned(),
            category: "test".to_owned(),
            fen: fen.to_owned(),
            provenance: String::new(),
        };
        let positions = [
            position("a", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"),
            position("b", "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
        ];
        let plan = Plan {
            depth: 2,
            deep_depth: 3,
            nodes: 500,
            repetitions: 2,
        };
        let files = run(
            &plan,
            Path::new("my/positions.txt"),
            &positions,
            &StandardEvaluator::default(),
        )
        .unwrap();
        assert_eq!(files.len(), 4);
        assert!(files[0].1.contains("| A plain negamax |"));
        assert!(files[0].1.contains("Positions: 2 from `my/positions.txt`"));
        // Two positions, seven variants, two repetitions.
        assert_eq!(files[1].1.matches("\"position\"").count(), 28);
    }
}
