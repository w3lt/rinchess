//! Running searches and recording their results.

use crate::positions::BenchmarkPosition;
use rinchess_search::{
    Decision, SearchConfig, SearchEngine, SearchLimits, SearchResult, StandardEvaluator,
};
use std::time::Duration;

/// What ends each search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Budget {
    Depth(u32),
    Nodes(u64),
    Time(Duration),
}

impl Budget {
    fn limits(self) -> SearchLimits {
        match self {
            Self::Depth(depth) => SearchLimits::depth(depth),
            Self::Nodes(nodes) => SearchLimits::nodes(nodes),
            Self::Time(time) => SearchLimits::move_time(time),
        }
    }

    /// Returns whether searches from equal states must give equal results.
    fn is_reproducible(self) -> bool {
        !matches!(self, Self::Time(_))
    }
}

impl std::fmt::Display for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Depth(depth) => write!(f, "depth {depth}"),
            Self::Nodes(nodes) => write!(f, "nodes {nodes}"),
            Self::Time(time) => write!(f, "movetime {} ms", time.as_millis()),
        }
    }
}

/// A configuration with a short name for reports.
#[derive(Clone, Debug)]
pub(crate) struct Variant {
    pub(crate) label: String,
    pub(crate) config: SearchConfig,
}

/// A set of searches under identical conditions.
pub(crate) struct Experiment<'a> {
    pub(crate) positions: &'a [BenchmarkPosition],
    pub(crate) variants: &'a [Variant],
    pub(crate) evaluator: &'a StandardEvaluator,
    pub(crate) budget: Budget,
    pub(crate) repetitions: u32,
    /// Keep the transposition table from one search to the next.
    pub(crate) warm: bool,
}

/// One search.
#[derive(Clone, Debug)]
pub(crate) struct Record<'a> {
    pub(crate) position: &'a BenchmarkPosition,
    pub(crate) variant: &'a Variant,
    pub(crate) evaluator: String,
    pub(crate) budget: Budget,
    pub(crate) warm: bool,
    pub(crate) repetition: u32,
    pub(crate) result: SearchResult,
}

impl Record<'_> {
    /// Returns the best move, marking draws to be claimed.
    pub(crate) fn decision(&self) -> String {
        match self.result.decision {
            Some(Decision::Play(mv)) => mv.to_string(),
            Some(Decision::ClaimDraw(_)) => "claim-draw".to_owned(),
            Some(Decision::ClaimDrawWith(_, mv)) => format!("claim-draw-with-{mv}"),
            None => "none".to_owned(),
        }
    }
}

/// Runs an experiment.
///
/// Every variant has its own engine. By default every search is *cold*: the
/// transposition table is cleared before it, outside the measured time, and no
/// other state survives a search. In a *warm* experiment the table is cleared
/// only once at the start, and each variant meets the positions in the same
/// order.
///
/// The variants take turns on each position, and complete passes are repeated,
/// so that slow changes of the machine's speed affect all variants alike.
pub(crate) fn run<'a>(experiment: &Experiment<'a>) -> Result<Vec<Record<'a>>, String> {
    let mut engines = Vec::new();
    for variant in experiment.variants {
        let engine = SearchEngine::new(experiment.evaluator.clone(), variant.config.clone())
            .map_err(|error| format!("{}: {error}", variant.label))?;
        engines.push(engine);
    }
    let evaluator = experiment.evaluator.to_string();
    let mut records: Vec<Record<'a>> = Vec::new();
    for repetition in 0..experiment.repetitions {
        for position in experiment.positions {
            let game = position.game();
            for (variant, engine) in experiment.variants.iter().zip(&mut engines) {
                if !experiment.warm {
                    engine.clear();
                }
                let result = engine
                    .search(&game, experiment.budget.limits())
                    .map_err(|error| format!("{}: {error}", variant.label))?;
                records.push(Record {
                    position,
                    variant,
                    evaluator: evaluator.clone(),
                    budget: experiment.budget,
                    warm: experiment.warm,
                    repetition,
                    result,
                });
            }
        }
        eprintln!(
            "{}: pass {} of {}",
            experiment.budget,
            repetition + 1,
            experiment.repetitions
        );
    }
    if experiment.budget.is_reproducible() && !experiment.warm {
        check_reproducibility(&records, experiment)?;
    }
    Ok(records)
}

/// Checks that repeated cold searches did exactly the same.
fn check_reproducibility(
    records: &[Record<'_>],
    experiment: &Experiment<'_>,
) -> Result<(), String> {
    let pass = experiment.positions.len() * experiment.variants.len();
    for (index, record) in records.iter().enumerate().skip(pass) {
        let first = &records[index % pass];
        let same = record.result.stats == first.result.stats
            && record.result.score == first.result.score
            && record.result.principal_variation == first.result.principal_variation;
        if !same {
            return Err(format!(
                "{} is not reproducible on {}",
                record.variant.label, record.position.id
            ));
        }
    }
    Ok(())
}
