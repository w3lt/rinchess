//! A sequential probability ratio test for paired games.
//!
//! # Model
//!
//! The observation is the score of an opening pair for the first engine: 0,
//! 0.5, 1, 1.5, or 2 points. The five probabilities are unknown. The hypotheses
//! only fix the expected score per game, `s0` or `s1`, which follow from the
//! logistic Elo differences `elo0` and `elo1`. Nothing is assumed about the
//! draw rate or about independence of the two games of a pair.
//!
//! This is a *generalized* SPRT: under each hypothesis, the unknown
//! probabilities are replaced by their maximum likelihood estimates given the
//! data. With observed frequencies `p` of the scores `a`, the estimate under
//! the constraint `Σ qᵢaᵢ = s` is
//!
//! ```text
//! qᵢ = pᵢ / (1 + x(aᵢ - s)),   where x solves   Σ pᵢ(aᵢ - s) / (1 + x(aᵢ - s)) = 0
//! ```
//!
//! and the log-likelihood ratio is `N Σ pᵢ ln(q1ᵢ / q0ᵢ)`. The test accepts a
//! hypothesis when the ratio leaves the interval between Wald's bounds
//! `ln(β/(1-α))` and `ln((1-β)/α)`.
//!
//! The method and the formulas are those of Fishtest, the testing framework of
//! Stockfish, whose implementation provided the reference values in the tests:
//!
//! - M. Van den Bergh, *The Generalized Maximum Likelihood Ratio for the
//!   Expectation Value of a Distribution* and *Comments on Normalized Elo*,
//!   <https://www.cantate.be/Fishtest/>.
//! - `LLRcalc.py` in <https://github.com/official-stockfish/fishtest>.
//! - A. Wald, *Sequential Tests of Statistical Hypotheses*, Annals of
//!   Mathematical Statistics 16 (1945).
//!
//! # Validity
//!
//! The error probabilities hold approximately, for many independent pairs. A
//! deterministic engine that repeats an opening repeats the pair, which is no
//! new observation, so configurations with repeated openings are rejected
//! unless explicitly permitted.

use crate::config::SprtConfig;
use serde::Serialize;

/// Stands in for categories that did not occur, whose probability cannot be
/// zero. The value is that of Fishtest.
const PRIOR: f64 = 1e-3;

/// Counts of pair scores: 0, 0.5, 1, 1.5, and 2 points.
pub type Pentanomial = [u64; 5];

/// Returns the expected score per game for a logistic Elo difference.
pub fn expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10_f64.powf(-elo / 400.0))
}

/// Returns the generalized log-likelihood ratio of `elo1` to `elo0`.
pub fn log_likelihood_ratio(counts: &Pentanomial, elo0: f64, elo1: f64) -> f64 {
    if counts.iter().all(|&count| count == 0) {
        return 0.0;
    }
    let counts = counts.map(|count| if count == 0 { PRIOR } else { count as f64 });
    let total: f64 = counts.iter().sum();
    let frequencies = counts.map(|count| count / total);
    let [score0, score1] = [elo0, elo1].map(expected_score);
    let multiplier0 = solve(&frequencies, score0);
    let multiplier1 = solve(&frequencies, score1);
    // ln(q1/q0) = ln(1 + x0(a - s0)) - ln(1 + x1(a - s1))
    let sum: f64 = frequencies
        .iter()
        .enumerate()
        .map(|(category, frequency)| {
            let value = category as f64 / 4.0;
            let ln0 = (multiplier0 * (value - score0)).ln_1p();
            let ln1 = (multiplier1 * (value - score1)).ln_1p();
            frequency * (ln0 - ln1)
        })
        .sum();
    total * sum
}

/// Finds the multiplier `x` of the constrained estimate.
///
/// Between the poles at `-1/(1 - s)` and `1/s` the left side of the equation
/// falls strictly from `+∞` to `-∞`, because all frequencies are positive.
/// Bisection therefore always converges to the only root.
fn solve(frequencies: &[f64; 5], score: f64) -> f64 {
    let derivative = |x: f64| -> f64 {
        frequencies
            .iter()
            .enumerate()
            .map(|(category, frequency)| {
                let distance = category as f64 / 4.0 - score;
                frequency * distance / (1.0 + x * distance)
            })
            .sum()
    };
    let (mut low, mut high) = (-1.0 / (1.0 - score), 1.0 / score);
    loop {
        let middle = low + (high - low) / 2.0;
        if middle <= low || middle >= high {
            return middle;
        }
        if derivative(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
}

/// The state of a sequential test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SprtStatus {
    /// Neither hypothesis can be accepted yet.
    Undecided,
    /// `elo0` was accepted.
    AcceptH0,
    /// `elo1` was accepted.
    AcceptH1,
}

/// The outcome of one opening pair for the test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairOutcome {
    /// Half points of the first engine, from 0 to 4.
    Score(u8),
    /// The pair does not count, because a game was excluded.
    Excluded,
}

/// A sequential test that looks at pairs strictly in the order of the
/// schedule.
///
/// Games finish in an unpredictable order if there are several workers. A pair
/// is therefore held back until all earlier ones are known. The decision
/// depends only on the results, never on timing, and nothing that follows it
/// can change it.
#[derive(Clone, Debug)]
pub struct Sprt {
    config: SprtConfig,
    outcomes: Vec<Option<PairOutcome>>,
    /// The number of pairs that were looked at.
    examined: usize,
    counts: Pentanomial,
    excluded: usize,
    llr: f64,
    status: SprtStatus,
}

/// A summary of a sequential test.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SprtReport {
    /// The hypotheses and error probabilities.
    pub elo0: f64,
    /// See [`SprtConfig::elo1`].
    pub elo1: f64,
    /// See [`SprtConfig::alpha`].
    pub alpha: f64,
    /// See [`SprtConfig::beta`].
    pub beta: f64,
    /// The log-likelihood ratio after the last examined pair.
    pub llr: f64,
    /// `elo0` is accepted at or below this ratio.
    pub lower_bound: f64,
    /// `elo1` is accepted at or above this ratio.
    pub upper_bound: f64,
    /// The decision.
    pub status: SprtStatus,
    /// The number of pairs the decision is based on.
    pub pairs: u64,
    /// The scores of these pairs.
    pub pentanomial: Pentanomial,
    /// Pairs passed over because a game was excluded.
    pub excluded_pairs: usize,
    /// The largest possible number of pairs.
    pub max_pairs: usize,
    /// Completed pairs that were not used: they finished after the decision, or
    /// an earlier pair is missing.
    pub unused_pairs: usize,
    /// Why the test ended, or why it did not.
    pub stopping_reason: String,
}

impl Sprt {
    /// Creates a test for a number of scheduled pairs.
    pub fn new(config: SprtConfig, max_pairs: usize) -> Self {
        Self {
            config,
            outcomes: vec![None; max_pairs],
            examined: 0,
            counts: [0; 5],
            excluded: 0,
            llr: 0.0,
            status: SprtStatus::Undecided,
        }
    }

    /// Returns Wald's bounds for the log-likelihood ratio.
    pub fn bounds(&self) -> (f64, f64) {
        let SprtConfig { alpha, beta, .. } = self.config;
        ((beta / (1.0 - alpha)).ln(), ((1.0 - beta) / alpha).ln())
    }

    /// Adds the outcome of a pair, given its position in the schedule, and
    /// examines all pairs that are now available without a gap.
    pub fn add(&mut self, pair: usize, outcome: PairOutcome) -> SprtStatus {
        self.outcomes[pair] = Some(outcome);
        let (lower, upper) = self.bounds();
        while self.status == SprtStatus::Undecided
            && let Some(&Some(outcome)) = self.outcomes.get(self.examined)
        {
            self.examined += 1;
            let PairOutcome::Score(score) = outcome else {
                self.excluded += 1;
                continue;
            };
            self.counts[usize::from(score)] += 1;
            self.llr = log_likelihood_ratio(&self.counts, self.config.elo0, self.config.elo1);
            if self.llr >= upper {
                self.status = SprtStatus::AcceptH1;
            } else if self.llr <= lower {
                self.status = SprtStatus::AcceptH0;
            }
        }
        self.status
    }

    /// Returns the decision so far.
    pub const fn status(&self) -> SprtStatus {
        self.status
    }

    /// Returns the current log-likelihood ratio.
    pub const fn llr(&self) -> f64 {
        self.llr
    }

    /// Summarizes the test.
    pub fn report(&self) -> SprtReport {
        let (lower_bound, upper_bound) = self.bounds();
        let known = self.outcomes.iter().flatten().count();
        let max_pairs = self.outcomes.len();
        let stopping_reason = match self.status {
            SprtStatus::AcceptH1 => "the upper bound was reached".to_owned(),
            SprtStatus::AcceptH0 => "the lower bound was reached".to_owned(),
            SprtStatus::Undecided if self.examined == max_pairs => {
                "the maximum number of pairs was reached without a decision".to_owned()
            }
            SprtStatus::Undecided => {
                format!(
                    "not finished: waiting for pair {} of {max_pairs}",
                    self.examined + 1
                )
            }
        };
        let SprtConfig {
            elo0,
            elo1,
            alpha,
            beta,
            ..
        } = self.config;
        SprtReport {
            elo0,
            elo1,
            alpha,
            beta,
            llr: self.llr,
            lower_bound,
            upper_bound,
            status: self.status,
            pairs: self.counts.iter().sum(),
            pentanomial: self.counts,
            excluded_pairs: self.excluded,
            max_pairs,
            unused_pairs: known - self.examined,
            stopping_reason,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// Computed with `LLR_logistic` of Fishtest's `LLRcalc.py`.
    const REFERENCE: &[(Pentanomial, f64, f64, f64)] = &[
        ([10, 50, 120, 60, 15], 0.0, 10.0, 0.888333339570),
        ([10, 50, 120, 60, 15], -5.0, 0.0, 0.825205615121),
        ([0, 0, 30, 0, 0], 0.0, 10.0, -0.868626460364),
        ([0, 0, 0, 0, 12], 0.0, 5.0, 0.171479650069),
        ([25, 0, 0, 0, 0], 0.0, 5.0, -0.362396840455),
        ([1, 0, 0, 0, 0], 0.0, 10.0, -0.029255446370),
        ([3, 40, 900, 41, 4], 0.0, 3.0, -0.848958979480),
        ([1200, 5400, 9800, 5600, 1300], 0.5, 2.5, 2.540091630896),
        ([0, 1, 0, 1, 0], -3.0, 3.0, -0.000000000000),
        ([5, 5, 5, 5, 5], 0.0, 200.0, -7.476764573489),
        ([0, 7, 11, 9, 3], 0.0, 50.0, 1.276310055006),
    ];

    #[test]
    fn ratios_agree_with_fishtest() {
        for &(counts, elo0, elo1, expected) in REFERENCE {
            let found = log_likelihood_ratio(&counts, elo0, elo1);
            let tolerance = 1e-7 * expected.abs().max(1.0);
            assert!(
                (found - expected).abs() < tolerance,
                "{counts:?}: {found} {expected}"
            );
        }
    }

    #[test]
    fn ratios_are_antisymmetric() {
        let counts = [3, 14, 20, 9, 2];
        let mirrored = [2, 9, 20, 14, 3];
        let a = log_likelihood_ratio(&counts, -3.0, 8.0);
        assert!((a + log_likelihood_ratio(&counts, 8.0, -3.0)).abs() < 1e-9);
        assert!((a + log_likelihood_ratio(&mirrored, -8.0, 3.0)).abs() < 1e-9);
    }

    #[test]
    fn extreme_samples_are_finite_and_have_the_right_sign() {
        // Far more pairs than any schedule can hold.
        for exponent in 0..11 {
            let many = 10_u64.pow(exponent);
            for (counts, sign) in [
                ([0, 0, 0, 0, many], 1.0),
                ([many, 0, 0, 0, 0], -1.0),
                ([0, 0, many, 0, 0], -1.0),
                ([many, 0, 0, 0, many], -1.0),
            ] {
                let llr = log_likelihood_ratio(&counts, 0.0, 5.0);
                assert!(llr.is_finite() && llr * sign > 0.0, "{counts:?}: {llr}");
            }
        }
        assert_eq!(log_likelihood_ratio(&[0; 5], 0.0, 5.0), 0.0);
    }

    fn config(elo0: f64, elo1: f64) -> SprtConfig {
        SprtConfig {
            elo0,
            elo1,
            alpha: 0.05,
            beta: 0.05,
            allow_repeated_openings: false,
        }
    }

    #[test]
    fn bounds_are_those_of_wald() {
        let (lower, upper) = Sprt::new(config(0.0, 10.0), 1).bounds();
        assert!((lower + 2.944_438_979_166_44).abs() < 1e-12);
        assert!((upper - 2.944_438_979_166_44).abs() < 1e-12);
    }

    #[test]
    fn the_order_of_completion_does_not_matter() {
        let mut rng = Rng::new(1);
        let outcomes: Vec<_> = (0..400)
            .map(|_| match rng.below(20) {
                0 => PairOutcome::Excluded,
                n => PairOutcome::Score([1, 2, 2, 3, 4][n % 5]),
            })
            .collect();
        let run = |order: &[usize]| {
            let mut sprt = Sprt::new(config(0.0, 20.0), outcomes.len());
            for &pair in order {
                sprt.add(pair, outcomes[pair]);
            }
            sprt.report()
        };
        let mut order: Vec<usize> = (0..outcomes.len()).collect();
        let expected = run(&order);
        assert_eq!(expected.status, SprtStatus::AcceptH1);
        assert!(expected.pairs < 400 && expected.excluded_pairs > 0);
        for _ in 0..20 {
            rng.shuffle(&mut order);
            assert_eq!(run(&order), expected);
        }
    }

    #[test]
    fn a_missing_pair_holds_back_later_ones() {
        let mut sprt = Sprt::new(config(0.0, 200.0), 50);
        for pair in 1..50 {
            assert_eq!(sprt.add(pair, PairOutcome::Score(4)), SprtStatus::Undecided);
        }
        let report = sprt.report();
        assert_eq!((report.pairs, report.unused_pairs), (0, 49));
        assert!(report.stopping_reason.contains("waiting for pair 1"));
        assert_eq!(sprt.add(0, PairOutcome::Score(4)), SprtStatus::AcceptH1);
        assert!(sprt.report().unused_pairs > 0);
    }

    /// Simulates tests with a known truth and returns how often `elo1` was
    /// accepted.
    fn acceptance_rate(probabilities: [f64; 5], elo0: f64, elo1: f64, runs: u32) -> f64 {
        let mut rng = Rng::new(99);
        let mut accepted = 0;
        for _ in 0..runs {
            let mut counts = [0; 5];
            loop {
                let mut value = rng.next_seed() as f64 / (1_u64 << 53) as f64;
                let category = probabilities.iter().position(|p| {
                    value -= p;
                    value < 0.0
                });
                counts[category.unwrap_or(4)] += 1;
                let llr = log_likelihood_ratio(&counts, elo0, elo1);
                if llr.abs() >= 2.944_438_979_166_44 {
                    accepted += u32::from(llr > 0.0);
                    break;
                }
            }
        }
        f64::from(accepted) / f64::from(runs)
    }

    #[test]
    fn error_rates_are_as_configured() {
        // Correlated pairs: far fewer extreme scores than independent games.
        let null = [0.03, 0.22, 0.50, 0.22, 0.03];
        let rate = acceptance_rate(null, 0.0, 30.0, 2_000);
        assert!((0.03..0.07).contains(&rate), "type I error {rate}");
        // Shifts the mean to that of 30 Elo by moving probability upward.
        let shift = 2.0 * (expected_score(30.0) - 0.5);
        let alternative = [0.03, 0.22 - shift, 0.50, 0.22 + shift, 0.03];
        let mean: f64 = alternative
            .iter()
            .enumerate()
            .map(|(i, p)| p * i as f64 / 4.0)
            .sum();
        assert!((mean - expected_score(30.0)).abs() < 1e-12);
        let rate = acceptance_rate(alternative, 0.0, 30.0, 2_000);
        assert!((0.93..0.97).contains(&rate), "power {rate}");
    }
}
