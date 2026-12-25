//! Tournament statistics.
//!
//! # Raw results and inference
//!
//! Every completed game appears in the raw results as it ended. The policies of
//! the configuration decide which games *count*. Estimates, intervals,
//! pentanomial counts, and the sequential test use only opening pairs in which
//! both games count, so a single excluded game takes its pair with it.
//!
//! # Scores and Elo
//!
//! A win is worth one point and a draw half a point. Between two participants,
//! the score `p` per game corresponds to the logistic Elo difference
//! `400 log10(p / (1 - p))`. It is relative to this opponent under these
//! conditions and says nothing about any rating list.
//!
//! # Confidence intervals
//!
//! Intervals come from a percentile bootstrap that resamples whole *clusters*
//! of games. A cluster is an opening pair, or, if the pairing uses an opening
//! more than once, all games from that opening. Correlations within a cluster,
//! such as an opening that favors White, are thereby preserved. The interval for
//! Elo is the image of that for the score, which is valid because the relation
//! is increasing.

use crate::config::{ExperimentConfig, Inclusion, MaxPliesPolicy};
use crate::record::{EndClass, EndReason, GameRecord, GameResult, SideTotals};
use crate::rng::Rng;
use crate::schedule::{Schedule, pairings};
use crate::sprt::{PairOutcome, Pentanomial, Sprt, SprtReport, SprtStatus};
use rinchess_core::Color;
use serde::{Serialize, Serializer};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;

/// With fewer clusters, no confidence interval is given.
const MIN_CLUSTERS: usize = 10;
/// The probability outside of a 95% interval on each side.
const TAIL: f64 = 0.025;

/// A logistic Elo difference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Elo {
    /// Every game was lost. No finite number describes this.
    NegativeInfinity,
    /// An ordinary difference.
    Finite(f64),
    /// Every game was won.
    PositiveInfinity,
}

impl Elo {
    /// Converts a score between 0 and 1.
    pub fn from_score(score: f64) -> Self {
        if score <= 0.0 {
            Self::NegativeInfinity
        } else if score >= 1.0 {
            Self::PositiveInfinity
        } else {
            // Not -0 for an even score.
            Self::Finite(400.0 * (score / (1.0 - score)).log10() + 0.0)
        }
    }
}

impl fmt::Display for Elo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NegativeInfinity => f.write_str("-inf"),
            Self::Finite(elo) => write!(f, "{elo:+.1}"),
            Self::PositiveInfinity => f.write_str("+inf"),
        }
    }
}

/// Writes a number, or one of the strings `-inf` and `+inf`, which JSON cannot
/// express as numbers.
impl Serialize for Elo {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Finite(elo) => serializer.serialize_f64(*elo),
            _ => serializer.collect_str(self),
        }
    }
}

/// Wins, draws, and losses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Tally {
    /// Games won.
    pub wins: u64,
    /// Games drawn under the rules of chess.
    pub draws: u64,
    /// Games lost.
    pub losses: u64,
    /// Games that were cut off, whose result is unknown.
    pub cut_offs: u64,
}

impl Tally {
    fn add(&mut self, half_points: u8, is_cut_off: bool) {
        match half_points {
            _ if is_cut_off => self.cut_offs += 1,
            0 => self.losses += 1,
            1 => self.draws += 1,
            _ => self.wins += 1,
        }
    }

    fn merge(&mut self, other: Self) {
        self.wins += other.wins;
        self.draws += other.draws;
        self.losses += other.losses;
        self.cut_offs += other.cut_offs;
    }

    /// Returns the number of games.
    pub const fn games(&self) -> u64 {
        self.wins + self.draws + self.losses + self.cut_offs
    }

    /// Returns twice the number of points, with half a point for each cut-off
    /// game. Meaningful for games that count, not for raw results.
    pub const fn half_points(&self) -> u64 {
        2 * self.wins + self.draws + self.cut_offs
    }

    /// Returns the points per game as in [`Self::half_points`], or `None`
    /// without games.
    pub fn score(&self) -> Option<f64> {
        (self.games() > 0).then(|| self.half_points() as f64 / (2 * self.games()) as f64)
    }
}

/// The games of one cluster.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cluster {
    /// Twice the number of points.
    pub half_points: u32,
    /// The number of games.
    pub games: u32,
}

/// An estimated score with its uncertainty.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Estimate {
    /// The number of games the estimate is based on.
    pub games: u64,
    /// Points per game.
    pub score: f64,
    /// The corresponding Elo difference.
    pub elo: Elo,
    /// The number of resampled clusters.
    pub clusters: usize,
    /// What a cluster is.
    pub cluster_unit: String,
    /// The 95% confidence interval of the score, if one can be given.
    pub score_interval: Option<(f64, f64)>,
    /// The 95% confidence interval of the Elo difference.
    pub elo_interval: Option<(Elo, Elo)>,
    /// Why there is no interval, or what to keep in mind.
    pub note: Option<String>,
}

impl Estimate {
    /// Estimates the score from clusters of games. Returns `None` without games.
    pub fn new(clusters: &[Cluster], unit: &str, samples: u32, rng: &mut Rng) -> Option<Self> {
        let games: u64 = clusters
            .iter()
            .map(|cluster| u64::from(cluster.games))
            .sum();
        if games == 0 {
            return None;
        }
        let half_points: u64 = clusters.iter().map(|c| u64::from(c.half_points)).sum();
        let score = half_points as f64 / (2 * games) as f64;
        let (score_interval, note) = match bootstrap(clusters, samples, rng) {
            Ok(interval) => (Some(interval), None),
            Err(problem) => (None, Some(problem)),
        };
        Some(Self {
            games,
            score,
            elo: Elo::from_score(score),
            clusters: clusters.len(),
            cluster_unit: unit.to_owned(),
            score_interval,
            elo_interval: score_interval
                .map(|(low, high)| (Elo::from_score(low), Elo::from_score(high))),
            note,
        })
    }
}

/// Returns the 95% percentile interval of the score.
///
/// Each sample draws as many clusters as there are, with replacement, and
/// divides their points by their games. The interval extends between the 2.5%
/// and 97.5% quantiles of the sorted samples.
///
/// # Errors
///
/// Explains why no interval can be given: there are too few clusters, or all
/// have the same score, so that nothing is known about the variance.
pub fn bootstrap(clusters: &[Cluster], samples: u32, rng: &mut Rng) -> Result<(f64, f64), String> {
    if clusters.len() < MIN_CLUSTERS {
        return Err(format!(
            "no interval: {} independent observations are too few, at least {MIN_CLUSTERS} are \
             needed",
            clusters.len()
        ));
    }
    let first = clusters[0];
    let is_same =
        |other: &Cluster| first.half_points * other.games == other.half_points * first.games;
    if clusters.iter().all(is_same) {
        return Err(
            "no interval: all observations have the same score, so their variance is \
                    unknown"
                .to_owned(),
        );
    }
    let mut scores: Vec<f64> = (0..samples)
        .map(|_| {
            let (mut half_points, mut games) = (0_u64, 0_u64);
            for _ in 0..clusters.len() {
                let cluster = clusters[rng.below(clusters.len())];
                half_points += u64::from(cluster.half_points);
                games += u64::from(cluster.games);
            }
            half_points as f64 / (2 * games) as f64
        })
        .collect();
    scores.sort_unstable_by(f64::total_cmp);
    let skipped = (TAIL * f64::from(samples)) as usize;
    Ok((scores[skipped], scores[scores.len() - 1 - skipped]))
}

/// The results between two participants.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct PairingSummary {
    /// The participant whose point of view is taken.
    pub engine: String,
    /// The other participant.
    pub opponent: String,
    /// The raw results: all completed games, whether they count or not.
    pub tally: Tally,
    /// The games that the estimate is based on: those of all complete pairs, or
    /// all counted games if openings are not paired.
    pub inference_tally: Tally,
    /// The number of opening pairs in which both games count, if openings are
    /// paired.
    pub complete_pairs: Option<u64>,
    /// The number of pairs that were begun but do not enter the estimate,
    /// because a game was excluded or is missing.
    pub incomplete_pairs: Option<u64>,
    /// How many complete pairs gave 0, 0.5, 1, 1.5, and 2 points.
    pub pentanomial: Option<Pentanomial>,
    /// The estimate from all complete pairs, or from all counted games if
    /// openings are not paired.
    pub estimate: Option<Estimate>,
}

/// The results of one participant.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParticipantSummary {
    /// The participant's name.
    pub name: String,
    /// The raw results: all completed games, whether they count or not.
    pub tally: Tally,
    /// Points per counted game.
    pub score: Option<f64>,
    /// The raw results with White.
    pub as_white: Tally,
    /// The raw results with Black.
    pub as_black: Tally,
    /// The number of completed games.
    pub completed_games: u64,
    /// The average time per decision in milliseconds.
    pub average_move_time_ms: Option<f64>,
    /// The sum of all reported node counts.
    pub total_nodes: Option<u64>,
    /// The average of all reported node counts.
    pub average_nodes: Option<f64>,
    /// The average of all reported depths.
    pub average_depth: Option<f64>,
    /// Games lost on time.
    pub time_forfeits: u64,
    /// Games lost by an illegal action.
    pub illegal_moves: u64,
    /// Games lost by a crash or a protocol violation.
    pub crashes: u64,
    /// Games lost because the engine did not answer in time or at all.
    pub hangs: u64,
    /// The share of completed games lost by a crash or a protocol violation.
    pub crash_rate: Option<f64>,
    /// The share of completed games lost on time or by hanging.
    pub timeout_rate: Option<f64>,
}

/// The results of an experiment.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    /// Planned games.
    pub scheduled_games: usize,
    /// Games with a record.
    pub completed_games: u64,
    /// Completed games that do not count.
    pub excluded_games: u64,
    /// Completed games won by White, counted or not.
    pub white_wins: u64,
    /// Completed games won by Black, counted or not.
    pub black_wins: u64,
    /// Completed games drawn under the rules of chess.
    pub draws: u64,
    /// Games that were cut off, counted or not.
    pub cut_offs: u64,
    /// Forfeits, counted or not.
    pub forfeits: u64,
    /// Engine failures, counted or not.
    pub engine_failures: u64,
    /// The average number of plies played by the engines.
    pub average_plies: Option<f64>,
    /// How often each reason ended a completed game.
    pub reasons: BTreeMap<&'static str, u64>,
    /// The participants in the order of the configuration.
    pub participants: Vec<ParticipantSummary>,
    /// The pairings. Empty for self-play.
    pub pairings: Vec<PairingSummary>,
    /// The sequential test, if configured.
    pub sprt: Option<SprtReport>,
}

/// The part of a completed game that is kept in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scored {
    /// Half points of White, one if the game was cut off.
    white: u8,
    is_cut_off: bool,
    /// Whether the policies let the game count.
    is_counted: bool,
}

/// All completed games of one side, and those that count.
#[derive(Clone, Copy, Debug, Default)]
struct Tallies {
    raw: Tally,
    counted: Tally,
}

impl Tallies {
    fn add(&mut self, half_points: u8, game: Scored) {
        self.raw.add(half_points, game.is_cut_off);
        if game.is_counted {
            self.counted.add(half_points, game.is_cut_off);
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Counters {
    completed: u64,
    totals: SideTotals,
    failures: BTreeMap<EndReason, u64>,
}

/// Collects results game by game. Needs only a few bytes per game.
#[derive(Clone, Debug)]
pub struct Collector {
    config: ExperimentConfig,
    games: Vec<Option<Scored>>,
    units: Vec<Range<usize>>,
    /// The unit that each game belongs to.
    unit_of: Vec<usize>,
    counters: Vec<Counters>,
    reasons: BTreeMap<EndReason, u64>,
    plies: u64,
    sprt: Option<Sprt>,
}

impl Collector {
    /// Creates an empty collection.
    pub fn new(config: &ExperimentConfig, schedule: &Schedule) -> Self {
        let units = schedule.units();
        let mut unit_of = vec![0; schedule.games.len()];
        for (index, unit) in units.iter().enumerate() {
            unit_of[unit.clone()].fill(index);
        }
        Self {
            config: config.clone(),
            games: vec![None; schedule.games.len()],
            sprt: config.sprt.map(|sprt| Sprt::new(sprt, units.len())),
            units,
            unit_of,
            counters: vec![Counters::default(); config.engines.len()],
            reasons: BTreeMap::new(),
            plies: 0,
        }
    }

    /// Adds a completed game, given its position in the schedule.
    pub fn add(&mut self, index: usize, record: &GameRecord) {
        let policy = &self.config.statistics;
        let is_counted = match record.reason.class() {
            EndClass::Regular => true,
            EndClass::Forfeit => policy.forfeits == Inclusion::Include,
            EndClass::EngineFailure => policy.engine_failures == Inclusion::Include,
            EndClass::CutOff => policy.max_plies == MaxPliesPolicy::Draw,
        };
        self.games[index] = Some(Scored {
            white: match record.result {
                GameResult::WhiteWins => 2,
                GameResult::BlackWins => 0,
                GameResult::Draw | GameResult::Unfinished => 1,
            },
            is_cut_off: record.reason.class() == EndClass::CutOff,
            is_counted,
        });
        *self.reasons.entry(record.reason).or_default() += 1;
        self.plies += u64::from(record.plies);
        let is_self_play = record.white.engine == record.black.engine;
        for (color, side) in Color::ALL.into_iter().zip([&record.white, &record.black]) {
            let engine = self
                .config
                .engines
                .iter()
                .position(|e| e.name() == side.engine);
            let Some(counters) = engine.map(|engine| &mut self.counters[engine]) else {
                continue;
            };
            if color == Color::White || !is_self_play {
                counters.completed += 1;
            }
            counters.totals.merge(&side.totals);
            if record
                .failure
                .as_ref()
                .is_some_and(|failure| failure.side == color.to_string())
            {
                *counters.failures.entry(record.reason).or_default() += 1;
            }
        }
        self.update_sprt(self.unit_of[index]);
    }

    fn update_sprt(&mut self, unit: usize) {
        let games = &self.games[self.units[unit].clone()];
        let (Some(sprt), &[Some(first), Some(second)]) = (&mut self.sprt, games) else {
            return;
        };
        // The first engine has White in the first game.
        sprt.add(
            unit,
            match pair_score(first, second) {
                Some(score) => PairOutcome::Score(score),
                None => PairOutcome::Excluded,
            },
        );
    }

    /// Returns the decision of the sequential test, if one is configured.
    pub fn sprt_status(&self) -> Option<SprtStatus> {
        self.sprt.as_ref().map(Sprt::status)
    }

    /// Returns the log-likelihood ratio of the sequential test.
    pub fn sprt_llr(&self) -> Option<f64> {
        self.sprt.as_ref().map(Sprt::llr)
    }

    /// Returns the number of completed games.
    pub fn completed(&self) -> usize {
        self.games.iter().flatten().count()
    }

    /// Returns the current raw results of the first engine, or of White in
    /// self-play, and the points per counted game.
    pub fn headline(&self, schedule: &Schedule) -> (Tally, Option<f64>) {
        let is_self_play = pairings(&self.config).iter().any(|(a, b)| a == b);
        let engine = &schedule.games[0].white;
        let mut tallies = Tallies::default();
        for (game, scored) in schedule.games.iter().zip(&self.games) {
            let Some(scored) = *scored else {
                continue;
            };
            if is_self_play || game.white == *engine {
                tallies.add(scored.white, scored);
            } else if game.black == *engine {
                tallies.add(2 - scored.white, scored);
            }
        }
        (tallies.raw, tallies.counted.score())
    }

    /// Computes all statistics.
    pub fn summary(&self, schedule: &Schedule) -> Summary {
        let mut white = Tally::default();
        let mut excluded_games = 0;
        for scored in self.games.iter().flatten() {
            white.add(scored.white, scored.is_cut_off);
            excluded_games += u64::from(!scored.is_counted);
        }
        let count = |class: EndClass| {
            self.reasons
                .iter()
                .filter(|(reason, _)| reason.class() == class)
                .map(|(_, n)| n)
                .sum()
        };
        let completed: u64 = self.reasons.values().sum();
        Summary {
            scheduled_games: schedule.games.len(),
            completed_games: completed,
            excluded_games,
            white_wins: white.wins,
            black_wins: white.losses,
            draws: white.draws,
            cut_offs: count(EndClass::CutOff),
            forfeits: count(EndClass::Forfeit),
            engine_failures: count(EndClass::EngineFailure),
            average_plies: ratio(self.plies, completed),
            reasons: self
                .reasons
                .iter()
                .map(|(reason, &n)| (reason.as_str(), n))
                .collect(),
            participants: (0..self.config.engines.len())
                .map(|engine| self.participant(schedule, engine))
                .collect(),
            pairings: pairings(&self.config)
                .into_iter()
                .filter(|(first, second)| first != second)
                .map(|(first, second)| self.pairing(schedule, first, second))
                .collect(),
            sprt: self.sprt.as_ref().map(Sprt::report),
        }
    }

    fn participant(&self, schedule: &Schedule, engine: usize) -> ParticipantSummary {
        let name = self.config.engines[engine].name();
        let (mut as_white, mut as_black) = (Tally::default(), Tally::default());
        let mut all = Tallies::default();
        for (game, scored) in schedule.games.iter().zip(&self.games) {
            let Some(scored) = *scored else {
                continue;
            };
            if game.white == name {
                as_white.add(scored.white, scored.is_cut_off);
                all.add(scored.white, scored);
            }
            if game.black == name {
                as_black.add(2 - scored.white, scored.is_cut_off);
                all.add(2 - scored.white, scored);
            }
        }
        let counters = &self.counters[engine];
        let totals = &counters.totals;
        let failed = |reasons: &[EndReason]| -> u64 {
            reasons
                .iter()
                .filter_map(|reason| counters.failures.get(reason))
                .sum()
        };
        let time_forfeits = failed(&[EndReason::TimeForfeit]);
        let crashes = failed(&[EndReason::EngineCrash, EndReason::ProtocolFailure]);
        let hangs = failed(&[EndReason::SearchTimeout, EndReason::Unresponsive]);
        ParticipantSummary {
            name: name.to_owned(),
            tally: all.raw,
            score: all.counted.score(),
            as_white,
            as_black,
            completed_games: counters.completed,
            average_move_time_ms: ratio(totals.time_us, u64::from(totals.decisions))
                .map(|micros| micros / 1_000.0),
            total_nodes: (totals.node_reports > 0).then_some(totals.nodes),
            average_nodes: ratio(totals.nodes, u64::from(totals.node_reports)),
            average_depth: ratio(totals.depth_sum, u64::from(totals.depth_reports)),
            time_forfeits,
            illegal_moves: failed(&[EndReason::IllegalMove]),
            crashes,
            hangs,
            crash_rate: ratio(crashes, counters.completed),
            timeout_rate: ratio(time_forfeits + hangs, counters.completed),
        }
    }

    fn pairing(&self, schedule: &Schedule, first: usize, second: usize) -> PairingSummary {
        let engine = self.config.engines[first].name();
        let opponent = self.config.engines[second].name();
        let is_paired = self.config.is_paired();
        let (mut raw, mut inference) = (Tally::default(), Tally::default());
        let mut pentanomial = [0; 5];
        let mut incomplete = 0;
        // The games of each unit that enters the estimate.
        let mut units: Vec<(&str, Cluster)> = Vec::new();
        for unit in &self.units {
            let game = &schedule.games[unit.start];
            let is_first_white = game.white == engine && game.black == opponent;
            if !is_first_white && !(game.white == opponent && game.black == engine) {
                continue;
            }
            let mut cluster = Cluster::default();
            let mut tallies = Tallies::default();
            for index in unit.clone() {
                let Some(scored) = self.games[index] else {
                    continue;
                };
                let points = if schedule.games[index].white == engine {
                    scored.white
                } else {
                    2 - scored.white
                };
                tallies.add(points, scored);
                if scored.is_counted {
                    cluster.half_points += u32::from(points);
                    cluster.games += 1;
                }
            }
            raw.merge(tallies.raw);
            if cluster.games as usize == unit.len() {
                if is_paired {
                    pentanomial[cluster.half_points as usize] += 1;
                }
                inference.merge(tallies.counted);
                units.push((&game.opening_id, cluster));
            } else if tallies.raw.games() > 0 {
                incomplete += 1;
            }
        }
        let complete: u64 = pentanomial.iter().sum();
        let mut by_opening: BTreeMap<&str, Cluster> = BTreeMap::new();
        for (opening, unit) in &units {
            let cluster = by_opening.entry(opening).or_default();
            cluster.half_points += unit.half_points;
            cluster.games += unit.games;
        }
        let (clusters, name): (Vec<Cluster>, _) = if by_opening.len() < units.len() {
            (
                by_opening.into_values().collect(),
                "opening, since openings repeat",
            )
        } else {
            let name = if is_paired { "opening pair" } else { "game" };
            (units.iter().map(|(_, cluster)| *cluster).collect(), name)
        };
        let mut rng = Rng::for_stream(self.config.seed, &format!("bootstrap|{engine}|{opponent}"));
        let samples = self.config.statistics.bootstrap_samples;
        PairingSummary {
            engine: engine.to_owned(),
            opponent: opponent.to_owned(),
            tally: raw,
            inference_tally: inference,
            complete_pairs: is_paired.then_some(complete),
            incomplete_pairs: is_paired.then_some(incomplete),
            pentanomial: is_paired.then_some(pentanomial),
            estimate: Estimate::new(&clusters, name, samples, &mut rng),
        }
    }
}

/// Returns the half points of the engine that has White in the first game, or
/// `None` unless both games count.
fn pair_score(first: Scored, second: Scored) -> Option<u8> {
    (first.is_counted && second.is_counted).then(|| first.white + 2 - second.white)
}

fn ratio(sum: u64, count: u64) -> Option<f64> {
    (count > 0).then(|| sum as f64 / count as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clusters(scores: &[(u32, usize)]) -> Vec<Cluster> {
        scores
            .iter()
            .flat_map(|&(half_points, count)| {
                std::iter::repeat_n(
                    Cluster {
                        half_points,
                        games: 2,
                    },
                    count,
                )
            })
            .collect()
    }

    fn estimate(clusters: &[Cluster]) -> Estimate {
        Estimate::new(clusters, "opening pair", 10_000, &mut Rng::new(1)).unwrap()
    }

    #[test]
    fn known_elo_differences() {
        for (score, expected) in [(0.5, 0.0), (0.625, 88.739_499), (0.75, 190.848_502)] {
            let Elo::Finite(elo) = Elo::from_score(score) else {
                panic!()
            };
            assert!((elo - expected).abs() < 1e-5, "{score}: {elo}");
            let Elo::Finite(mirrored) = Elo::from_score(1.0 - score) else {
                panic!()
            };
            assert!((elo + mirrored).abs() < 1e-9);
        }
    }

    #[test]
    fn boundary_scores_are_infinite_and_say_so() {
        assert_eq!(Elo::from_score(0.0), Elo::NegativeInfinity);
        assert_eq!(Elo::from_score(1.0), Elo::PositiveInfinity);
        assert_eq!(
            serde_json::to_string(&Elo::PositiveInfinity).unwrap(),
            "\"+inf\""
        );
        assert_eq!(serde_json::to_string(&Elo::Finite(1.5)).unwrap(), "1.5");
    }

    #[test]
    fn degenerate_samples_have_no_interval() {
        for half_points in [0, 2, 4] {
            let estimate = estimate(&clusters(&[(half_points, 50)]));
            assert_eq!(estimate.score, f64::from(half_points) / 4.0);
            assert_eq!(estimate.score_interval, None);
            assert!(estimate.note.unwrap().contains("variance"));
        }
        let few = estimate(&clusters(&[(0, 4), (4, 5)]));
        assert!(few.score_interval.is_none() && few.note.unwrap().contains("too few"));
        assert!(Estimate::new(&[], "game", 1_000, &mut Rng::new(1)).is_none());
    }

    #[test]
    fn intervals_agree_with_the_normal_approximation() {
        let clusters = clusters(&[(0, 10), (1, 60), (2, 130), (3, 80), (4, 20)]);
        let count = clusters.len() as f64;
        let mean = clusters
            .iter()
            .map(|c| f64::from(c.half_points) / 4.0)
            .sum::<f64>()
            / count;
        let variance = clusters
            .iter()
            .map(|c| (f64::from(c.half_points) / 4.0 - mean).powi(2))
            .sum::<f64>()
            / count;
        let error = 1.959_964 * (variance / count).sqrt();
        let (low, high) = estimate(&clusters).score_interval.unwrap();
        assert!(
            (low - (mean - error)).abs() < 0.002,
            "{low} {}",
            mean - error
        );
        assert!(
            (high - (mean + error)).abs() < 0.002,
            "{high} {}",
            mean + error
        );
    }

    #[test]
    fn pairing_matters() {
        // The same games: half are won, half are lost. If the wins and losses
        // cancel within each pair but for a few, the score is known precisely.
        let correlated = clusters(&[(0, 1), (2, 98), (4, 1)]);
        let independent = clusters(&[(0, 50), (4, 50)]);
        let width = |clusters: &[Cluster]| {
            let (low, high) = estimate(clusters).score_interval.unwrap();
            high - low
        };
        assert!(width(&correlated) * 5.0 < width(&independent));
    }

    #[test]
    fn intervals_are_reproducible() {
        let clusters = clusters(&[(1, 20), (3, 25)]);
        assert_eq!(estimate(&clusters), estimate(&clusters));
        let other = Estimate::new(&clusters, "opening pair", 10_000, &mut Rng::new(2)).unwrap();
        let (a, b) = (
            estimate(&clusters).score_interval.unwrap(),
            other.score_interval.unwrap(),
        );
        assert!((a.0 - b.0).abs() < 0.02 && (a.1 - b.1).abs() < 0.02);
    }

    #[test]
    fn intervals_cover_the_truth_about_95_percent_of_the_time() {
        let mut rng = Rng::new(7);
        let mut covered = 0;
        for _ in 0..500 {
            // Pair scores with expectation 0.55.
            let sample: Vec<Cluster> = (0..60)
                .map(|_| {
                    let half_points = [0, 1, 2, 2, 2, 2, 3, 3, 3, 4][rng.below(10)];
                    Cluster {
                        half_points,
                        games: 2,
                    }
                })
                .collect();
            let (low, high) = bootstrap(&sample, 1_000, &mut rng).unwrap();
            covered += u32::from(low <= 0.55 && 0.55 <= high);
        }
        assert!((455..=490).contains(&covered), "{covered} of 500");
    }
}
