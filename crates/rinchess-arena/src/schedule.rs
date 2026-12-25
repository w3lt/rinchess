//! Deterministic match schedules.
//!
//! A schedule is a function of the configuration and the opening suite. It is
//! complete before the first game starts, so nothing that happens during play,
//! in particular the number of workers, can change it.

use crate::config::{ExperimentConfig, Format, Selection};
use crate::digest::sha256_hex;
use crate::openings::{Opening, OpeningSuite};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use std::ops::Range;

/// All games of an experiment in the order they are started.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Schedule {
    /// The version of the experiment format.
    pub schema_version: u32,
    /// The openings that are used, in the order of the suite.
    pub openings: Vec<Opening>,
    /// The games. Both games of a pair are adjacent.
    pub games: Vec<ScheduledGame>,
}

/// One game to be played.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScheduledGame {
    /// Unique within the experiment and equal in every repetition of it.
    pub id: String,
    /// Shared by the two games of an opening pair.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair_id: Option<String>,
    /// The round, from 1.
    pub round: u32,
    /// The [`Opening::id`].
    pub opening_id: String,
    /// The name of the engine with the white pieces.
    pub white: String,
    /// The name of the engine with the black pieces.
    pub black: String,
    /// The random seed of the white player.
    pub white_seed: u64,
    /// The random seed of the black player.
    pub black_seed: u64,
}

impl Schedule {
    /// Creates the schedule of an experiment.
    ///
    /// Every pairing uses the same openings in the same order. Within a round,
    /// all pairings play one opening before any plays the next, so an
    /// interrupted tournament is as balanced as possible.
    pub fn new(config: &ExperimentConfig, suite: &OpeningSuite) -> Self {
        let paired = config.is_paired();
        let selected = select(config, suite);
        let pairings = pairings(config);
        let rounds = config.tournament.rounds as usize;
        let per_round = selected.len() / rounds.max(1);
        let mut seeds = Rng::for_stream(config.seed, "engines");
        let mut games = Vec::new();
        let mut unit = 0;
        for (index, &opening) in selected.iter().enumerate() {
            for &(first, second) in &pairings {
                unit += 1;
                let mut add = |id: String, pair_id: Option<String>, white: usize, black: usize| {
                    games.push(ScheduledGame {
                        id,
                        pair_id,
                        round: (index / per_round) as u32 + 1,
                        opening_id: suite.openings[opening].id.clone(),
                        white: config.engines[white].name().to_owned(),
                        black: config.engines[black].name().to_owned(),
                        white_seed: seeds.next_seed(),
                        black_seed: seeds.next_seed(),
                    });
                };
                if paired {
                    let pair = format!("p{unit:06}");
                    add(format!("{pair}a"), Some(pair.clone()), first, second);
                    add(format!("{pair}b"), Some(pair), second, first);
                } else if index % 2 == 0 {
                    add(format!("g{unit:06}"), None, first, second);
                } else {
                    add(format!("g{unit:06}"), None, second, first);
                }
            }
        }
        let openings = suite
            .openings
            .iter()
            .enumerate()
            .filter(|(index, _)| selected.contains(index))
            .map(|(_, opening)| opening.clone())
            .collect();
        Self {
            schema_version: config.schema_version,
            openings,
            games,
        }
    }

    /// Returns the ranges of games that one worker plays in succession: opening
    /// pairs, or else single games.
    pub fn units(&self) -> Vec<Range<usize>> {
        let mut units: Vec<Range<usize>> = Vec::new();
        for (index, game) in self.games.iter().enumerate() {
            match units.last_mut() {
                Some(unit)
                    if game.pair_id.is_some() && self.games[unit.start].pair_id == game.pair_id =>
                {
                    unit.end = index + 1;
                }
                _ => units.push(index..index + 1),
            }
        }
        units
    }

    /// Returns an opening that is used by a game.
    pub fn opening(&self, id: &str) -> Option<&Opening> {
        self.openings.iter().find(|opening| opening.id == id)
    }

    /// Writes the schedule as JSON.
    ///
    /// # Panics
    ///
    /// Never, since every schedule can be represented.
    pub fn to_json(&self) -> String {
        let mut text =
            serde_json::to_string_pretty(self).expect("a schedule contains only plain data");
        text.push('\n');
        text
    }

    /// Returns the checksum of the JSON text.
    pub fn sha256(&self) -> String {
        sha256_hex(self.to_json().as_bytes())
    }
}

/// Returns the engines that meet, as indices. The first of each pairing has
/// White in the first game.
pub fn pairings(config: &ExperimentConfig) -> Vec<(usize, usize)> {
    let engines = config.engines.len();
    match config.tournament.format {
        Format::Match => vec![(0, 1)],
        Format::SelfPlay => vec![(0, 0)],
        Format::RoundRobin => (0..engines)
            .flat_map(|first| (first + 1..engines).map(move |second| (first, second)))
            .collect(),
        Format::Comparison => {
            let baseline = config.baseline_index();
            (0..engines)
                .filter(|&engine| engine != baseline)
                .map(|engine| (engine, baseline))
                .collect()
        }
    }
}

fn select(config: &ExperimentConfig, suite: &OpeningSuite) -> Vec<usize> {
    let count = config.openings_per_pairing();
    let size = suite.openings.len();
    let mut rng = Rng::for_stream(config.seed, "openings");
    match (config.openings.selection, config.openings.replacement) {
        (Selection::Sequential, _) => (0..count).map(|index| index % size).collect(),
        (Selection::Random, true) => (0..count).map(|_| rng.below(size)).collect(),
        (Selection::Random, false) => {
            let mut order: Vec<usize> = (0..size).collect();
            rng.shuffle(&mut order);
            order.truncate(count);
            order
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Experiment;
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    fn suite(size: usize) -> OpeningSuite {
        let moves = [
            "e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "g2g3", "b2b3", "f2f4",
        ];
        let openings: String = (0..size)
            .map(|i| {
                format!(
                    "[[opening]]\nid = \"o{i}\"\nname = \"O\"\nmoves = \"{}\"\n",
                    moves[i]
                )
            })
            .collect();
        OpeningSuite::parse(&format!("schema_version = 1\nname = \"t\"\n{openings}")).unwrap()
    }

    /// Creates a schedule for some engines, all native.
    fn schedule(engines: usize, tournament: &str, openings: &str) -> Schedule {
        let engines: String = (0..engines)
            .map(|i| format!("[[engines]]\nname = \"E{i}\"\ntype = \"native\"\n"))
            .collect();
        let text = format!(
            "schema_version = 1\nname = \"t\"\nseed = 11\n[tournament]\n{tournament}\n\
             [openings]\nreplacement = true\n{openings}\n\
             [limits]\ntype = \"depth\"\ndepth = 1\n{engines}"
        );
        let mut config = Experiment::parse(&text, Path::new("/")).unwrap().config;
        config.openings.replacement = !openings.contains("# unique");
        Schedule::new(&config, &suite(8))
    }

    #[test]
    fn schedules_are_deterministic_and_independent_of_workers() {
        let make = |workers| {
            schedule(
                3,
                &format!("format = \"round-robin\"\npairs = 6\nconcurrency = {workers}"),
                "selection = \"random\"",
            )
        };
        assert_eq!(make(1), make(1));
        assert_eq!(make(1).sha256(), make(4).sha256());
    }

    #[test]
    fn identifiers_are_unique_and_seeds_differ() {
        let schedule = schedule(4, "format = \"round-robin\"\npairs = 5\nrounds = 2", "");
        let ids: HashSet<_> = schedule.games.iter().map(|game| &game.id).collect();
        assert_eq!(ids.len(), 6 * 5 * 2 * 2);
        let seeds: HashSet<_> = schedule
            .games
            .iter()
            .flat_map(|game| [game.white_seed, game.black_seed])
            .collect();
        assert_eq!(seeds.len(), 2 * ids.len());
        assert_eq!(schedule.games[0].id, "p000001a");
        assert_eq!(schedule.games.last().unwrap().round, 2);
    }

    #[test]
    fn pairs_share_the_opening_and_reverse_colors() {
        let schedule = schedule(
            3,
            "format = \"round-robin\"\npairs = 7",
            "selection = \"random\"",
        );
        for unit in schedule.units() {
            let [a, b] = &schedule.games[unit] else {
                panic!("a pair has two games")
            };
            assert_eq!((&a.pair_id, &a.opening_id), (&b.pair_id, &b.opening_id));
            assert_eq!((&a.white, &a.black), (&b.black, &b.white));
        }
    }

    #[test]
    fn round_robins_are_complete_and_balanced() {
        let schedule = schedule(5, "format = \"round-robin\"\npairs = 3", "");
        let mut counts: HashMap<(&str, &str), u32> = HashMap::new();
        for game in &schedule.games {
            *counts.entry((&game.white, &game.black)).or_default() += 1;
        }
        assert_eq!(
            counts.len(),
            5 * 4,
            "every ordered pair of different engines"
        );
        assert!(counts.values().all(|&count| count == 3));
    }

    #[test]
    fn comparisons_only_involve_the_baseline() {
        let tournament = "format = \"comparison\"\npairs = 2\nbaseline = \"E1\"";
        let schedule = schedule(4, tournament, "");
        assert_eq!(schedule.games.len(), 3 * 2 * 2);
        assert!(
            schedule
                .games
                .iter()
                .all(|g| (g.white == "E1") != (g.black == "E1"))
        );
        // All variants face the baseline from the same openings.
        let openings = |name: &str| -> Vec<&str> {
            let games = schedule.games.iter().filter(|g| g.white == name);
            games.map(|g| g.opening_id.as_str()).collect()
        };
        assert_eq!(openings("E0"), openings("E3"));
    }

    #[test]
    fn unpaired_games_alternate_colors() {
        let schedule = schedule(2, "format = \"match\"\ngames = 6", "paired = false");
        let whites: Vec<_> = schedule
            .games
            .iter()
            .map(|game| game.white.as_str())
            .collect();
        assert_eq!(whites, ["E0", "E1", "E0", "E1", "E0", "E1"]);
        assert_eq!(schedule.units().len(), 6);
    }

    #[test]
    fn self_play_has_one_engine_with_two_seeds() {
        let schedule = schedule(1, "format = \"self-play\"\ngames = 3", "");
        assert!(
            schedule
                .games
                .iter()
                .all(|g| g.white == g.black && g.white_seed != g.black_seed)
        );
    }

    #[test]
    fn selections_follow_their_rules() {
        let used = |openings: &str, pairs: u32| -> Vec<String> {
            let schedule = schedule(2, &format!("format = \"match\"\npairs = {pairs}"), openings);
            schedule
                .games
                .iter()
                .step_by(2)
                .map(|game| game.opening_id.clone())
                .collect()
        };
        assert_eq!(used("", 10)[6..], ["o6", "o7", "o0", "o1"]);
        let unique = used("selection = \"random\" # unique", 8);
        assert_eq!(unique.iter().collect::<HashSet<_>>().len(), 8);
        assert_ne!(unique, used("", 8), "random order differs from file order");
        let repeated = used("selection = \"random\"", 20);
        assert!(repeated.iter().collect::<HashSet<_>>().len() < 20);
    }
}
