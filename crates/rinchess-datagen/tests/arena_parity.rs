//! Episodes follow the same rules as games in the arena.

mod common;

use common::TempDir;
use rinchess_arena::agent::{
    Action, Agent, AgentDecision, AgentError, GameContext, MoveInfo, MoveLimits,
};
use rinchess_arena::agents::{AgentFactory, StandardFactory};
use rinchess_arena::config::{Experiment, MaxPliesPolicy};
use rinchess_arena::record::{EndReason as ArenaReason, GameRecord, GameResult};
use rinchess_arena::schedule::Schedule;
use rinchess_arena::store::{Session, Store};
use rinchess_arena::{report, runner};
use rinchess_core::{Color, DrawClaim, Game};
use rinchess_rl::encode::{Observation, Perspective, board};
use rinchess_rl::episode::{
    DrawPolicy, EndReason, Episode, EpisodeAction, EpisodeRules, EpisodeStart, Status,
};
use rinchess_search::SearchControl;
use std::fmt::Write as _;
use std::path::Path;

const CLAIM: &str = "claim:";

/// Plays the actions that are given for the whole game, by ply.
struct Scripted {
    name: &'static str,
    steps: Vec<String>,
}

impl Agent for Scripted {
    fn name(&self) -> &str {
        self.name
    }

    fn new_game(&mut self, _: &GameContext<'_>) -> Result<(), AgentError> {
        Ok(())
    }

    fn decide(&mut self, game: &Game, _: &MoveLimits) -> Result<AgentDecision, AgentError> {
        let step = &self.steps[game.moves().len()];
        let action = match step.strip_prefix(CLAIM) {
            Some("") => Action::ClaimDraw(DrawClaim::ThreefoldRepetition),
            Some(mv) => Action::ClaimDrawWith(
                DrawClaim::ThreefoldRepetition,
                game.position().parse_uci(mv).unwrap(),
            ),
            None => Action::Play(game.position().parse_uci(step).unwrap()),
        };
        Ok(AgentDecision {
            action,
            info: MoveInfo::default(),
        })
    }
}

struct Script(Vec<String>);

impl AgentFactory for Script {
    fn create(&self, engine: usize, _: &SearchControl) -> Result<Box<dyn Agent>, AgentError> {
        Ok(Box::new(Scripted {
            name: ["A", "B"][engine],
            steps: self.0.clone(),
        }))
    }
}

/// Holds an experiment and returns its records in the order of the schedule.
fn hold(experiment: &Experiment, directory: &Path, script: Option<Script>) -> Vec<GameRecord> {
    let cancel = SearchControl::new();
    let schedule = Schedule::new(&experiment.config, &experiment.suite);
    let (standard, engines) = StandardFactory::new(&experiment.config, &cancel).unwrap();
    let store = Store::create(directory, experiment, &schedule, &engines).unwrap();
    let mut writer = store.begin_session(Session::now(2)).unwrap();
    let (_, mut results) = report::collect(writer.store()).unwrap();
    let factory: &dyn AgentFactory = match &script {
        Some(script) => script,
        None => &standard,
    };
    let config = &experiment.config;
    runner::run(
        config,
        factory,
        &mut writer,
        &mut results,
        2,
        &cancel,
        |_| {},
    )
    .unwrap();
    let mut records = Vec::new();
    let store = writer.into_store();
    store
        .for_each_game(|index, record| records.push((index, record)))
        .unwrap();
    records.sort_by_key(|(index, _)| *index);
    records.into_iter().map(|(_, record)| record).collect()
}

fn experiment(directory: &TempDir, opening: (&str, &str), tournament: &str) -> Experiment {
    let (fen, moves) = opening;
    let mut suite = "schema_version = 1\nname = \"test\"\n".to_owned();
    suite += "[[opening]]\nid = \"only\"\nname = \"Only\"\n";
    if !fen.is_empty() {
        let _ = writeln!(suite, "fen = \"{fen}\"");
    }
    let _ = writeln!(suite, "moves = \"{moves}\"");
    std::fs::write(directory.path("suite.toml"), suite).unwrap();
    let text = format!(
        "schema_version = 1\nname = \"parity\"\nseed = 1\n\
         [tournament]\nformat = \"match\"\ngames = 1\n{tournament}\n\
         [openings]\npath = \"suite.toml\"\npaired = false\n\
         [limits]\ntype = \"nodes\"\nnodes = 10\n\
         [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n\
         [[engines]]\nname = \"B\"\ntype = \"native\"\nhash_mib = 1\nevaluator = \"material\"\n"
    );
    Experiment::parse(&text, &directory.path("")).unwrap()
}

/// Replays a record as an episode and compares every step.
fn compare(record: &GameRecord, rules: EpisodeRules, claim: Option<&str>) -> Status {
    let start = EpisodeStart::parse(Some(&record.initial_fen), &record.opening_moves).unwrap();
    let mut episode = Episode::new(&start, rules).unwrap();
    let mut reference = record.opening().game().unwrap();
    assert_eq!(episode.plies(), 0);
    let mut actions: Vec<EpisodeAction> = Vec::new();
    let mut last = None;
    for text in record.moves.split_whitespace() {
        assert_eq!(episode.status(), Status::Active, "{}", record.moves);
        let actor = reference.position().side_to_move();
        let mv = reference.play_uci(text).unwrap();
        let action = EpisodeAction::Play(mv);
        let transition = episode.act(action).unwrap();
        assert_eq!(transition.actor, actor);
        assert_eq!(episode.game().position(), reference.position());
        actions.push(action);
        last = Some(transition);
    }
    if let Some(claim) = claim {
        let position = episode.game().position();
        let action = match claim {
            "" => EpisodeAction::Claim(DrawClaim::ThreefoldRepetition),
            mv => {
                let mv = position.parse_uci(mv).unwrap();
                EpisodeAction::ClaimWith(DrawClaim::ThreefoldRepetition, mv)
            }
        };
        last = Some(episode.act(action).unwrap());
    }
    let last = last.unwrap();
    let expected = match record.reason {
        ArenaReason::Checkmate => EndReason::Checkmate,
        ArenaReason::Stalemate => EndReason::Stalemate,
        ArenaReason::DeadPosition => EndReason::DeadPosition,
        ArenaReason::FivefoldRepetition => EndReason::FivefoldRepetition,
        ArenaReason::SeventyFiveMoveRule => EndReason::SeventyFiveMoveRule,
        ArenaReason::ThreefoldRepetition => EndReason::ThreefoldRepetition,
        ArenaReason::FiftyMoveRule => EndReason::FiftyMoveRule,
        ArenaReason::MaxPlies => {
            assert_eq!(last.status, Status::Truncated);
            assert_eq!(last.reward, 0.0);
            assert_eq!(episode.game().outcome(), None);
            assert_eq!(record.result, GameResult::Unfinished);
            assert_eq!(episode.plies(), record.plies as usize);
            // The next state is available with its actions.
            let state = Observation::of_episode(&episode, Perspective::Actor, 8);
            assert!(!state.candidates.is_empty());
            return last.status;
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(last.status, Status::Terminated(expected));
    let reward = match record.result {
        GameResult::WhiteWins if last.actor == Color::White => 1.0,
        GameResult::BlackWins if last.actor == Color::Black => 1.0,
        GameResult::Draw => 0.0,
        other => panic!("{other:?}: nobody loses by an own move"),
    };
    assert_eq!(last.reward, reward);
    last.status
}

#[test]
fn supplied_moves_end_in_the_same_way() {
    let knights = "g1f3 g8f6 f3g1 f6g8";
    let twice = format!("{knights} {knights}");
    let many = [knights; 5].join(" ");
    let quiet = "a1a2 e8e7 a2a1 e7e8 a1a2 e8e7";
    let rook = "4k3/8/8/8/8/8/8/R3K3 w - - 144 120";
    let auto = "";
    let strict = "draw_policy = \"strict\"";
    for (opening, moves, claim, tournament, expected) in [
        (
            ("", ""),
            "f2f3 e7e5 g2g4 d8h4",
            None,
            auto,
            ArenaReason::Checkmate,
        ),
        // The rules of chess come before the limit.
        (
            ("", ""),
            "f2f3 e7e5 g2g4 d8h4",
            None,
            "max_plies = 4",
            ArenaReason::Checkmate,
        ),
        (
            ("", ""),
            "f2f3 e7e5 g2g4 d8h4",
            None,
            "max_plies = 3",
            ArenaReason::MaxPlies,
        ),
        // Automatic claims also do, but only for the current position.
        (
            ("", ""),
            &twice,
            None,
            "max_plies = 8",
            ArenaReason::ThreefoldRepetition,
        ),
        (
            ("", ""),
            &twice,
            None,
            "max_plies = 7",
            ArenaReason::MaxPlies,
        ),
        // The opening counts for repetitions but not for the limit.
        (
            ("", knights),
            knights,
            None,
            auto,
            ArenaReason::ThreefoldRepetition,
        ),
        (
            ("", knights),
            "e2e4 e7e5",
            None,
            "max_plies = 2",
            ArenaReason::MaxPlies,
        ),
        (
            ("", ""),
            &many,
            None,
            strict,
            ArenaReason::FivefoldRepetition,
        ),
        (
            ("", ""),
            &twice,
            Some(""),
            strict,
            ArenaReason::ThreefoldRepetition,
        ),
        (
            ("", knights),
            "g1f3 g8f6 f3g1",
            Some("f6g8"),
            strict,
            ArenaReason::ThreefoldRepetition,
        ),
        (
            (rook, ""),
            quiet,
            None,
            strict,
            ArenaReason::SeventyFiveMoveRule,
        ),
        (
            ("4k3/8/8/8/8/8/8/R3K3 w - - 98 120", ""),
            quiet,
            None,
            auto,
            ArenaReason::FiftyMoveRule,
        ),
        (
            ("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1", ""),
            "f1f7",
            None,
            auto,
            ArenaReason::Stalemate,
        ),
        (
            ("8/8/8/3k4/8/8/3r4/4K3 w - - 0 1", ""),
            "e1d2",
            None,
            auto,
            ArenaReason::DeadPosition,
        ),
    ] {
        let directory = TempDir::new();
        let experiment = experiment(&directory, opening, tournament);
        let mut script: Vec<String> = opening.1.split_whitespace().map(str::to_owned).collect();
        script.extend(moves.split_whitespace().map(str::to_owned));
        script.extend(claim.map(|mv| format!("{CLAIM}{mv}")));
        let records = hold(&experiment, &directory.path("run"), Some(Script(script)));
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(record.reason, expected, "{moves}");
        let is_strict = tournament.contains("strict");
        let rules = EpisodeRules {
            draw_policy: if is_strict {
                DrawPolicy::ExplicitClaim
            } else {
                DrawPolicy::AutoClaim
            },
            max_plies: experiment.config.tournament.max_plies,
        };
        let status = compare(record, rules, claim);
        assert_eq!(
            status == Status::Truncated,
            expected == ArenaReason::MaxPlies
        );
    }
}

#[test]
fn engine_games_are_identical_episodes_whatever_the_statistics_assume() {
    let suite = Path::new(common::CONFIGS).join("../../experiments/openings/default.toml");
    let suite = suite.canonicalize().unwrap();
    let mut all = Vec::new();
    for policy in ["draw", "exclude"] {
        let text = format!(
            "schema_version = 1\nname = \"parity\"\nseed = 5\n\
             [tournament]\nformat = \"match\"\npairs = 12\nmax_plies = 50\n\
             [openings]\npath = \"{}\"\nselection = \"random\"\n\
             [statistics]\nmax_plies = \"{policy}\"\n\
             [limits]\ntype = \"nodes\"\nnodes = 60\n\
             [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 1\n\
             [[engines]]\nname = \"B\"\ntype = \"native\"\nhash_mib = 1\nevaluator = \"material\"\n",
            suite.display()
        );
        let experiment = Experiment::parse(&text, Path::new("/")).unwrap();
        let expected = match policy {
            "draw" => MaxPliesPolicy::Draw,
            _ => MaxPliesPolicy::Exclude,
        };
        assert_eq!(experiment.config.statistics.max_plies, expected);
        let directory = TempDir::new();
        let records = hold(&experiment, &directory.path("run"), None);
        let rules = EpisodeRules {
            draw_policy: DrawPolicy::AutoClaim,
            max_plies: Some(50),
        };
        let results: Vec<_> = records
            .iter()
            .map(|record| (record.moves.clone(), compare(record, rules, None)))
            .collect();
        assert!(
            results
                .iter()
                .any(|(_, status)| *status == Status::Truncated)
        );
        assert!(
            results
                .iter()
                .any(|(_, status)| *status != Status::Truncated)
        );
        all.push(results);
    }
    assert_eq!(all[0], all[1]);
}

#[test]
fn a_prefix_does_not_reveal_how_the_game_went_on() {
    let moves = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6";
    let list: Vec<&str> = moves.split(' ').collect();
    let rules = EpisodeRules {
        draw_policy: DrawPolicy::AutoClaim,
        max_plies: None,
    };
    for ply in 0..=list.len() {
        let prefix = EpisodeStart::parse(None, &list[..ply].join(" ")).unwrap();
        let episode = Episode::new(&prefix, rules).unwrap();
        let seen = Observation::of_episode(&episode, Perspective::Absolute, 8);
        // Replays exactly the prefix and compares all visible positions.
        let mut game = Game::new();
        let mut boards = vec![board(game.position())];
        for text in &list[..ply] {
            game.play_uci(text).unwrap();
            boards.insert(0, board(game.position()));
        }
        boards.truncate(8);
        assert_eq!(seen.boards, boards, "ply {ply}");
        assert_eq!(episode.prefix_plies(), ply);
    }
}

#[test]
fn both_random_generators_are_the_same() {
    for seed in [0, 1, u64::MAX] {
        let mut arena = rinchess_arena::rng::Rng::for_stream(seed, "stream");
        let mut rl = rinchess_rl::rng::Rng::for_stream(seed, "stream");
        for bound in 1..200 {
            assert_eq!(arena.next_u64(), rl.next_u64());
            assert_eq!(arena.below(bound), rl.below(bound));
        }
        let mut lists = [Vec::from_iter(0..50), Vec::from_iter(0..50)];
        arena.shuffle(&mut lists[0]);
        rl.shuffle(&mut lists[1]);
        assert_eq!(lists[0], lists[1]);
    }
}
