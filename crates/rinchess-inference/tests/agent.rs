//! The library against PyTorch, and files that it must refuse.

mod common;

use common::{Scratch, VALUE_LIMIT, cases, data};
use rinchess_core::Game;
use rinchess_inference::{Agent, Error, Evaluation, Options};
use rinchess_rl::encode::{Observation, Perspective};
use rinchess_rl::episode::DrawPolicy;
use rinchess_uci::position::set_up;
use std::num::NonZeroUsize;
use std::path::Path;

fn agent(options: Options) -> Agent {
    Agent::load(&data("tiny.onnx"), options).unwrap()
}

fn count(number: usize) -> NonZeroUsize {
    NonZeroUsize::new(number).unwrap()
}

fn evaluate(agent: &mut Agent, seen: &[Observation], size: usize) -> Vec<Evaluation> {
    let seen: Vec<_> = seen.iter().collect();
    let parts = seen.chunks(size);
    parts
        .flat_map(|part| agent.evaluate(part).unwrap())
        .collect()
}

fn require_close(one: &[f32], other: &[f32]) {
    assert_eq!(one.len(), other.len());
    for (one, other) in one.iter().zip(other) {
        assert!((one - other).abs() <= VALUE_LIMIT, "{one} {other}");
    }
}

#[test]
fn values_and_moves_are_those_of_pytorch_in_every_batch() {
    let (cases, mut agent) = (cases(), agent(Options::default()));
    let seen: Vec<_> = cases
        .iter()
        .map(|case| agent.observe(&case.game()))
        .collect();
    for (case, seen) in cases.iter().zip(&seen) {
        let actions: Vec<_> = seen
            .candidates
            .iter()
            .map(|c| c.action.to_string())
            .collect();
        assert_eq!(actions.join(" "), case.actions, "{}", case.moves);
    }
    // More boards than there are cases, so that batches of 128 are full.
    let many: Vec<_> = seen.iter().cycle().take(2 * seen.len()).cloned().collect();
    for size in [1, 8, 32, 128] {
        let found = evaluate(&mut agent, &many, size);
        assert_eq!(found.len(), many.len());
        for (found, case) in found.iter().zip(cases.iter().cycle()) {
            require_close(&found.values, &case.values);
            let best = case.actions.split(' ').nth(found.best.unwrap()).unwrap();
            assert_eq!(best, case.best, "batches of {size}: {}", case.moves);
        }
    }
}

#[test]
fn options_change_nothing_but_the_work() {
    let cases = cases();
    let mut usual = agent(Options::default());
    let seen: Vec<_> = cases
        .iter()
        .map(|case| usual.observe(&case.game()))
        .collect();
    let expected = evaluate(&mut usual, &seen, seen.len());
    let mut other = agent(Options {
        threads: count(3),
        max_boards: Some(count(7)),
        ..Options::default()
    });
    for threads in [3, 2] {
        other.set_threads(count(threads)).unwrap();
        let found = evaluate(&mut other, &seen, seen.len());
        assert_eq!(found.len(), expected.len());
        for (one, two) in found.iter().zip(&expected) {
            require_close(&one.values, &two.values);
            assert_eq!(one.best, two.best);
        }
    }
}

#[test]
fn finished_games_and_empty_batches_are_no_problem() {
    let mut agent = agent(Options::default());
    assert_eq!(agent.evaluate(&[]).unwrap(), []);
    let mate = "f2f3 e7e5 g2g4 d8h4".split(' ').map(str::to_owned);
    let mate = set_up(None, &mate.collect::<Vec<_>>()).unwrap();
    let dead = set_up(Some("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), &[]).unwrap();
    let over = [agent.observe(&mate), agent.observe(&dead)];
    let nothing = Evaluation {
        values: Vec::new(),
        best: None,
    };
    let found = agent.evaluate(&over.each_ref()).unwrap();
    assert_eq!(found, [nothing.clone(), nothing.clone()]);

    let first = &cases()[0];
    let ordinary = agent.observe(&Game::new());
    let found = agent.evaluate(&[&over[0], &ordinary, &over[1]]).unwrap();
    assert_eq!((&found[0], &found[2]), (&nothing, &nothing));
    require_close(&found[1].values, &first.values);
}

#[test]
fn observations_of_another_kind_are_refused() {
    let mut agent = agent(Options::default());
    let usual = agent.observe(&Game::new());
    let require = |agent: &mut Agent, wrong: &Observation, text: &str| {
        let error = agent.evaluate(&[&usual, wrong]).unwrap_err();
        assert!(
            matches!(error, Error::Observation { board: 1, .. }),
            "{error}"
        );
        assert!(error.to_string().contains(text), "{error}");
    };
    let mut wrong = usual.clone();
    wrong.boards = vec![usual.boards[0]; 9];
    require(&mut agent, &wrong, "9 positions, but the agent sees 8");
    wrong.boards.clear();
    require(&mut agent, &wrong, "0 positions");
    wrong.boards = usual.boards.clone();
    wrong.boards[0][3] = 13;
    require(&mut agent, &wrong, "not a piece code");
    let moves = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split(' ');
    let game = set_up(None, &moves.map(str::to_owned).collect::<Vec<_>>()).unwrap();
    let claims = Observation::of_game(&game, DrawPolicy::ExplicitClaim, Perspective::Actor, 8);
    require(&mut agent, &claims, "claim a draw");
    // The agent itself can go on, because nobody claimed.
    let seen = agent.observe(&game);
    assert!(agent.evaluate(&[&seen]).unwrap()[0].best.is_some());
}

#[test]
fn the_file_says_who_it_is() {
    let agent = agent(Options::default());
    let about = agent.about();
    assert_eq!((about.agent.as_str(), about.completed), ("tiny", 50));
    assert_eq!((about.design.as_str(), about.updates), ("free", 7));
    assert_eq!((about.run.as_str(), about.history), ("fixture", 8));
    assert_eq!(about.weights.len(), 64);
}

fn refusal(path: &Path) -> String {
    let error = Agent::load(path, Options::default()).unwrap_err();
    assert!(!matches!(error, Error::Runtime(_)), "{error}");
    error.to_string()
}

#[test]
fn files_that_are_not_known_are_refused() {
    assert!(refusal(Path::new("/nowhere")).contains("cannot be read"));
    let text = Scratch::new("text", b"no model");
    assert!(refusal(&text.0).contains("cannot be played"));
    let empty = Scratch::new("empty", b"");
    assert!(refusal(&empty.0).contains("cannot be played"));
    for (name, old, new, reason) in [
        (
            "version",
            "\"version\": 1",
            "\"version\": 2",
            "rinchess-onnx-agent 2",
        ),
        (
            "contract",
            "\"contract\": 1",
            "\"contract\": 7",
            "version 7 of the tensor",
        ),
        (
            "history",
            "\"history\": 8",
            "\"history\": 4",
            "sizes: [-1, 4, 64]",
        ),
        ("view", "\"actor\"", "\"other\"", "perspective \"other\""),
        ("policy", "\"auto\"", "\"both\"", "draw policy \"both\""),
        ("input", "\"between\"", "\"betwixt\"", "other inputs"),
        ("key", "rinchess", "elsewise", "no agent"),
        // With its length, because the names of other tensors begin with it.
        ("output", "\u{6}action", "\u{6}chosen", "chosen"),
    ] {
        let file = Scratch::patched(name, old, new);
        let error = refusal(&file.0);
        assert!(error.contains(reason), "{name}: {error}");
    }
}
