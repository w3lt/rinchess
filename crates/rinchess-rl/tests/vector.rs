//! Batches against the independent definition, and the guarantees of the API.

mod common;

use common::STARTS;
use rinchess_core::Game;
use rinchess_rl::encode::{CONTEXT_SIZE, Observation, Perspective};
use rinchess_rl::episode::{DrawPolicy, EpisodeRules, EpisodeStart};
use rinchess_rl::relations::relations;
use rinchess_rl::vector::{BatchError, NO_ACTION, ObservationBatch, VectorConfig, VectorEnv};

fn env(slots: usize, policy: DrawPolicy, perspective: Perspective, workers: usize) -> VectorEnv {
    VectorEnv::new(VectorConfig {
        slots,
        rules: EpisodeRules {
            draw_policy: policy,
            max_plies: Some(60),
        },
        perspective,
        history: 8,
        workers,
    })
    .unwrap()
}

fn simple(slots: usize) -> VectorEnv {
    let mut env = env(slots, DrawPolicy::AutoClaim, Perspective::Actor, 1);
    let all: Vec<usize> = (0..slots).collect();
    let starts = vec![EpisodeStart::standard(); slots];
    env.reset(&all, &starts, false).unwrap();
    env
}

fn start(index: usize) -> EpisodeStart {
    let (fen, moves) = STARTS[index % STARTS.len()];
    EpisodeStart::parse((!fen.is_empty()).then_some(fen), moves).unwrap()
}

/// A slot as the slow definition sees it.
struct Shadow {
    game: Game,
    fens: Vec<String>,
    log: String,
}

impl Shadow {
    fn new(start: &EpisodeStart) -> Self {
        let mut shadow = Self {
            game: Game::from_position(start.position.clone()),
            fens: vec![start.position.to_fen()],
            log: format!("{} |", start.position.to_fen()),
        };
        for &mv in &start.moves {
            shadow.play(&mv.to_string());
        }
        shadow
    }

    fn play(&mut self, text: &str) {
        self.game.play_uci(text).unwrap();
        self.fens.push(self.game.position().to_fen());
        self.log += &format!(" {text}");
    }

    /// Counts earlier positions with the same first four fields, where the
    /// target only counts if a capture is legal.
    fn repetitions(&self) -> usize {
        // The core is trusted for this rule, which it has its own tests for.
        self.game.repetition_count()
    }

    fn check(&self, batch: &ObservationBatch, slot: usize, env: &VectorEnv) {
        let log = &self.log;
        let config = env.config();
        let is_flipped =
            config.perspective == Perspective::Actor && self.fens.last().unwrap().contains(" b ");
        let pieces = &batch.pieces[slot * 64..][..64];
        assert_eq!(
            pieces,
            common::board(self.fens.last().unwrap(), is_flipped),
            "{log}"
        );
        for frame in 0..8 {
            let found = &batch.history_pieces[(slot * 8 + frame) * 64..][..64];
            let is_valid = batch.history_valid[slot * 8 + frame];
            match self.fens.iter().rev().nth(frame) {
                Some(fen) => {
                    assert!(is_valid, "{log}");
                    assert_eq!(
                        found,
                        common::board(fen, is_flipped),
                        "frame {frame}: {log}"
                    );
                }
                None => assert!(!is_valid && found.iter().all(|&code| code == 0), "{log}"),
            }
        }
        assert_eq!(
            batch.context[slot * CONTEXT_SIZE..][..CONTEXT_SIZE],
            common::context(&self.game, self.repetitions(), config.perspective),
            "{log}"
        );
        let expected = common::actions(&self.game, config.rules.draw_policy, config.perspective);
        assert_eq!(batch.action_count[slot] as usize, expected.len(), "{log}");
        let candidates = env.candidates(slot);
        assert_eq!(candidates.len(), expected.len(), "{log}");
        for index in 0..batch.actions {
            let place = slot * batch.actions + index;
            let found = [
                batch.action_kind[place],
                batch.claim_rule[place],
                batch.from_square[place],
                batch.to_square[place],
                batch.promotion[place],
            ];
            match expected.get(index) {
                Some((code, text)) => {
                    assert_eq!(found, *code, "{text}: {log}");
                    let candidate = candidates.get(index).expect("as many as expected");
                    assert_eq!(candidate.action.to_string(), *text, "{log}");
                    assert!(batch.legal_mask[place], "{log}");
                }
                None => {
                    assert_eq!(found, [0, 0, 64, 64, 0], "{log}");
                    assert!(!batch.legal_mask[place], "{log}");
                }
            }
        }
    }
}

/// Plays random episodes in all four modes and compares every state.
fn compare(slots: usize, steps: usize, seed: u64) -> usize {
    let mut transitions = 0;
    let mut kinds = [0; 4];
    let mut promotions = [0; 5];
    let (mut castled, mut en_passant, mut truncated, mut terminated) = (0, 0, 0, 0);
    for (mode, (policy, perspective)) in [
        (DrawPolicy::AutoClaim, Perspective::Actor),
        (DrawPolicy::ExplicitClaim, Perspective::Actor),
        (DrawPolicy::AutoClaim, Perspective::Absolute),
        (DrawPolicy::ExplicitClaim, Perspective::Absolute),
    ]
    .into_iter()
    .enumerate()
    {
        let mut env = env(slots, policy, perspective, 2);
        let mut next_start = mode;
        let mut shadows = Vec::new();
        for slot in 0..slots {
            let start = start(next_start);
            next_start += 1;
            env.reset(&[slot], std::slice::from_ref(&start), false)
                .unwrap();
            shadows.push(Shadow::new(&start));
        }
        for step in 0..steps {
            let before = env.observe();
            for (slot, shadow) in shadows.iter().enumerate() {
                shadow.check(&before, slot, &env);
            }
            if step % 16 == 0 {
                let pairs = relations(&before.pieces).unwrap();
                for (slot, shadow) in shadows.iter().enumerate() {
                    let is_flipped = perspective == Perspective::Actor
                        && shadow.game.position().side_to_move() == rinchess_core::Color::Black;
                    let range = slot * 4096..(slot + 1) * 4096;
                    let log = &shadow.log;
                    assert!(
                        pairs.attacks[range.clone()] == common::attacks(&shadow.game, is_flipped),
                        "{log}"
                    );
                    let pieces = &before.pieces[slot * 64..][..64];
                    assert!(pairs.between[range] == common::between(pieces), "{log}");
                }
            }
            let actions = env.random_actions(seed + mode as u64);
            let chosen: Vec<_> = actions
                .iter()
                .enumerate()
                .map(|(slot, &action)| env.candidates(slot)[action as usize])
                .collect();
            let result = env.step(&actions, &before.generation).unwrap();
            transitions += slots;
            let mut done = Vec::new();
            for (slot, shadow) in shadows.iter_mut().enumerate() {
                let text = chosen[slot].action.to_string();
                kinds[usize::from(chosen[slot].code.kind)] += 1;
                promotions[usize::from(chosen[slot].code.promotion)] += 1;
                let actor = shadow.game.position().side_to_move();
                assert_eq!(result.actor[slot] as usize, actor.index());
                if let Some(claim) = text.strip_prefix("claim:") {
                    assert!(result.terminated[slot], "{claim}: {}", shadow.log);
                    assert_eq!(result.reward[slot], 0.0);
                    done.push(slot);
                    terminated += 1;
                    continue;
                }
                let mv = shadow.game.position().parse_uci(&text).unwrap();
                castled += usize::from(mv.is_castling());
                en_passant += usize::from(mv.kind() == rinchess_core::MoveKind::EnPassant);
                shadow.play(&text);
                let is_mate = shadow.game.position().is_checkmate();
                assert_eq!(result.reward[slot], if is_mate { 1.0 } else { 0.0 });
                let is_claimed = policy == DrawPolicy::AutoClaim
                    && (shadow.game.repetition_count() >= 3
                        || shadow.game.position().halfmove_clock() >= 100);
                let is_over = shadow.game.termination().is_some() || is_claimed;
                assert_eq!(result.terminated[slot], is_over, "{}", shadow.log);
                assert!(!(result.terminated[slot] && result.truncated[slot]));
                assert_eq!(
                    result.reason[slot] == 0,
                    !(is_over || result.truncated[slot])
                );
                if result.truncated[slot] {
                    truncated += 1;
                    // The next state is complete.
                    shadow.check(&env.observe(), slot, &env);
                }
                if is_over {
                    terminated += 1;
                    assert!(env.candidates(slot).is_empty());
                }
                if is_over || result.truncated[slot] {
                    done.push(slot);
                }
            }
            for slot in done {
                let start = start(next_start);
                next_start += 1;
                env.reset(&[slot], std::slice::from_ref(&start), false)
                    .unwrap();
                shadows[slot] = Shadow::new(&start);
            }
        }
    }
    println!(
        "{transitions} transitions: kinds {kinds:?}, promotions {promotions:?}, {castled} castled, \
         {en_passant} en passant, {terminated} terminated, {truncated} truncated"
    );
    assert!(castled > 0 && en_passant > 0 && terminated > 0 && truncated > 0);
    assert!(kinds[1..].iter().all(|&count| count > 0));
    assert!(promotions.iter().all(|&count| count > 0));
    transitions
}

#[test]
fn a_hundred_thousand_transitions_agree_with_scalar_games() {
    // Each mode starts from all special positions and has its own seed.
    let transitions: usize = std::thread::scope(|scope| {
        let threads = [11, 22].map(|seed| scope.spawn(move || compare(28, 450, seed)));
        threads.map(|thread| thread.join().unwrap()).iter().sum()
    });
    assert!(transitions >= 100_000, "{transitions}");
}

#[test]
fn any_game_is_observed_like_its_episode() {
    for (fen, moves) in STARTS {
        let start = EpisodeStart::parse((!fen.is_empty()).then_some(fen), moves).unwrap();
        let mut game = Game::from_position(start.position.clone());
        for &mv in &start.moves {
            game.play(mv).unwrap();
        }
        for history in [1, 4, 8] {
            let rules = EpisodeRules {
                draw_policy: DrawPolicy::ExplicitClaim,
                max_plies: None,
            };
            let episode = rinchess_rl::episode::Episode::new(&start, rules).unwrap();
            assert_eq!(
                Observation::of_game(&game, rules.draw_policy, Perspective::Actor, history),
                Observation::of_episode(&episode, Perspective::Actor, history)
            );
        }
    }
}

#[test]
fn trajectories_do_not_depend_on_the_number_of_threads() {
    let run = |workers| {
        let mut env = env(100, DrawPolicy::ExplicitClaim, Perspective::Actor, workers);
        let all: Vec<usize> = (0..100).collect();
        let starts: Vec<_> = (0..100).map(start).collect();
        env.reset(&all, &starts, false).unwrap();
        let mut history = vec![env.observe()];
        let mut steps = Vec::new();
        for _ in 0..80 {
            let actions = env.random_actions(3);
            let generation = history.last().unwrap().generation.clone();
            steps.push(env.step(&actions, &generation).unwrap());
            history.push(env.observe());
        }
        (history, steps)
    };
    let expected = run(1);
    assert!(expected.1.last().unwrap().stepped.contains(&false));
    for workers in [2, 4] {
        assert!(run(workers) == expected, "{workers} threads");
    }
}

/// Everything that a rejected call must not change.
fn state(env: &VectorEnv) -> ObservationBatch {
    env.observe()
}

#[test]
fn invalid_batches_change_nothing() {
    let mut env = simple(4);
    env.deactivate(&[3]).unwrap();
    let before = state(&env);
    let generations = before.generation.clone();
    let mut outdated = generations.clone();
    outdated[2] -= 1;
    for (actions, generations, slot, expected) in [
        ([0, 20, 0, -1], &generations, 1, "not one of the 20"),
        ([0, 0, -2, -1], &generations, 2, "not one of the 20"),
        ([0, 0, 0, -1], &outdated, 2, "generation"),
        ([0, 0, 0, 0], &generations, 3, "inactive"),
    ] {
        let error = env.step(&actions, generations).unwrap_err();
        let BatchError::Slots(problems) = &error else {
            panic!("{error}")
        };
        assert_eq!(problems[0].0, slot);
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(state(&env), before);
    }
    assert!(matches!(env.step(&[0], &[1]), Err(BatchError::Shape(_))));

    let good = EpisodeStart::standard();
    let mated = EpisodeStart::parse(None, "f2f3 e7e5 g2g4 d8h4").unwrap();
    for (slots, starts, expected) in [
        (vec![0, 1], vec![good.clone(), mated.clone()], "terminal"),
        (vec![0, 0], vec![good.clone(); 2], "twice"),
        (vec![0, 9], vec![good.clone(); 2], "no such slot"),
        (vec![0, 1], vec![good.clone()], "1 starts for 2 slots"),
    ] {
        let error = env.reset(&slots, &starts, false).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(state(&env), before);
    }
    assert!(env.deactivate(&[0, 9]).is_err());
    assert_eq!(state(&env), before);

    // With permission, the slot is over from the beginning.
    env.reset(&[1], &[mated], true).unwrap();
    assert_eq!(state(&env).action_count[1], 0);
    let error = env.step(&[-1, 0, -1, -1], &state(&env).generation);
    assert!(error.unwrap_err().to_string().contains("ended: checkmate"));
}

#[test]
fn an_action_for_an_earlier_episode_is_noticed() {
    let mut env = simple(1);
    let old = env.observe();
    let index = 3;
    let before = env.candidates(0)[index].action;
    // The same index is in range after the reset but means another move.
    let other = EpisodeStart::parse(None, "e2e4").unwrap();
    env.reset(&[0], &[other], false).unwrap();
    assert!(index < env.candidates(0).len());
    assert_ne!(env.candidates(0)[index].action, before);
    let error = env.step(&[index as i64], &old.generation).unwrap_err();
    assert!(error.to_string().contains("for generation 1"), "{error}");
    assert_eq!(env.episode(0).unwrap().plies(), 0);
    let new = env.observe();
    env.step(&[index as i64], &new.generation).unwrap();
}

#[test]
fn finished_slots_are_frozen_until_they_are_reset() {
    let mut env = simple(2);
    let start = EpisodeStart::parse(None, "f2f3 e7e5 g2g4").unwrap();
    env.reset(&[0], &[start], false).unwrap();
    let mate = env
        .candidates(0)
        .iter()
        .position(|candidate| candidate.action.to_string() == "d8h4")
        .unwrap() as i64;
    let result = env
        .step(&[mate, NO_ACTION], &env.observe().generation)
        .unwrap();
    assert_eq!(result.stepped, [true, false]);
    assert_eq!((result.reward[0], result.reason[0]), (1.0, 1));
    let after = env.observe();
    assert_eq!(after.action_count, [0, 20]);
    assert_eq!(env.random_actions(0)[0], NO_ACTION);
    assert!(env.step(&[0, 0], &after.generation).is_err());
    assert_eq!(env.observe(), after, "slot 1 has not moved either");
    env.step(&[NO_ACTION, 0], &after.generation).unwrap();
    assert_eq!(
        env.observe().generation,
        [after.generation[0], after.generation[1] + 1]
    );
    env.reset(&[0], &[EpisodeStart::standard()], false).unwrap();
    assert_eq!(env.observe().action_count[0], 20);
}

#[test]
fn a_position_with_more_actions_than_a_byte_can_count() {
    // 218 moves is the known maximum. Claims double them.
    let fen = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 99 100";
    let start = EpisodeStart::parse(Some(fen), "").unwrap();
    let mut env = env(2, DrawPolicy::ExplicitClaim, Perspective::Actor, 1);
    env.reset(&[0, 1], &[start, EpisodeStart::standard()], false)
        .unwrap();
    let batch = env.observe();
    // Captures reset the clock, so they cannot be declared.
    let position = env.episode(0).unwrap().game().position();
    assert_eq!(position.legal_moves().len(), 218);
    let quiets = position.legal_quiets().len();
    assert_eq!(batch.action_count, [218 + quiets as i32, 20]);
    assert_eq!(batch.actions, 218 + quiets);
    assert!(batch.actions > 255);
}

#[test]
fn impossible_configurations_are_rejected() {
    let valid = *simple(1).config();
    let rules = EpisodeRules {
        max_plies: Some(0),
        ..valid.rules
    };
    for config in [
        VectorConfig { slots: 0, ..valid },
        VectorConfig {
            history: 3,
            ..valid
        },
        VectorConfig {
            workers: 0,
            ..valid
        },
        VectorConfig { rules, ..valid },
    ] {
        assert!(matches!(VectorEnv::new(config), Err(BatchError::Config(_))));
    }
}
