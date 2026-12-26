//! Games as records against the live environment, which is the definition.

use rinchess_core::Game;
use rinchess_rl::encode::{ActionCode, Perspective};
use rinchess_rl::episode::{DrawPolicy, EndReason, EpisodeRules, EpisodeStart, Status};
use rinchess_rl::record::{MoveCode, Record, RecordError, RowBatch, check, rows};
use rinchess_rl::rng::Rng;
use rinchess_rl::vector::{NO_ACTION, ObservationBatch, StepBatch, VectorConfig, VectorEnv};

const KNIGHTS: &str = "g1f3 g8f6 f3g1 f6g8";
/// More moves than an observation shows, without a repetition.
const LONG: &str = "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6 d2d3 d7d6 e1g1 e8g8";

fn rules(draw_policy: DrawPolicy, max_plies: u32) -> EpisodeRules {
    EpisodeRules {
        draw_policy,
        max_plies: Some(max_plies),
    }
}

fn live(rules: EpisodeRules, perspective: Perspective, history: usize) -> VectorEnv {
    VectorEnv::new(VectorConfig {
        slots: 1,
        rules,
        perspective,
        history,
        workers: 1,
    })
    .unwrap()
}

/// One step of a game as the environment showed it.
struct Seen {
    before: ObservationBatch,
    action: i64,
    code: ActionCode,
    step: StepBatch,
    after: ObservationBatch,
}

fn codes(moves: &str) -> Vec<MoveCode> {
    let start = EpisodeStart::parse(None, moves).unwrap();
    start.moves.into_iter().map(MoveCode::new).collect()
}

/// Plays actions until the game ends or the choice is `None`.
fn play(
    env: &mut VectorEnv,
    moves: &str,
    mut choose: impl FnMut(&VectorEnv) -> Option<usize>,
) -> (Record, Vec<Seen>) {
    let start = EpisodeStart::parse(None, moves).unwrap();
    env.reset(&[0], std::slice::from_ref(&start), false)
        .unwrap();
    let mut record = Record {
        moves: start.moves.into_iter().map(MoveCode::new).collect(),
        actions: Vec::new(),
    };
    let mut seen = Vec::new();
    while let Some(action) = choose(env) {
        let before = env.observe();
        let code = env.candidates(0)[action].code;
        let step = env.step(&[action as i64], &before.generation).unwrap();
        let after = env.observe();
        let is_over = step.reason[0] != 0;
        record.actions.push(code);
        seen.push(Seen {
            before,
            action: action as i64,
            code,
            step,
            after,
        });
        if is_over {
            break;
        }
    }
    (record, seen)
}

fn script<'a>(names: &'a str) -> impl FnMut(&VectorEnv) -> Option<usize> + 'a {
    let mut names = names.split_whitespace();
    move |env| {
        let name = names.next()?;
        let found = env
            .candidates(0)
            .iter()
            .position(|c| c.action.to_string() == name);
        Some(found.unwrap_or_else(|| panic!("{name} is not possible")))
    }
}

fn assert_row(found: &RowBatch, row: usize, seen: &Seen, history: usize, label: &str) {
    assert_eq!(found.action[row], seen.action, "{label}");
    assert_eq!(found.codes[row], seen.code, "{label}");
    assert_eq!(found.step.actor[row], seen.step.actor[0], "{label}");
    assert_eq!(found.step.reward[row], seen.step.reward[0], "{label}");
    assert_eq!(
        found.step.terminated[row], seen.step.terminated[0],
        "{label}"
    );
    assert_eq!(found.step.truncated[row], seen.step.truncated[0], "{label}");
    assert_eq!(found.step.reason[row], seen.step.reason[0], "{label}");
    assert!(found.step.stepped[row]);
    for (batch, one) in [(&found.before, &seen.before), (&found.after, &seen.after)] {
        assert_eq!(batch.generation[row], one.generation[0], "{label}");
        assert_eq!(batch.action_count[row], one.action_count[0], "{label}");
        assert_eq!(batch.pieces[row * 64..][..64], one.pieces, "{label}");
        let size = history * 64;
        assert_eq!(
            batch.history_pieces[row * size..][..size],
            one.history_pieces,
            "{label}"
        );
        assert_eq!(
            batch.history_valid[row * history..][..history],
            one.history_valid,
            "{label}"
        );
        assert_eq!(batch.context[row * 11..][..11], one.context, "{label}");
        // Rows are as wide as the widest one of the batch, and the rest is padding.
        let (width, own) = (batch.actions, one.actions);
        let columns = [
            (&batch.from_square, &one.from_square, 64),
            (&batch.to_square, &one.to_square, 64),
            (&batch.promotion, &one.promotion, 0),
            (&batch.action_kind, &one.action_kind, 0),
            (&batch.claim_rule, &one.claim_rule, 0),
        ];
        for (many, few, padding) in columns {
            let many = &many[row * width..][..width];
            assert_eq!(many[..own], few[..], "{label}");
            assert!(many[own..].iter().all(|&value| value == padding), "{label}");
        }
        let mask = &batch.legal_mask[row * width..][..width];
        assert_eq!(mask[..own], one.legal_mask, "{label}");
        assert!(mask[own..].iter().all(|&is_legal| !is_legal), "{label}");
    }
}

/// Rebuilds all plies in one batch, in a shuffled order and with duplicates.
fn assert_all_rows(
    records: &[Record],
    seen: &[Vec<Seen>],
    rules: EpisodeRules,
    perspective: Perspective,
    history: usize,
) {
    let mut requests: Vec<(usize, usize)> = (0..records.len())
        .flat_map(|record| (0..records[record].actions.len()).map(move |ply| (record, ply)))
        .collect();
    requests.extend_from_within(..requests.len().min(5));
    Rng::new(3).shuffle(&mut requests);
    let found = rows(records, &requests, rules, perspective, history).unwrap();
    for (row, &(record, ply)) in requests.iter().enumerate() {
        let label = format!("record {record}, ply {ply}");
        assert_row(&found, row, &seen[record][ply], history, &label);
    }
}

#[test]
fn every_ply_of_random_games_is_what_the_environment_showed() {
    for (index, policy) in [DrawPolicy::ExplicitClaim, DrawPolicy::AutoClaim]
        .into_iter()
        .enumerate()
    {
        for perspective in [Perspective::Actor, Perspective::Absolute] {
            for history in [1, 4, 8] {
                let rules = rules(policy, 90);
                let mut env = live(rules, perspective, history);
                let games: Vec<_> = ["", "e2e4", "e2e4 a7a6 e4e5 d7d5", LONG]
                    .iter()
                    .enumerate()
                    .map(|(game, moves)| {
                        let mut rng = Rng::for_item(7, "games", (game * 10 + index) as u64);
                        play(&mut env, moves, |env| {
                            Some(rng.below(env.candidates(0).len()))
                        })
                    })
                    .collect();
                let mut records: Vec<Record> = Vec::new();
                let mut seen = Vec::new();
                for (record, steps) in games {
                    let last = &steps.last().unwrap().step;
                    let found = check(&record, rules, perspective).unwrap();
                    assert_eq!(found.reward, last.reward[0]);
                    assert_eq!(found.status.reason().unwrap() as u8, last.reason[0]);
                    records.push(record);
                    seen.push(steps);
                }
                // The environment counts generations over all games, a record from its start.
                for steps in &mut seen {
                    let first = steps[0].before.generation[0] - 1;
                    for step in steps {
                        step.before.generation[0] -= first;
                        step.after.generation[0] -= first;
                    }
                }
                assert_all_rows(&records, &seen, rules, perspective, history);
            }
        }
    }
}

#[test]
fn ends_and_special_moves_are_rebuilt() {
    let explicit = rules(DrawPolicy::ExplicitClaim, 200);
    let shuffle = format!("{KNIGHTS} {KNIGHTS}");
    let cases = [
        ("f2f3 e7e5", "g2g4 d8h4", explicit, EndReason::Checkmate),
        (
            "f2f3 e7e5 g2g4",
            "d8h4",
            rules(DrawPolicy::ExplicitClaim, 1),
            EndReason::Checkmate,
        ),
        (
            "",
            "e2e4",
            rules(DrawPolicy::ExplicitClaim, 1),
            EndReason::MaxPlies,
        ),
        (
            &shuffle,
            "claim:threefold-repetition",
            explicit,
            EndReason::ThreefoldRepetition,
        ),
        // The declared move is not played: the position on the board stays.
        (
            "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1",
            "claim:threefold-repetition:f6g8",
            explicit,
            EndReason::ThreefoldRepetition,
        ),
        (
            &shuffle,
            "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8",
            explicit,
            EndReason::FivefoldRepetition,
        ),
        (
            "e2e4 a7a6 e4e5 d7d5",
            "e5d6 g8f6 g1f3 g7g6 f1e2 f8g7 e1g1 e8g8",
            rules(DrawPolicy::ExplicitClaim, 8),
            EndReason::MaxPlies,
        ),
        // Two promotions to less than a queen, with and without a capture.
        (
            "a2a4 b7b5 a4b5 a7a6 b5a6 b8c6 a6a7 a8b8",
            "a7b8n c6b8",
            rules(DrawPolicy::ExplicitClaim, 2),
            EndReason::MaxPlies,
        ),
        (
            "a2a4 b7b5 a4b5 a7a6 b5a6 b8c6 a6a7 a8b8",
            "a7a8r",
            rules(DrawPolicy::ExplicitClaim, 1),
            EndReason::MaxPlies,
        ),
    ];
    for (moves, names, rules, reason) in cases {
        let mut env = live(rules, Perspective::Actor, 8);
        let (record, seen) = play(&mut env, moves, script(names));
        assert_eq!(seen.len(), names.split_whitespace().count(), "{names}");
        let end = check(&record, rules, Perspective::Actor).unwrap();
        assert_eq!(end.status.reason(), Some(reason), "{names}");
        assert_eq!(
            end.reward,
            f32::from(u8::from(reason == EndReason::Checkmate)),
            "{names}"
        );
        assert_all_rows(&[record], &[seen], rules, Perspective::Actor, 8);
    }
}

#[test]
fn wrong_records_are_errors() {
    let rules = rules(DrawPolicy::ExplicitClaim, 4);
    let mut env = live(rules, Perspective::Actor, 8);
    let (good, _) = play(&mut env, "f2f3 e7e5", script("g2g4 d8h4"));
    let verify = |record: &Record| check(record, rules, Perspective::Actor);
    assert_eq!(
        verify(&good).unwrap().status,
        Status::Terminated(EndReason::Checkmate)
    );

    let changed = |change: &dyn Fn(&mut Record)| {
        let mut record = good.clone();
        change(&mut record);
        verify(&record).unwrap_err()
    };
    assert_eq!(changed(&|r| r.actions.clear()), RecordError::Empty);
    assert_eq!(
        changed(&|r| {
            r.actions.pop();
        }),
        RecordError::Unfinished
    );
    let again = |r: &mut Record| r.actions.push(r.actions[0]);
    assert_eq!(changed(&again), RecordError::AfterEnd { ply: 2 });
    assert!(matches!(
        changed(&|r| r.moves.swap(0, 1)),
        RecordError::Start(_)
    ));
    assert!(matches!(
        changed(&|r| r.moves = codes("f2f3 e7e5 g2g4 d8h4")),
        RecordError::Start(_)
    ));
    for (field, value) in [
        (0, 2),
        (0, 9),
        (1, 1),
        (2, 70),
        (3, 0),
        (4, 1),
        (2, 64),
        (3, 64),
    ] {
        let forge = |r: &mut Record| {
            let code = &mut r.actions[1];
            let fields = [
                &mut code.kind,
                &mut code.claim_rule,
                &mut code.from,
                &mut code.to,
                &mut code.promotion,
            ];
            *fields.into_iter().nth(field).unwrap() = value;
        };
        assert_eq!(
            changed(&forge),
            RecordError::Action { ply: 1 },
            "field {field} = {value}"
        );
    }
    // Claims without a right to them.
    for (kind, from, to) in [(2, 64, 64), (3, 6, 21)] {
        let claim = ActionCode {
            kind,
            claim_rule: 1,
            from,
            to,
            promotion: 0,
        };
        assert_eq!(
            changed(&|r| r.actions[0] = claim),
            RecordError::Action { ply: 0 }
        );
    }
    let missing = rows(
        std::slice::from_ref(&good),
        &[(0, 2)],
        rules,
        Perspective::Actor,
        8,
    );
    assert_eq!(missing.unwrap_err(), (0, RecordError::NoSuchPly { ply: 2 }));
    assert_eq!(NO_ACTION, -1);
}

#[test]
fn move_codes_are_unique_and_found_again() {
    let mut rng = Rng::new(5);
    for _ in 0..40 {
        let mut game = Game::new();
        for _ in 0..150 {
            let moves = game.position().legal_moves();
            let mut seen = std::collections::HashSet::new();
            for &mv in &moves {
                let code = MoveCode::new(mv);
                assert!(seen.insert(code));
                assert_eq!(
                    MoveCode::from_bits(code.bits()).find(game.position()),
                    Some(mv)
                );
            }
            if game.termination().is_some() {
                break;
            }
            game.play(moves[rng.below(moves.len())]).unwrap();
        }
    }
}
