//! Generated starts against slow definitions that work on moves as text.

use rinchess_core::{Game, MoveKind};
use rinchess_rl::encode::Perspective;
use rinchess_rl::episode::{DrawPolicy, Episode, EpisodeRules, EpisodeStart};
use rinchess_rl::record::{MoveCode, Record, start_position};
use rinchess_rl::rng::Rng;
use rinchess_rl::starts::{continuation, decisions, playout, replacements};
use rinchess_rl::vector::{VectorConfig, VectorEnv};

const RULES: EpisodeRules = EpisodeRules {
    draw_policy: DrawPolicy::ExplicitClaim,
    max_plies: Some(400),
};

fn uci(codes: &[MoveCode]) -> Vec<String> {
    let mut game = Game::new();
    let play = |code: &MoveCode| {
        let mv = code.find(game.position()).unwrap();
        game.play(mv).unwrap();
        mv.to_string()
    };
    codes.iter().map(play).collect()
}

/// The legal moves as text in the order in which they are drawn.
fn ordered(game: &Game) -> Vec<String> {
    let square = |text: &str| (text.as_bytes()[1], text.as_bytes()[0]);
    let mut moves: Vec<String> = game
        .position()
        .legal_moves()
        .iter()
        .map(ToString::to_string)
        .collect();
    moves.sort_by_key(|mv| (square(&mv[..2]), square(&mv[2..4]), "nbrq".find(&mv[4..])));
    moves
}

fn is_playable(moves: &[String], rules: EpisodeRules) -> bool {
    EpisodeStart::parse(None, &moves.join(" "))
        .is_ok_and(|start| Episode::new(&start, rules).is_ok())
}

#[test]
fn a_playout_follows_the_weights_in_the_documented_order() {
    let mut special = std::collections::BTreeSet::new();
    for weight in [1, 4] {
        for seed in 0..60 {
            let depth = 1 + seed as usize * 3;
            let found = playout(&mut Rng::new(seed), depth, weight, RULES);
            let mut rng = Rng::new(seed);
            let mut game = Game::new();
            for _ in 0..depth {
                if game.termination().is_some() {
                    break;
                }
                // One ticket for a quiet move, and several for each capture.
                let mut tickets = Vec::new();
                for mv in game
                    .position()
                    .legal_moves()
                    .iter()
                    .filter(|mv| mv.is_capture())
                {
                    special.insert(match mv.kind() {
                        MoveKind::EnPassant => "en passant",
                        MoveKind::PromotionCapture(_) => "promotion",
                        _ => "ordinary",
                    });
                }
                for mv in ordered(&game) {
                    let mut after = game.clone();
                    after.play_uci(&mv).unwrap();
                    let count = |game: &Game| game.position().occupied().count();
                    let copies = if count(&after) < count(&game) {
                        weight
                    } else {
                        1
                    };
                    tickets.extend(std::iter::repeat_n(mv, copies));
                }
                game.play_uci(&tickets[rng.below(tickets.len())]).unwrap();
            }
            let expected: Vec<String> = game.moves().map(|mv| mv.to_string()).collect();
            let is_valid = game.termination().is_none();
            assert_eq!(found.map(|codes| uci(&codes)), is_valid.then_some(expected));
        }
    }
    assert_eq!(
        special.len(),
        3,
        "every kind of capture had to be weighed: {special:?}"
    );
}

#[test]
fn an_end_at_or_before_the_depth_rejects_the_playout() {
    // Among very long games there are ends, and no result is shorter than asked for.
    let found: Vec<_> = (0..60)
        .map(|seed| playout(&mut Rng::new(seed), 600, 4, RULES))
        .collect();
    assert!(found.iter().any(Option::is_none));
    assert!(found.iter().flatten().all(|codes| codes.len() == 600));
}

fn random_record(seed: u64, moves: &str, cap: u32) -> (Record, Vec<String>) {
    let mut env = VectorEnv::new(VectorConfig {
        slots: 1,
        rules: EpisodeRules {
            max_plies: Some(cap),
            ..RULES
        },
        perspective: Perspective::Actor,
        history: 1,
        workers: 1,
    })
    .unwrap();
    let start = EpisodeStart::parse(None, moves).unwrap();
    env.reset(&[0], std::slice::from_ref(&start), false)
        .unwrap();
    let moves = start.moves.into_iter().map(MoveCode::new).collect();
    let mut record = Record {
        moves,
        actions: Vec::new(),
    };
    let mut names = Vec::new();
    let mut rng = Rng::new(seed);
    loop {
        let action = rng.below(env.candidates(0).len());
        let candidate = env.candidates(0)[action];
        record.actions.push(candidate.code);
        names.push(candidate.action.to_string());
        let generation = [env.generation(0) as i64];
        if env.step(&[action as i64], &generation).unwrap().reason[0] != 0 {
            return (record, names);
        }
    }
}

#[test]
fn replacements_are_all_other_moves_that_can_be_played_on() {
    for (seed, moves) in ["", "f2f3 e7e5", "e2e4 e7e5 f1c4 b8c6 d1h5"]
        .into_iter()
        .enumerate()
    {
        let (record, names) = random_record(seed as u64, moves, 40);
        let mut line: Vec<String> = moves.split_whitespace().map(str::to_owned).collect();
        let mut eligible = Vec::new();
        for (ply, name) in names.iter().enumerate() {
            let is_move = !name.starts_with("claim");
            let game_moves = line.join(" ");
            let mut game = Game::new();
            for mv in game_moves.split_whitespace() {
                game.play_uci(mv).unwrap();
            }
            let mut expected = ordered(&game);
            expected.retain(|mv| {
                let mut other = line.clone();
                other.push(mv.clone());
                is_move && mv != name && is_playable(&other, RULES)
            });
            let found = replacements(&record, ply, RULES, Perspective::Actor).unwrap();
            let found: Vec<String> = found
                .iter()
                .map(|code| code.find(game.position()).unwrap().to_string())
                .collect();
            assert_eq!(found, expected, "ply {ply}");
            if !expected.is_empty() {
                eligible.push(ply);
            }
            if is_move {
                line.push(name.clone());
            }
        }
        assert_eq!(
            decisions(&record, RULES, Perspective::Actor).unwrap(),
            eligible
        );
    }
}

#[test]
fn mates_and_automatic_claims_are_no_replacements() {
    // Black played something else than d8h4, which would have been mate.
    let mut record = random_record(0, "f2f3 e7e5 g2g4", 1).0;
    record.actions[0].kind = 1;
    (record.actions[0].from, record.actions[0].to) = (12, 20); // e7e6 is impossible.
    assert!(replacements(&record, 0, RULES, Perspective::Actor).is_err());
    (record.actions[0].from, record.actions[0].to) = (8, 16); // a7a6
    let game = |code: &MoveCode| {
        let start = EpisodeStart::parse(None, "f2f3 e7e5 g2g4").unwrap();
        let mut game = Game::from_position(start.position);
        start.moves.iter().for_each(|&mv| game.play(mv).unwrap());
        code.find(game.position()).unwrap().to_string()
    };
    let found = replacements(&record, 0, RULES, Perspective::Actor).unwrap();
    let found: Vec<String> = found.iter().map(game).collect();
    assert_eq!(found.len(), 28); // Of 30 moves, neither a7a6 nor d8h4.
    assert!(!found.contains(&"d8h4".to_owned()));

    // With automatic claims, a move to the third occurrence ends the game.
    let line = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1";
    let (mut record, _) = random_record(0, line, 1);
    (record.actions[0].from, record.actions[0].to) = (8, 16);
    let count = |policy| {
        let rules = EpisodeRules {
            draw_policy: policy,
            max_plies: Some(400),
        };
        replacements(&record, 0, rules, Perspective::Actor)
            .unwrap()
            .len()
    };
    assert_eq!(
        count(DrawPolicy::ExplicitClaim),
        count(DrawPolicy::AutoClaim) + 1
    );
}

#[test]
fn a_continuation_is_the_start_and_the_first_moves() {
    let perspective = Perspective::Actor;
    let (record, names) = random_record(4, "e2e4 a7a6 e4e5", 20);
    for plies in [0, 1, 7, 19] {
        let mut expected: Vec<String> = ["e2e4", "a7a6", "e4e5"].map(str::to_owned).to_vec();
        expected.extend_from_slice(&names[..plies]);
        let found = continuation(&record, plies, perspective).unwrap();
        assert_eq!(uci(&found), expected);
        let fen = start_position(&found, RULES).unwrap().to_fen();
        let start = EpisodeStart::parse(None, &expected.join(" ")).unwrap();
        let episode = Episode::new(&start, RULES).unwrap();
        assert_eq!(fen, episode.game().position().to_fen());
    }
    assert!(continuation(&record, 21, perspective).is_err());
}

#[test]
fn codes_with_an_impossible_promotion_are_no_moves() {
    let perspective = Perspective::Actor;
    let (mut record, _) = random_record(4, "", 20);
    for promotion in [5, 8, 16, 32, 255] {
        // 16 shifted by 12 bits leaves nothing of a 16-bit number, like no promotion.
        record.actions[3].promotion = promotion;
        assert_eq!(record.actions[3].played(false), None, "{promotion}");
        assert!(continuation(&record, 4, perspective).is_err());
        assert!(decisions(&record, RULES, perspective).is_err());
    }
}
