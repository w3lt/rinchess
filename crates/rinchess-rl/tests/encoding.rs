//! The tensor contract by example.

mod common;

use rinchess_core::{Position, Square};
use rinchess_rl::encode::{
    ActionCode, Board, CONTEXT_FIELDS, Observation, Perspective, board, candidates,
};
use rinchess_rl::episode::{DrawPolicy, Episode, EpisodeRules, EpisodeStart};
use rinchess_rl::relations::{GEOMETRY_FIELDS, InvalidPiece, NOT_ALIGNED, geometry, relations};

fn episode(fen: Option<&str>, moves: &str) -> Episode {
    let rules = EpisodeRules {
        draw_policy: DrawPolicy::ExplicitClaim,
        max_plies: None,
    };
    Episode::new(&EpisodeStart::parse(fen, moves).unwrap(), rules).unwrap()
}

fn square(name: &str) -> usize {
    usize::from(common::index(name))
}

fn context(observation: &Observation, name: &str) -> i32 {
    observation.context[CONTEXT_FIELDS
        .iter()
        .position(|field| *field == name)
        .unwrap()]
}

fn code(observation: &Observation, action: &str) -> ActionCode {
    let mut candidates = observation.candidates.iter();
    let found = candidates.find(|candidate| candidate.action.to_string() == action);
    found.unwrap_or_else(|| panic!("{action}")).code
}

#[test]
fn after_e2e4_black_sees_the_board_from_the_other_side() {
    let state = episode(None, "e2e4");
    let seen = Observation::of_episode(&state, Perspective::Actor, 4);
    assert_eq!(context(&seen, "side_to_move"), 1);
    // Black's king on e8 appears on e1, and White's pawn on e4 on e5.
    assert_eq!(seen.boards[0][square("e1")], 6);
    assert_eq!(seen.boards[0][square("e5")], 7);
    assert_eq!(seen.boards[0][square("d8")], 11);
    // The target e3 becomes e6. No pawn can capture there.
    assert_eq!(context(&seen, "en_passant_target"), square("e6") as i32);
    assert_eq!(context(&seen, "en_passant_legal"), 0);
    // The earlier position is seen from the same side, although White was to move.
    assert_eq!(seen.boards.len(), 2);
    assert_eq!(seen.boards[1][square("e7")], 7);
    assert_eq!(seen.boards[1][square("e1")], 6);
    // e7e5 is encoded like e2e4.
    let e7e5 = code(&seen, "e7e5");
    assert_eq!((e7e5.kind, e7e5.from, e7e5.to), (1, 12, 28));

    let absolute = Observation::of_episode(&state, Perspective::Absolute, 1);
    assert_eq!(absolute.boards[0], board(state.game().position()));
    assert_eq!(absolute.boards[0][square("e4")], 1);
    assert_eq!(absolute.boards[0][square("e8")], 12);
    let e7e5 = code(&absolute, "e7e5");
    assert_eq!(
        (usize::from(e7e5.from), usize::from(e7e5.to)),
        (square("e7"), square("e5"))
    );
}

#[test]
fn castling_stays_on_its_side() {
    let seen = |fen| Observation::of_episode(&episode(Some(fen), ""), Perspective::Actor, 1);
    let white = seen("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1");
    let black = seen("r3k2r/8/8/8/8/8/8/R3K2R b kQ - 0 1");
    // Mirror images look the same but for the player to move.
    assert_eq!(white.boards, black.boards);
    assert_eq!(white.context[1..], black.context[1..]);
    assert_eq!(context(&white, "own_kingside"), 1);
    assert_eq!(context(&white, "own_queenside"), 0);
    assert_eq!(context(&white, "opponent_queenside"), 1);
    assert_eq!(code(&white, "e1g1"), code(&black, "e8g8"));
    let codes = |seen: &Observation| seen.candidates.iter().map(|c| c.code).collect::<Vec<_>>();
    assert_eq!(codes(&white), codes(&black));
}

#[test]
fn every_promotion_is_a_different_action() {
    let state = episode(Some("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1"), "");
    let seen = Observation::of_episode(&state, Perspective::Actor, 1);
    for (number, piece) in [(1, 'n'), (2, 'b'), (3, 'r'), (4, 'q')] {
        for target in ["a8", "b8"] {
            let found = code(&seen, &format!("a7{target}{piece}"));
            assert_eq!(found.promotion, number);
            assert_eq!(usize::from(found.to), square(target));
        }
    }
}

#[test]
fn claims_differ_from_the_moves_they_declare() {
    let state = episode(Some("6k1/5ppp/8/8/8/8/8/R5K1 w - - 100 80"), "");
    let seen = Observation::of_episode(&state, Perspective::Actor, 1);
    let play = code(&seen, "a1a8");
    let declare = code(&seen, "claim:fifty-move-rule:a1a8");
    let claim = code(&seen, "claim:fifty-move-rule");
    assert_eq!((play.from, play.to), (declare.from, declare.to));
    assert_eq!((play.kind, claim.kind, declare.kind), (1, 2, 3));
    assert_eq!(
        (play.claim_rule, claim.claim_rule, declare.claim_rule),
        (0, 2, 2)
    );
    assert_eq!((claim.from, claim.to), (64, 64));
    assert_eq!(context(&seen, "claim_fifty"), 1);
    assert_eq!(context(&seen, "claim_threefold"), 0);
}

#[test]
fn codes_are_unique_and_lead_back_to_moves() {
    for (fen, moves) in common::STARTS {
        let state = episode((!fen.is_empty()).then_some(fen), moves);
        let position = state.game().position();
        for perspective in [Perspective::Actor, Perspective::Absolute] {
            let list = candidates(state.game(), DrawPolicy::ExplicitClaim, perspective);
            assert!(list.is_sorted_by(|a, b| a.code < b.code), "{fen}");
            let is_reflected = perspective.is_reflected(position.side_to_move());
            for candidate in list.iter().filter(|candidate| candidate.code.kind == 1) {
                // From numbers to notation and from there to the move.
                let name = |code: u8| {
                    let index = usize::from(code) ^ if is_reflected { 56 } else { 0 };
                    Square::from_index(index).unwrap().to_string()
                };
                let promotion = ["", "n", "b", "r", "q"][usize::from(candidate.code.promotion)];
                let text = name(candidate.code.from) + &name(candidate.code.to) + promotion;
                assert_eq!(text, candidate.action.to_string());
                let mv = position.parse_uci(&text).unwrap();
                assert_eq!(
                    candidate.action,
                    rinchess_rl::episode::EpisodeAction::Play(mv)
                );
            }
        }
    }
}

#[test]
fn geometry_describes_ordered_pairs() {
    let tables = geometry();
    let field = |name: &str, from: &str, to: &str| {
        let index = GEOMETRY_FIELDS
            .iter()
            .position(|field| *field == name)
            .unwrap();
        tables[index][square(from) * 64 + square(to)]
    };
    assert_eq!(field("file_delta", "b1", "a3"), -1);
    assert_eq!(field("rank_delta", "b1", "a3"), 2);
    assert_eq!(field("rank_delta", "a3", "b1"), -2);
    assert_eq!(field("manhattan", "b1", "a3"), 3);
    assert_eq!(field("chebyshev", "b1", "a3"), 2);
    assert_eq!(
        (field("knight", "b1", "a3"), field("king", "b1", "a3")),
        (1, 0)
    );
    assert_eq!(
        (
            field("same_rank", "a1", "h1"),
            field("same_file", "a1", "h1")
        ),
        (1, 0)
    );
    assert_eq!(
        (
            field("same_diagonal", "a1", "h8"),
            field("same_diagonal", "h1", "a8")
        ),
        (1, 1)
    );
    assert_eq!(
        (field("king", "e4", "f5"), field("king", "e4", "e6")),
        (1, 0)
    );
    for name in GEOMETRY_FIELDS {
        assert_eq!(
            field(name, "e4", "e4"),
            i8::from(name == "is_self"),
            "{name}"
        );
    }
}

fn attacks(fen: &str) -> (Vec<bool>, Vec<u8>) {
    let pieces: Board = board(&Position::from_fen(fen).unwrap());
    let result = relations(&pieces).unwrap();
    (result.attacks, result.between)
}

#[test]
fn attacks_are_not_moves() {
    // The knight on e2 is pinned. The pawn on d4 has no capture.
    let (attacks, between) = attacks("4r1k1/8/8/8/3P4/8/4N3/4K2R w - - 0 1");
    let attacks = |from: &str, to: &str| attacks[square(from) * 64 + square(to)];
    assert!(attacks("e2", "c3"), "pinned pieces attack");
    assert!(attacks("e2", "d4"), "own pieces are defended");
    assert!(
        attacks("d4", "c5") && attacks("d4", "e5"),
        "empty squares are attacked"
    );
    assert!(!attacks("d4", "d5"), "pushes are not attacks");
    assert!(!attacks("c3", "e2"), "attacks have a direction");
    assert!(
        attacks("e8", "e2") && !attacks("e8", "e1"),
        "the knight blocks the file"
    );
    let between = |from: &str, to: &str| between[square(from) * 64 + square(to)];
    assert_eq!(between("e8", "e1"), 1);
    assert_eq!(between("e8", "e2"), 0);
    assert_eq!(between("a4", "h4"), 1);
    assert_eq!(between("e8", "d1"), NOT_ALIGNED);
    assert_eq!(between("e8", "e8"), NOT_ALIGNED);
}

#[test]
fn invalid_piece_codes_are_rejected() {
    let mut pieces = vec![0; 128];
    pieces[70] = 13;
    assert_eq!(
        relations(&pieces),
        Err(InvalidPiece {
            board: 1,
            square: 6,
            code: 13
        })
    );
}
