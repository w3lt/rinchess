//! Property-based tests over random legal playouts and random text.
//!
//! The generator seed is fixed, so every run checks the same cases. Set
//! `PROPTEST_CASES` to check more, or edit `SEED` to check different ones.

mod common;

use common::{SEEDS, assert_consistent, position};
use proptest::prelude::*;
use proptest::sample::Index;
use proptest::test_runner::RngSeed;
use rinchess_core::{Game, Move, Position};
use std::collections::HashSet;

const SEED: u64 = 0x0052_494e_4348_4553;

fn config() -> ProptestConfig {
    let default = ProptestConfig::default();
    ProptestConfig {
        cases: default.cases.max(1_024),
        rng_seed: RngSeed::Fixed(SEED),
        failure_persistence: None,
        ..default
    }
}

/// A starting FEN and choices that are mapped onto the available legal moves.
fn playout() -> impl Strategy<Value = (&'static str, Vec<Index>)> {
    (
        prop::sample::select(SEEDS),
        prop::collection::vec(any::<Index>(), 0..120),
    )
}

/// Calls `visit` before each move of a playout, then once at its end.
fn play_out(fen: &str, choices: &[Index], mut visit: impl FnMut(&mut Position)) -> Position {
    let mut position = position(fen);
    for choice in choices {
        visit(&mut position);
        let moves = position.legal_moves();
        if moves.is_empty() {
            return position;
        }
        let _ = position.make_legal_move(*choice.get(&moves));
    }
    visit(&mut position);
    position
}

proptest! {
    #![proptest_config(config())]

    #[test]
    fn unmaking_any_legal_move_restores_the_position((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            let original = position.clone();
            for &mv in &original.legal_moves() {
                let undo = position.make_move(mv).unwrap();
                position.unmake_move(mv, undo);
                assert_eq!(*position, original, "{mv:?}");
            }
        });
    }

    #[test]
    fn hashes_and_bitboards_stay_consistent((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            assert_consistent(position);
            for &mv in &position.legal_moves() {
                let undo = position.make_legal_move(mv);
                assert_consistent(position);
                position.unmake_move(mv, undo);
            }
        });
    }

    /// Mixes making and unmaking in arbitrary order.
    #[test]
    fn interleaved_make_and_unmake_stay_consistent(
        fen in prop::sample::select(SEEDS),
        steps in prop::collection::vec((any::<Index>(), prop::bool::weighted(0.4)), 0..200),
    ) {
        let mut position = position(fen);
        let mut stack = Vec::new();
        for (choice, back) in steps {
            let moves = position.legal_moves();
            if back || moves.is_empty() {
                if let Some((mv, undo, before)) = stack.pop() {
                    position.unmake_move(mv, undo);
                    prop_assert_eq!(&position, &before);
                }
            } else {
                let mv: Move = *choice.get(&moves);
                let before = position.clone();
                stack.push((mv, position.make_legal_move(mv), before));
            }
            assert_consistent(&position);
        }
    }

    #[test]
    fn legal_moves_are_unique_and_never_expose_the_king((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            let mover = position.side_to_move();
            let moves = position.legal_moves();
            let unique: HashSet<_> = moves.iter().collect();
            assert_eq!(unique.len(), moves.len());
            for &mv in &moves {
                let target = position.piece_at(mv.to());
                assert!(target.is_none_or(|piece| {
                    piece.color != mover && piece.piece_type != rinchess_core::PieceType::King
                }));
                let undo = position.make_legal_move(mv);
                assert!(!position.is_attacked_by(position.king_square(mover), !mover));
                position.unmake_move(mv, undo);
            }
        });
    }

    #[test]
    fn fen_round_trip_preserves_the_complete_state((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            let text = position.to_fen();
            let parsed = Position::from_fen(&text).unwrap();
            assert_eq!(parsed, *position);
            assert_eq!(parsed.to_fen(), text);
        });
    }

    #[test]
    fn uci_round_trip_preserves_move_identity((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            for &mv in &position.legal_moves() {
                assert_eq!(position.parse_uci(&mv.to_string()), Ok(mv));
            }
        });
    }

    #[test]
    fn move_queries_agree_with_each_other((fen, choices) in playout()) {
        play_out(fen, &choices, |position| {
            let moves = position.legal_moves();
            assert_eq!(position.legal_move_count(), moves.len());
            assert_eq!(position.has_legal_moves(), !moves.is_empty());
            let captures = position.legal_captures();
            let quiets = position.legal_quiets();
            assert_eq!(captures.len() + quiets.len(), moves.len());
            assert!(captures.iter().all(|mv| mv.is_capture() && moves.contains(mv)));
            assert!(quiets.iter().all(|mv| !mv.is_capture() && moves.contains(mv)));
            assert!(moves.iter().all(|&mv| position.is_legal(mv)));
        });
    }

    #[test]
    fn undoing_a_whole_game_restores_its_start((fen, choices) in playout()) {
        let start = position(fen);
        let mut game = Game::from_position(start.clone());
        let mut history = Vec::new();
        for choice in &choices {
            if game.outcome().is_some() {
                break;
            }
            let state = (
                game.position().clone(),
                game.repetition_count(),
                game.termination(),
            );
            history.push(state);
            let mv = *choice.get(&game.position().legal_moves());
            game.play(mv).unwrap();
        }
        while let Some((position, repetitions, termination)) = history.pop() {
            prop_assert!(game.undo().is_some());
            prop_assert_eq!(game.position(), &position);
            prop_assert_eq!(game.repetition_count(), repetitions);
            prop_assert_eq!(game.termination(), termination);
        }
        prop_assert_eq!(game.undo(), None);
        prop_assert_eq!(game.position(), &start);
    }

    /// Identity must depend on the position alone, not on how it arose. The
    /// normalized FEN is an independent description of that identity.
    #[test]
    fn repetition_identity_matches_the_normalized_fen((fen, choices) in playout()) {
        let mut seen = std::collections::HashMap::new();
        play_out(fen, &choices, |position| {
            let text = position.to_fen();
            let fields: Vec<_> = text.split(' ').collect();
            let target = position.legal_en_passant_target().map(|square| square.to_string());
            let target = target.as_deref().unwrap_or("-");
            let normalized = format!("{} {} {} {target}", fields[0], fields[1], fields[2]);
            let reparsed = common::position(&format!("{normalized} 0 1"));
            assert_eq!(reparsed.repetition_key(), position.repetition_key());
            assert_eq!(reparsed.zobrist_hash(), position.zobrist_hash());
            // Equal keys if and only if equal descriptions.
            let previous = seen.insert(position.repetition_key(), normalized.clone());
            assert!(previous.is_none_or(|previous| previous == normalized));
        });
        let distinct: HashSet<_> = seen.values().collect();
        prop_assert_eq!(distinct.len(), seen.len());
    }

    #[test]
    fn notation_parsers_never_panic(text in any::<String>()) {
        let _ = Position::from_fen(&text);
        let _ = Position::startpos().parse_uci(&text);
        let _ = Game::new().play_uci(&text);
    }

    #[test]
    fn corrupted_fens_never_panic_and_yield_usable_positions(
        fen in prop::sample::select(SEEDS),
        edits in prop::collection::vec(
            (any::<Index>(), prop::sample::select(b"pnbrqkPNBRQK12345678/ wb-0ah36".as_slice())),
            1..6,
        ),
    ) {
        let mut bytes = fen.as_bytes().to_vec();
        for (index, byte) in edits {
            let index = index.index(bytes.len());
            bytes[index] = byte;
        }
        if let Ok(mut position) = Position::from_fen(std::str::from_utf8(&bytes).unwrap()) {
            assert_consistent(&position);
            rinchess_core::perft::perft(&mut position, 2);
        }
    }
}
