//! Games of uniformly random moves.

use crate::config::DatasetConfig;
use crate::{Attempt, Candidate, possible_starts, split_of};
use rinchess_core::Game;
use rinchess_rl::dataset::{is_start, start_id};
use rinchess_rl::rng::Rng;

/// Plays one random game from the initial position. It ends when a draw could be
/// claimed, when it is over, or at a random length.
///
/// # Panics
///
/// Never, because only legal moves are played.
pub fn attempt(config: &DatasetConfig, number: u64) -> Attempt {
    let mut rng = Rng::for_item(config.seed, "random-game", number);
    let length = 1 + rng.below(config.random.max_plies as usize);
    let mut game = Game::new();
    while game.moves().len() < length && is_start(&game) {
        let moves = game.position().legal_moves();
        game.play(moves[rng.below(moves.len())])
            .expect("the move is legal");
    }
    let moves: Vec<String> = game.moves().map(|mv| mv.to_string()).collect();
    let mut plies = possible_starts(None, &moves, 1).expect("the game is legal");
    if plies.is_empty() {
        return Attempt::rejected("no-start");
    }
    rng.shuffle(&mut plies);
    // The complete game, so that no two splits get prefixes of the same one.
    let group = format!("game:{}", start_id(None, moves.iter().map(String::as_str)));
    Attempt {
        candidate: Some(Candidate {
            fen: None,
            split: split_of(config.seed, &group, &config.split),
            group,
            moves,
            plies,
            category: None,
            generator: Some("uniform-random".to_owned()),
        }),
        rejections: Default::default(),
    }
}
