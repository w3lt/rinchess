//! Generated starts: random games from the initial position, and other ways to
//! continue games that were played.
//!
//! Nothing here chooses what is worth learning. The functions only list what is
//! possible, in an order that does not depend on how moves are generated, so that
//! a seed gives the same start in every version.

use crate::encode::Perspective;
use crate::episode::{EpisodeRules, StartError, is_playable};
use crate::record::{MoveCode, Record, RecordError};
use crate::rng::Rng;
use rinchess_core::{Game, Move};

/// Returns all legal moves, sorted by origin, destination, and promotion.
fn ordered_moves(game: &Game) -> Vec<Move> {
    let mut moves: Vec<Move> = game.position().legal_moves().iter().copied().collect();
    moves.sort_unstable_by_key(|mv| {
        (
            mv.from().index(),
            mv.to().index(),
            mv.promotion().map(|piece| piece as u8),
        )
    });
    moves
}

/// Plays `depth` random moves from the initial position.
///
/// Every capture, also en passant and by a promotion, is `capture_weight` times as
/// likely as any other legal move. With 1, all moves are equally likely. Each move
/// uses one number from the generator, below the sum of the weights.
///
/// Returns `None` if the game ended by the rules at or before this depth, or if the
/// position is no start under the rules. A draw that could be claimed is no end.
///
/// # Panics
///
/// Panics if `capture_weight` is 0.
pub fn playout(
    rng: &mut Rng,
    depth: usize,
    capture_weight: usize,
    rules: EpisodeRules,
) -> Option<Vec<MoveCode>> {
    assert!(capture_weight > 0, "every legal move needs a weight");
    let weight = |mv: &Move| if mv.is_capture() { capture_weight } else { 1 };
    let mut game = Game::new();
    for _ in 0..depth {
        let moves = ordered_moves(&game);
        let mut ticket = rng.below(moves.iter().map(weight).sum());
        let chosen = moves.iter().find(|mv| {
            let is_chosen = ticket < weight(mv);
            ticket = ticket.saturating_sub(weight(mv));
            is_chosen
        });
        let chosen = *chosen.expect("the ticket is below the sum of all weights");
        game.play(chosen).expect("legal moves can be played");
        if game.termination().is_some() {
            return None;
        }
    }
    is_playable(&game, rules.draw_policy).then(|| game.moves().map(MoveCode::new).collect())
}

/// Plays the moves of a record and calls a function before each action that is a
/// move, with its number, its code, and the game.
fn walk(
    record: &Record,
    plies: usize,
    perspective: Perspective,
    mut visit: impl FnMut(usize, MoveCode, &mut Game),
) -> Result<Game, RecordError> {
    let mut game = Game::new();
    let play = |game: &mut Game, code: MoveCode| {
        let mv = code.find(game.position())?;
        game.play(mv).ok()
    };
    for (ply, &code) in record.moves.iter().enumerate() {
        play(&mut game, code).ok_or(RecordError::Start(StartError::Move {
            ply,
            problem: "the move is not possible".to_owned(),
        }))?;
    }
    for ply in 0..plies {
        let code = record
            .actions
            .get(ply)
            .ok_or(RecordError::NoSuchPly { ply })?;
        let is_reflected = perspective.is_reflected(game.position().side_to_move());
        let Some(code) = code.played(is_reflected) else {
            // A claim ends the episode, so nothing can follow.
            return if ply + 1 == record.actions.len() {
                Ok(game)
            } else {
                Err(RecordError::AfterEnd { ply: ply + 1 })
            };
        };
        if code.find(game.position()).is_none() {
            return Err(RecordError::Action { ply });
        }
        visit(ply, code, &mut game);
        play(&mut game, code).ok_or(RecordError::Action { ply })?;
    }
    Ok(game)
}

/// Returns the other legal moves after which a new episode can start.
fn others(
    game: &mut Game,
    played: MoveCode,
    rules: EpisodeRules,
) -> impl Iterator<Item = MoveCode> {
    ordered_moves(game).into_iter().filter_map(move |mv| {
        let code = MoveCode::new(mv);
        if code == played {
            return None;
        }
        game.play(mv).expect("legal moves can be played");
        let is_possible = is_playable(game, rules.draw_policy);
        game.undo();
        is_possible.then_some(code)
    })
}

/// Returns the numbers of all played moves for which there is a
/// [replacement](replacements), in ascending order.
///
/// # Errors
///
/// Fails if a move is not possible.
pub fn decisions(
    record: &Record,
    rules: EpisodeRules,
    perspective: Perspective,
) -> Result<Vec<usize>, RecordError> {
    let mut found = Vec::new();
    walk(
        record,
        record.actions.len(),
        perspective,
        |ply, code, game| {
            if others(game, code, rules).next().is_some() {
                found.push(ply);
            }
        },
    )?;
    Ok(found)
}

/// Returns the legal moves that were not played at some ply and after which a new
/// episode with these rules can start, sorted by origin, destination, and
/// promotion. The limit of the old episode does not matter. There are none for a
/// claim.
///
/// # Errors
///
/// Fails if a move is not possible or the record is too short.
pub fn replacements(
    record: &Record,
    ply: usize,
    rules: EpisodeRules,
    perspective: Perspective,
) -> Result<Vec<MoveCode>, RecordError> {
    let mut found = Vec::new();
    walk(record, ply + 1, perspective, |at, code, game| {
        if at == ply {
            found.extend(others(game, code, rules));
        }
    })?;
    Ok(found)
}

/// Returns the moves before the start of a record and its first `plies` moves.
///
/// # Errors
///
/// Fails if a move is not possible, is a claim, or does not exist.
pub fn continuation(
    record: &Record,
    plies: usize,
    perspective: Perspective,
) -> Result<Vec<MoveCode>, RecordError> {
    let game = walk(record, plies, perspective, |_, _, _| ())?;
    let moves: Vec<MoveCode> = game.moves().map(MoveCode::new).collect();
    if moves.len() != record.moves.len() + plies {
        return Err(RecordError::Action { ply: plies - 1 });
    }
    Ok(moves)
}
