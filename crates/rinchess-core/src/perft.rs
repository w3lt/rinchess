//! Perft: counting the leaves of the legal move tree.
//!
//! Comparing these counts with published values is the standard way to verify
//! move generation. Only checkmate and stalemate end a line. Draw rules are
//! ignored.

use crate::{Move, Position};

/// Returns the number of legal move sequences of exactly `depth` plies.
///
/// The last ply is counted without being played. The position is modified
/// during the count but restored before returning.
///
/// # Panics
///
/// Panics if the count exceeds [`u64::MAX`], instead of overflowing silently.
pub fn perft(position: &mut Position, depth: u32) -> u64 {
    match depth {
        0 => 1,
        1 => position.legal_move_count() as u64,
        _ => perft_divide_with(position, depth, |_, _| {}),
    }
}

/// Returns the perft count below each legal move, in generation order.
///
/// The counts add up to `perft(position, depth)` for any positive depth. At
/// depth 0 no move is played, so the result is empty.
///
/// # Panics
///
/// Panics if a count exceeds [`u64::MAX`].
pub fn perft_divide(position: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    let mut counts = Vec::new();
    if depth > 0 {
        perft_divide_with(position, depth, |mv, nodes| counts.push((mv, nodes)));
    }
    counts
}

/// Plays every legal move, reports the count below it, and returns the sum.
fn perft_divide_with(
    position: &mut Position,
    depth: u32,
    mut report: impl FnMut(Move, u64),
) -> u64 {
    let mut total: u64 = 0;
    for &mv in &position.legal_moves() {
        let undo = position.make_legal_move(mv);
        let nodes = perft(position, depth - 1);
        position.unmake_move(mv, undo);
        report(mv, nodes);
        total = total.checked_add(nodes).expect("perft count exceeds u64");
    }
    total
}
