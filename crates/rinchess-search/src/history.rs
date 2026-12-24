//! The positions leading to the current node.

use crate::MAX_PLY;
use rinchess_core::{DrawClaim, Game};

/// Plies without a pawn move or capture that allow a fifty-move claim.
const FIFTY_MOVE_PLIES: u32 = 100;

/// `FREE_REACH[w]` is the largest reach at which `w` distinct reversible
/// predecessors cannot influence the result through repetition. The last entry
/// holds for all larger `w`; without predecessors there is no limit.
///
/// A repetition matters from its third occurrence. If a predecessor `Q`, `s`
/// plies back, occurred only once so far, the search must visit it twice. The
/// first visit closes a cycle of `s + i` plies, and since no side can restore a
/// position with a single move, a cycle has an even length of at least four.
/// The second visit takes at least four more plies. The earliest one possible
/// is therefore at ply
///
/// - `s = 1`: `i = 3`, so 7;
/// - `s = 2`: `i = 2`, so 6;
/// - `s ≥ 3`: `i ≥ 1`, so 5.
const FREE_REACH: [u32; 4] = [u32::MAX, 6, 5, 4];

#[derive(Clone, Copy, Debug)]
struct Entry {
    hash: u64,
    clock: u32,
    /// How often this position has occurred, itself included.
    count: u32,
    /// One more than the index of the latest entry, up to this one, whose
    /// `count` is at least two; zero if there is none.
    last_repeated: usize,
    /// The sum of `mix(hash)` over all entries up to this one.
    sum: u64,
}

/// All positions from the start of the game to the current search node.
///
/// Repetitions are recognized by Zobrist hash alone. Two different positions
/// have equal hashes with a probability of about 2^-64 per comparison.
#[derive(Debug)]
pub(crate) struct PathHistory {
    entries: Vec<Entry>,
}

impl PathHistory {
    /// Collects the positions of a game that can still recur.
    pub(crate) fn new(game: &Game) -> Self {
        let reversible = game.position().halfmove_clock() as usize;
        let mut game = game.clone();
        let mut path = vec![(
            game.position().zobrist_hash(),
            game.position().halfmove_clock(),
        )];
        while path.len() <= reversible && game.undo().is_some() {
            let position = game.position();
            path.push((position.zobrist_hash(), position.halfmove_clock()));
        }
        let mut history = Self {
            entries: Vec::with_capacity(path.len() + MAX_PLY),
        };
        for (hash, clock) in path.into_iter().rev() {
            history.push(hash, clock);
        }
        history
    }

    /// Returns the index of the first position that could equal a successor of
    /// the last one.
    fn window_start(&self, clock: u32) -> usize {
        (self.entries.len() - 1).saturating_sub(clock as usize)
    }

    /// Returns how often a position will have occurred if a move leads to it
    /// now.
    #[inline]
    fn occurrences(&self, hash: u64, clock: u32) -> u32 {
        let index = self.entries.len();
        let predecessors = index.min(clock as usize);
        // Only positions with the same side to move can be equal, and the
        // shortest cycle has four plies.
        let mut count = 1;
        let mut distance = 4;
        while distance <= predecessors {
            count += u32::from(self.entries[index - distance].hash == hash);
            distance += 2;
        }
        count
    }

    /// Appends the position after a move.
    #[inline]
    pub(crate) fn push(&mut self, hash: u64, clock: u32) {
        let index = self.entries.len();
        let count = self.occurrences(hash, clock);
        let previous = self.entries.last();
        let last_repeated = if count >= 2 {
            index + 1
        } else {
            previous.map_or(0, |entry| entry.last_repeated)
        };
        let sum = previous
            .map_or(0, |entry| entry.sum)
            .wrapping_add(mix(hash));
        self.entries.push(Entry {
            hash,
            clock,
            count,
            last_repeated,
            sum,
        });
    }

    /// Removes the last position.
    #[inline]
    pub(crate) fn pop(&mut self) {
        self.entries.pop();
    }

    /// Returns the number of positions, for checking that searches restore it.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns the draw that can be claimed in the current position, if any.
    #[inline]
    pub(crate) fn claim(&self) -> Option<DrawClaim> {
        let current = self.entries.last()?;
        if current.count >= 3 {
            Some(DrawClaim::ThreefoldRepetition)
        } else if current.clock >= FIFTY_MOVE_PLIES {
            Some(DrawClaim::FiftyMoveRule)
        } else {
            None
        }
    }

    /// Returns whether a draw can be claimed by declaring some move from the
    /// current position. False positives are possible, but no false negatives.
    #[inline]
    pub(crate) fn may_claim_with_a_move(&self) -> bool {
        self.entries.last().is_some_and(|current| {
            // A third occurrence needs a position that occurred twice.
            current.clock + 1 >= FIFTY_MOVE_PLIES
                || current.last_repeated > self.window_start(current.clock)
        })
    }

    /// Returns whether a draw can be claimed by declaring a move that leads to
    /// the given position.
    #[inline]
    pub(crate) fn is_claimable_after(&self, hash: u64, clock: u32) -> bool {
        clock >= FIFTY_MOVE_PLIES || self.occurrences(hash, clock) >= 3
    }

    /// Identifies everything about the history that can influence a search
    /// from the current position with the given *reach*.
    ///
    /// The reach is the largest number of plies after which the search asks for
    /// a claim or an automatic draw, counting only lines of reversible moves.
    /// It is a property of the search, which has to measure it: quiescence
    /// search and scores from the transposition table extend it beyond the
    /// nominal depth.
    ///
    /// Two nodes with the same position and the same context for some reach
    /// get the same answers up to that distance, and therefore any bound proved
    /// by such a search holds for both. The context is zero if the history is
    /// provably irrelevant. It is computed in constant time.
    #[inline]
    pub(crate) fn context(&self, reach: u32) -> u64 {
        let Some(current) = self.entries.last() else {
            return 0;
        };
        let start = self.window_start(current.clock);
        let predecessors = self.entries.len() - 1 - start;
        let repetition_matters = predecessors > 0
            && (current.last_repeated > start || reach > FREE_REACH[predecessors.min(3)]);
        let clock_matters = current.clock.saturating_add(reach) >= FIFTY_MOVE_PLIES;
        if !repetition_matters && !clock_matters {
            return 0;
        }
        let mut context = 1;
        if repetition_matters {
            // A sum identifies the multiset of positions, whose order is
            // irrelevant for counting.
            let before = start.checked_sub(1).map_or(0, |i| self.entries[i].sum);
            let last = self.entries[self.entries.len() - 2].sum;
            context = mix(context ^ last.wrapping_sub(before));
        }
        if clock_matters {
            context = mix(context ^ u64::from(current.clock));
        }
        context | 1
    }
}

/// Scrambles a value (the finalizer of SplitMix64), so that sums of hashes do
/// not cancel out structurally.
#[inline]
const fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rinchess_core::Position;

    const SHUFFLE: [&str; 4] = ["g1f3", "g8f6", "f3g1", "f6g8"];

    fn game(moves: &[&str]) -> Game {
        let mut game = Game::new();
        for mv in moves {
            game.play_uci(mv).unwrap();
        }
        game
    }

    fn history(moves: &[&str]) -> PathHistory {
        PathHistory::new(&game(moves))
    }

    #[test]
    fn counts_agree_with_the_game() {
        // A deterministic walk of king and rook moves, which repeats often.
        let position = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 0 1").unwrap();
        let mut game = Game::from_position(position);
        let mut incremental = PathHistory::new(&game);
        let mut state = 7_u64;
        let mut repeated = 0;
        while game.termination().is_none() {
            state = mix(state);
            let moves = game.position().legal_moves();
            // Few choices per position, to provoke repetitions.
            game.play(moves[(state % 2) as usize % moves.len()])
                .unwrap();
            let position = game.position();
            incremental.push(position.zobrist_hash(), position.halfmove_clock());
            let count = game.repetition_count() as u32;
            assert_eq!(incremental.entries.last().unwrap().count, count);
            let rebuilt = PathHistory::new(&game);
            assert_eq!(rebuilt.entries.last().unwrap().count, count);
            for depth in 1..12 {
                assert_eq!(rebuilt.context(depth), incremental.context(depth));
            }
            repeated += usize::from(count >= 3);
        }
        assert!(repeated > 0);
    }

    #[test]
    fn claims_need_three_occurrences_or_a_hundred_plies() {
        assert_eq!(history(&SHUFFLE).claim(), None);
        let twice = [SHUFFLE, SHUFFLE].concat();
        assert_eq!(
            history(&twice).claim(),
            Some(DrawClaim::ThreefoldRepetition)
        );
        assert_eq!(history(&twice[..7]).claim(), None);

        for (clock, expected) in [(99, None), (100, Some(DrawClaim::FiftyMoveRule))] {
            let fen = format!("4k3/8/8/8/8/8/8/R3K3 w - - {clock} 80");
            let game = Game::from_position(Position::from_fen(&fen).unwrap());
            assert_eq!(PathHistory::new(&game).claim(), expected);
        }
    }

    #[test]
    fn declared_moves_are_judged_like_played_ones() {
        let position = Position::from_fen("4k3/8/8/8/8/8/7P/R3K3 w - - 0 1").unwrap();
        let mut state = 11_u64;
        let mut claims = 0;
        for round in 0..400 {
            let mut position = position.clone();
            if round % 4 == 0 {
                let fen = "4k3/8/8/8/8/8/7P/R3K3 w - - 92 80";
                position = Position::from_fen(fen).unwrap();
            }
            let mut game = Game::from_position(position);
            for _ in 0..16 {
                let history = PathHistory::new(&game);
                let moves = game.position().legal_moves();
                let mut any = false;
                for &mv in &moves {
                    let mut next = game.position().clone();
                    let _ = next.make_move(mv).unwrap();
                    let expected = [DrawClaim::ThreefoldRepetition, DrawClaim::FiftyMoveRule]
                        .iter()
                        .any(|&claim| game.can_claim_draw_with(claim, mv));
                    let actual =
                        history.is_claimable_after(next.zobrist_hash(), next.halfmove_clock());
                    assert_eq!(actual, expected, "{game:?} {mv}");
                    any |= expected;
                }
                assert!(history.may_claim_with_a_move() || !any, "{game:?}");
                claims += u32::from(any);
                state = mix(state);
                game.play(moves[(state % 2) as usize % moves.len()])
                    .unwrap();
                if game.termination().is_some() {
                    break;
                }
            }
        }
        assert!(claims > 100, "{claims}");
    }

    #[test]
    fn irreversible_moves_clear_the_context() {
        let history = history(&["g1f3", "g8f6", "f3g1", "f6g8", "e2e4"]);
        assert_eq!(history.context(50), 0);
    }

    #[test]
    fn context_depends_on_reach_and_distance() {
        // One, two, and three reversible predecessors.
        for (moves, free) in [(1, 6), (2, 5), (3, 4)] {
            let history = history(&["b1c3", "b8c6", "g1f3"][..moves]);
            assert_eq!(history.context(free), 0, "{moves}");
            assert_ne!(history.context(free + 1), 0, "{moves}");
        }
    }

    #[test]
    fn repeated_positions_always_matter() {
        assert_ne!(history(&SHUFFLE).context(1), 0);
        // Still inside the reversible sequence one move later.
        let mut moves = SHUFFLE.to_vec();
        moves.push("b1c3");
        assert_ne!(history(&moves).context(1), 0);
        moves.push("e7e5");
        assert_eq!(history(&moves).context(1), 0);
    }

    #[test]
    fn context_ignores_order_but_not_content() {
        // Both lines pass through different intermediate positions.
        let a = history(&["b1c3", "b8c6", "g1f3", "g8f6"]);
        let b = history(&["g1f3", "g8f6", "b1c3", "b8c6"]);
        let hash = |history: &PathHistory| history.entries.last().unwrap().hash;
        assert_eq!(hash(&a), hash(&b));
        assert_eq!(a.context(4), b.context(4));
        assert_ne!(a.context(5), b.context(5));
    }

    #[test]
    fn the_clock_matters_only_near_the_limit() {
        let at = |clock| {
            let fen = format!("4k3/8/8/8/8/8/8/R3K3 w - - {clock} 80");
            PathHistory::new(&Game::from_position(Position::from_fen(&fen).unwrap()))
        };
        assert_eq!(at(90).context(9), 0);
        assert_ne!(at(90).context(10), 0);
        assert_ne!(at(90).context(10), at(91).context(10));
    }

    /// Lists, for every line of up to `depth` moves in a fixed order, whether
    /// it ends in a claimable position. Claimable positions are not searched
    /// further, exactly as in the search.
    fn claimable_lines(
        position: &mut Position,
        history: &mut PathHistory,
        depth: u32,
        lines: &mut Vec<bool>,
    ) {
        if depth == 0 {
            return;
        }
        for &mv in &position.legal_moves() {
            let undo = position.make_legal_move(mv);
            history.push(position.zobrist_hash(), position.halfmove_clock());
            let claimable = history.claim().is_some();
            lines.push(claimable);
            if !claimable {
                claimable_lines(position, history, depth - 1, lines);
            }
            history.pop();
            position.unmake_move(mv, undo);
        }
    }

    /// A zero context promises that the history changes nothing. This checks
    /// the promise on complete trees, and that it is not given needlessly
    /// rarely.
    #[test]
    fn a_zero_context_means_that_history_is_irrelevant() {
        // Kings with two or three moves each, so that complete trees are small
        // and random play repeats constantly.
        let starts = [
            "k7/1p6/1P6/8/8/6p1/6P1/7K w - -",
            "k7/1p6/1P6/8/8/6p1/6P1/6K1 b - -",
        ];
        let mut state = 5_u64;
        let mut random = |bound: usize| {
            state = mix(state);
            (state % bound as u64) as usize
        };
        // By number of predecessors: the smallest depth where history mattered
        // although no predecessor had occurred twice.
        let mut earliest = [u32::MAX; 4];
        for round in 0..600 {
            let clock = [0, 0, 90, 94][round % 4];
            let fen = format!("{} {clock} 80", starts[round / 4 % 2]);
            let mut game = Game::from_position(Position::from_fen(&fen).unwrap());
            for _ in 0..random(9) {
                let moves = game.position().legal_moves();
                game.play(moves[random(moves.len())]).unwrap();
            }
            let mut position = game.position().clone();
            let mut history = PathHistory::new(&game);
            if history.claim().is_some() {
                continue;
            }
            let mut fields: Vec<_> = position.to_fen().split(' ').map(str::to_owned).collect();
            fields[4] = "0".to_owned();
            let unburdened = Position::from_fen(&fields.join(" ")).unwrap();
            let mut unburdened = PathHistory::new(&Game::from_position(unburdened));

            let predecessors = history.entries.len() - 1;
            let repeated = history.entries.iter().any(|entry| entry.count > 1);
            for depth in 1..=7 {
                let (mut actual, mut expected) = (Vec::new(), Vec::new());
                claimable_lines(&mut position, &mut history, depth, &mut actual);
                // The clock restarts at zero in this history but not in the
                // position, so it has to be replayed on a copy with clock zero.
                let mut copy = Position::from_fen(&fields.join(" ")).unwrap();
                claimable_lines(&mut copy, &mut unburdened, depth, &mut expected);
                if actual != expected {
                    assert_ne!(history.context(depth), 0, "{game:?} {depth}");
                    if clock == 0 && !repeated {
                        let earliest = &mut earliest[predecessors.min(3)];
                        *earliest = depth.min(*earliest);
                    }
                }
            }
        }
        assert_eq!(earliest, [u32::MAX, 7, 6, 5]);
    }
}
