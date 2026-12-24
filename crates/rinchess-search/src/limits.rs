//! Search limits, time management, and cancellation.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The largest search depth. Deeper requests are reduced to it.
pub const MAX_DEPTH: u32 = 128;

const _: () = assert!(
    MAX_DEPTH as usize + (crate::SearchConfig::MAX_QUIESCENCE_PLY as usize) < crate::MAX_PLY
);

/// When a search has to end.
///
/// Limits can be combined; the first one reached ends the search. Without any
/// limit, a search continues to [`MAX_DEPTH`] or until it is stopped through a
/// [`SearchControl`].
///
/// A search limited only by depth and nodes never consults a clock for its
/// decisions, so its result is reproducible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchLimits {
    /// The depth of the last iteration, or of the only one without iterative
    /// deepening. Zero is treated as one.
    pub depth: Option<u32>,
    /// The number of nodes to visit at most, ordinary and quiescence nodes
    /// together. The limit is exact: a search never visits more.
    pub nodes: Option<u64>,
    /// The time to use for this move.
    pub move_time: Option<Duration>,
    /// The state of the game clock, from which a budget is derived.
    pub clock: Option<Clock>,
    /// Time reserved for delays outside the engine. It is subtracted from both
    /// `move_time` and the remaining clock time.
    pub move_overhead: Duration,
}

/// The game clock of the side to move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Clock {
    /// The time left.
    pub remaining: Duration,
    /// The time added after each move.
    pub increment: Duration,
    /// The number of moves until more time is added, if known.
    pub moves_to_go: Option<u32>,
}

impl SearchLimits {
    /// Searches until stopped.
    pub fn infinite() -> Self {
        Self::default()
    }

    /// Searches to a fixed depth.
    pub fn depth(depth: u32) -> Self {
        Self {
            depth: Some(depth),
            ..Self::default()
        }
    }

    /// Visits a fixed number of nodes.
    pub fn nodes(nodes: u64) -> Self {
        Self {
            nodes: Some(nodes),
            ..Self::default()
        }
    }

    /// Searches for a fixed time.
    pub fn move_time(time: Duration) -> Self {
        Self {
            move_time: Some(time),
            ..Self::default()
        }
    }

    /// Manages time for a game clock.
    pub fn clock(clock: Clock) -> Self {
        Self {
            clock: Some(clock),
            ..Self::default()
        }
    }

    /// Returns the time to spend, or `None` if time is unlimited.
    pub(crate) fn time_budget(&self) -> Option<TimeBudget> {
        let fixed = self.move_time.map(|time| {
            let time = time.saturating_sub(self.move_overhead).max(MIN_TIME);
            TimeBudget {
                target: time,
                maximum: time,
            }
        });
        let managed = self
            .clock
            .map(|clock| TimeBudget::for_clock(clock, self.move_overhead));
        match (fixed, managed) {
            (Some(a), Some(b)) => Some(TimeBudget {
                target: a.target.min(b.target),
                maximum: a.maximum.min(b.maximum),
            }),
            (a, b) => a.or(b),
        }
    }
}

/// The time given to a search even if the clock has practically run out.
const MIN_TIME: Duration = Duration::from_millis(1);
/// The number of moves assumed to remain if the clock does not tell.
const ASSUMED_MOVES: u32 = 30;

/// The time for one move.
///
/// The strategy is deliberately simple:
///
/// ```text
/// available = remaining - overhead
/// target    = available / moves_to_go + 3/4 increment    (30 moves if unknown)
/// maximum   = min(3 target, 3/4 available)
/// target    = min(target, maximum)
/// ```
///
/// No new iteration starts after half of the target, because it would probably
/// not finish: each takes several times as long as the one before. A running
/// iteration is interrupted at the maximum. Both are at least one millisecond.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TimeBudget {
    pub(crate) target: Duration,
    pub(crate) maximum: Duration,
}

impl TimeBudget {
    fn for_clock(clock: Clock, overhead: Duration) -> Self {
        let available = clock.remaining.saturating_sub(overhead);
        let moves = clock.moves_to_go.unwrap_or(ASSUMED_MOVES).max(1);
        let target = (available / moves).saturating_add(clock.increment / 4 * 3);
        let maximum = target.saturating_mul(3).min(available / 4 * 3);
        Self {
            target: target.min(maximum).max(MIN_TIME),
            maximum: maximum.max(MIN_TIME),
        }
    }
}

/// A handle for stopping a search from another thread.
///
/// Clones refer to the same search. A stop request is permanent, so every
/// search needs a new control; that way a late request can never affect a
/// later search.
#[derive(Clone, Debug, Default)]
pub struct SearchControl {
    stopped: Arc<AtomicBool>,
}

impl SearchControl {
    /// Creates a control without a stop request.
    pub fn new() -> Self {
        Self::default()
    }

    /// Asks the search to end as soon as possible.
    pub fn stop(&self) {
        // Nothing else is synchronized through the flag.
        self.stopped.store(true, Ordering::Relaxed);
    }

    /// Returns whether a stop was requested.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }
}

/// Why a search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SearchTermination {
    /// The requested depth, or the greatest possible one, was completed.
    Depth,
    /// The node limit was reached.
    Nodes,
    /// The time was used up, or too little was left for another iteration.
    Time,
    /// A stop was requested.
    Stopped,
    /// With a game clock only: a mate was found that no deeper search can
    /// improve on.
    MateFound,
    /// The game was already over, so nothing was searched.
    GameOver,
}

/// Decides during a search whether to continue.
#[derive(Debug)]
pub(crate) struct Budget<'a> {
    node_limit: u64,
    deadline: Option<Instant>,
    control: &'a SearchControl,
}

/// The number of nodes between looking at the clock and the stop flag. A power
/// of two.
const CHECK_INTERVAL: u64 = 1024;

impl<'a> Budget<'a> {
    pub(crate) fn new(
        nodes: Option<u64>,
        deadline: Option<Instant>,
        control: &'a SearchControl,
    ) -> Self {
        Self {
            node_limit: nodes.unwrap_or(u64::MAX),
            deadline,
            control,
        }
    }

    /// Returns why no further node may be visited after `visited` nodes, or
    /// `None` if one may.
    #[inline]
    pub(crate) fn exhausted(&self, visited: u64) -> Option<SearchTermination> {
        if visited >= self.node_limit {
            return Some(SearchTermination::Nodes);
        }
        if visited.is_multiple_of(CHECK_INTERVAL) {
            return self.interrupted();
        }
        None
    }

    /// Checks the stop flag and the deadline.
    #[cold]
    pub(crate) fn interrupted(&self) -> Option<SearchTermination> {
        if self.control.is_stopped() {
            Some(SearchTermination::Stopped)
        } else if self
            .deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
        {
            Some(SearchTermination::Time)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    fn budget(remaining: u64, increment: u64, moves_to_go: Option<u32>) -> TimeBudget {
        let mut limits = SearchLimits::clock(Clock {
            remaining: ms(remaining),
            increment: ms(increment),
            moves_to_go,
        });
        limits.move_overhead = ms(10);
        limits.time_budget().unwrap()
    }

    #[test]
    fn unlimited_searches_have_no_time_budget() {
        assert_eq!(SearchLimits::infinite().time_budget(), None);
        assert_eq!(SearchLimits::depth(5).time_budget(), None);
        assert_eq!(SearchLimits::nodes(5).time_budget(), None);
    }

    #[test]
    fn budgets_follow_the_documented_formula() {
        let expected = |target, maximum| TimeBudget {
            target: ms(target),
            maximum: ms(maximum),
        };
        assert_eq!(budget(60_010, 0, None), expected(2_000, 6_000));
        assert_eq!(budget(60_010, 400, None), expected(2_300, 6_900));
        assert_eq!(budget(60_010, 0, Some(10)), expected(6_000, 18_000));
        assert_eq!(budget(1_010, 0, Some(1)), expected(750, 750));
    }

    #[test]
    fn budgets_never_exceed_the_clock() {
        for remaining in [0, 1, 5, 10, 11, 20, 100, 1_000, 1_000_000] {
            for increment in [0, 100, 10_000] {
                for moves_to_go in [None, Some(0), Some(1), Some(40)] {
                    let budget = budget(remaining, increment, moves_to_go);
                    let available = ms(remaining.saturating_sub(10)).max(MIN_TIME);
                    assert!(budget.target >= MIN_TIME && budget.target <= budget.maximum);
                    assert!(budget.maximum <= available, "{remaining} {budget:?}");
                }
            }
        }
    }

    #[test]
    fn move_time_is_reduced_by_the_overhead() {
        let mut limits = SearchLimits::move_time(ms(50));
        limits.move_overhead = ms(20);
        assert_eq!(limits.time_budget().unwrap().maximum, ms(30));
        limits.move_overhead = ms(80);
        assert_eq!(limits.time_budget().unwrap().maximum, MIN_TIME);
    }

    #[test]
    fn the_node_limit_is_exact() {
        let control = SearchControl::new();
        let budget = Budget::new(Some(3), None, &control);
        assert_eq!(budget.exhausted(2), None);
        assert_eq!(budget.exhausted(3), Some(SearchTermination::Nodes));
    }

    #[test]
    fn stop_requests_reach_all_clones() {
        let control = SearchControl::new();
        let budget = Budget::new(None, None, &control);
        assert_eq!(budget.interrupted(), None);
        control.clone().stop();
        assert_eq!(budget.interrupted(), Some(SearchTermination::Stopped));
    }
}
