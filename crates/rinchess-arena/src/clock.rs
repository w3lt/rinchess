//! Chess clocks and the rules for charging time.

use crate::agent::{Budget, ClockState, MoveLimits};
use crate::config::{LimitConfig, ProcessConfig, TimingConfig};
use rinchess_core::Color;
use std::time::Duration;

/// The budgets of both players during one game.
///
/// The controller measures each decision with a monotonic clock from just
/// before the agent is asked until just after it has answered. For UCI engines
/// this includes sending the position and receiving the answer, but never
/// starting the process or preparing the game. The configured communication
/// overhead is deducted, and the rest is charged:
///
/// - With a game clock, the move is too late if the charge exceeds the
///   remaining time by more than the margin. Otherwise the charge is
///   subtracted, but not below zero, and after a valid move the increment is
///   added.
/// - With a fixed time per move, it is too late if the charge exceeds that time
///   by more than the margin.
/// - Depth and node budgets have no time limit apart from the watchdog.
#[derive(Clone, Debug)]
pub struct GameClock {
    limits: [LimitConfig; 2],
    remaining: [Option<Duration>; 2],
    timing: TimingConfig,
    process: ProcessConfig,
}

impl GameClock {
    /// Creates the clock for a new game from the budgets of White and Black.
    pub fn new(limits: [LimitConfig; 2], timing: TimingConfig, process: ProcessConfig) -> Self {
        let remaining = limits.map(|limits| match limits {
            LimitConfig::Clock {
                initial_time_ms, ..
            } => Some(Duration::from_millis(initial_time_ms)),
            _ => None,
        });
        Self {
            limits,
            remaining,
            timing,
            process,
        }
    }

    /// Returns the time a player has left, or `None` without a game clock.
    pub fn remaining(&self, color: Color) -> Option<Duration> {
        self.remaining[color.index()]
    }

    fn state(&self, color: Color) -> Option<ClockState> {
        match self.limits[color.index()] {
            LimitConfig::Clock { increment_ms, .. } => Some(ClockState {
                remaining: self.remaining(color)?,
                increment: Duration::from_millis(increment_ms),
            }),
            _ => None,
        }
    }

    /// Returns the time a move may take, or `None` if it is not limited.
    fn allowed(&self, color: Color) -> Option<Duration> {
        match self.limits[color.index()] {
            LimitConfig::Movetime { movetime_ms } => Some(Duration::from_millis(movetime_ms)),
            _ => self.remaining(color),
        }
    }

    /// Returns the constraints for the next move of a player.
    pub fn move_limits(&self, color: Color) -> MoveLimits {
        let budget = match self.limits[color.index()] {
            LimitConfig::Depth { depth } => Budget::Depth(depth),
            LimitConfig::Nodes { nodes } => Budget::Nodes(nodes),
            LimitConfig::Movetime { movetime_ms } => {
                Budget::Movetime(Duration::from_millis(movetime_ms))
            }
            LimitConfig::Clock { .. } => Budget::Clock {
                own: self
                    .state(color)
                    .expect("a player with a clock has a state"),
                opponent: self.state(!color),
            },
        };
        let watchdog = match self.allowed(color) {
            Some(allowed) => {
                allowed
                    + Duration::from_millis(
                        self.timing.margin_ms
                            + self.timing.communication_overhead_ms
                            + self.process.watchdog_grace_ms,
                    )
            }
            None => Duration::from_millis(self.process.search_timeout_ms),
        };
        MoveLimits { budget, watchdog }
    }

    fn charge(&self, elapsed: Duration) -> Duration {
        elapsed.saturating_sub(Duration::from_millis(self.timing.communication_overhead_ms))
    }

    /// Returns whether a decision that took `elapsed` came too late.
    pub fn is_late(&self, color: Color, elapsed: Duration) -> bool {
        let margin = Duration::from_millis(self.timing.margin_ms);
        self.allowed(color)
            .is_some_and(|allowed| self.charge(elapsed) > allowed + margin)
    }

    /// Charges a decision. `completed` tells whether a valid move was made,
    /// which earns the increment.
    pub fn charge_move(&mut self, color: Color, elapsed: Duration, completed: bool) {
        let charge = self.charge(elapsed);
        let increment = self
            .state(color)
            .map_or(Duration::ZERO, |state| state.increment);
        if let Some(remaining) = &mut self.remaining[color.index()] {
            *remaining = remaining.saturating_sub(charge);
            if completed {
                *remaining += increment;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLOCK: LimitConfig = LimitConfig::Clock {
        initial_time_ms: 1_000,
        increment_ms: 100,
    };

    const fn ms(millis: u64) -> Duration {
        Duration::from_millis(millis)
    }

    fn clock(white: LimitConfig, black: LimitConfig) -> GameClock {
        let timing = TimingConfig {
            communication_overhead_ms: 5,
            margin_ms: 20,
            native_move_overhead_ms: 0,
        };
        GameClock::new([white, black], timing, ProcessConfig::default())
    }

    #[test]
    fn players_are_charged_independently() {
        let mut clock = clock(CLOCK, CLOCK);
        clock.charge_move(Color::White, ms(305), true);
        assert_eq!(clock.remaining(Color::White), Some(ms(800)));
        assert_eq!(clock.remaining(Color::Black), Some(ms(1_000)));
    }

    #[test]
    fn increments_require_a_completed_move() {
        let mut clock = clock(CLOCK, CLOCK);
        clock.charge_move(Color::Black, ms(205), false);
        assert_eq!(clock.remaining(Color::Black), Some(ms(800)));
    }

    #[test]
    fn the_flag_falls_after_overhead_and_margin() {
        let mut clock = clock(CLOCK, LimitConfig::Movetime { movetime_ms: 50 });
        assert!(!clock.is_late(Color::White, ms(1_025)));
        assert!(clock.is_late(Color::White, ms(1_026)));
        assert!(!clock.is_late(Color::Black, ms(75)));
        assert!(clock.is_late(Color::Black, ms(76)));
        clock.charge_move(Color::White, ms(1_025), true);
        assert_eq!(
            clock.remaining(Color::White),
            Some(ms(100)),
            "never below zero"
        );
    }

    #[test]
    fn untimed_budgets_are_only_watched() {
        let clock = clock(
            LimitConfig::Nodes { nodes: 5 },
            LimitConfig::Depth { depth: 3 },
        );
        assert!(!clock.is_late(Color::White, ms(1_000_000)));
        let limits = clock.move_limits(Color::White);
        assert_eq!(
            limits,
            MoveLimits {
                budget: Budget::Nodes(5),
                watchdog: ms(600_000)
            }
        );
    }

    #[test]
    fn the_watchdog_is_later_than_the_flag() {
        let clock = clock(CLOCK, LimitConfig::Depth { depth: 3 });
        let limits = clock.move_limits(Color::White);
        assert_eq!(limits.watchdog, ms(1_000 + 25 + 2_000));
        let own = ClockState {
            remaining: ms(1_000),
            increment: ms(100),
        };
        assert_eq!(
            limits.budget,
            Budget::Clock {
                own,
                opponent: None
            }
        );
    }
}
