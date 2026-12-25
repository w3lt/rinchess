//! What a tournament will need, estimated before it starts.

use crate::config::{Analysis, ExperimentConfig, LimitConfig};
use crate::environment::logical_cores;
use crate::schedule::{Schedule, pairings};
use std::fmt;
use std::time::Duration;

/// The game length assumed for estimates, in plies played by the engines.
pub const ASSUMED_PLIES: u32 = 120;

/// The expected needs of a tournament.
#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    /// The number of games.
    pub games: usize,
    /// Games played at the same time.
    pub workers: usize,
    /// Threads that search at the same time. Only one engine per game thinks,
    /// since there is no pondering. Unknown thread counts are taken as one.
    pub threads: u64,
    /// Whether a UCI engine did not say how many threads it uses.
    pub has_unknown_threads: bool,
    /// The cores available.
    pub cores: usize,
    /// All transposition tables that exist at the same time, in MiB.
    pub hash_mib: u64,
    /// Whether a UCI engine has no `Hash` setting.
    pub has_unknown_hash: bool,
    /// The duration if every move uses its time budget and games have
    /// [`ASSUMED_PLIES`]. `None` if a budget is not a time.
    pub duration: Option<Duration>,
    /// The size of the stored results in bytes under the same assumption.
    pub storage_bytes: u64,
}

impl Estimate {
    /// Estimates the needs of an experiment with a number of workers.
    pub fn new(config: &ExperimentConfig, schedule: &Schedule, workers: usize) -> Self {
        let games = schedule.games.len();
        let engines = &config.engines;
        let hash_mib = pairings(config)
            .into_iter()
            .map(|(a, b)| engines[a].hash_mib().unwrap_or(0) + engines[b].hash_mib().unwrap_or(0))
            .max()
            .unwrap_or(0)
            * workers as u64;
        let threads = engines
            .iter()
            .filter_map(|e| e.threads())
            .max()
            .unwrap_or(1)
            .max(1);
        // The time both players may use in one game.
        let game_ms = |limits: LimitConfig| match limits {
            LimitConfig::Movetime { movetime_ms } => Some(movetime_ms * u64::from(ASSUMED_PLIES)),
            LimitConfig::Clock {
                initial_time_ms,
                increment_ms,
            } => Some(2 * initial_time_ms + increment_ms * u64::from(ASSUMED_PLIES)),
            LimitConfig::Depth { .. } | LimitConfig::Nodes { .. } => None,
        };
        let longest = engines
            .iter()
            .map(|engine| game_ms(config.limits_of(engine)))
            .collect::<Option<Vec<_>>>()
            .and_then(|times| times.into_iter().max());
        let duration = longest.map(|millis| {
            Duration::from_millis(millis.saturating_mul(games.div_ceil(workers) as u64))
        });
        // Measured with native engines.
        let bytes_per_ply = match config.recording.analysis {
            Analysis::Off => 13,
            Analysis::Compact => 220,
            Analysis::Full => 270,
        };
        Self {
            games,
            workers,
            threads: threads * workers as u64,
            has_unknown_threads: engines.iter().any(|engine| engine.threads().is_none()),
            cores: logical_cores(),
            hash_mib,
            has_unknown_hash: engines.iter().any(|engine| engine.hash_mib().is_none()),
            duration,
            storage_bytes: games as u64 * (1_200 + bytes_per_ply * u64::from(ASSUMED_PLIES)),
        }
    }

    /// Returns whether more threads would search than there are cores.
    pub fn is_oversubscribed(&self) -> bool {
        self.threads > self.cores as u64
    }
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let unknown = |is_unknown| if is_unknown { " or more" } else { "" };
        writeln!(f, "Games:    {} on {} worker(s)", self.games, self.workers)?;
        writeln!(
            f,
            "Threads:  {}{} searching, of {} logical cores",
            self.threads,
            unknown(self.has_unknown_threads),
            self.cores
        )?;
        writeln!(
            f,
            "Memory:   {} MiB{} for transposition tables, plus the engines themselves",
            self.hash_mib,
            unknown(self.has_unknown_hash)
        )?;
        writeln!(
            f,
            "Storage:  about {:.1} MiB, assuming {ASSUMED_PLIES} plies per game",
            self.storage_bytes as f64 / f64::from(1 << 20)
        )?;
        match self.duration {
            Some(duration) => write!(
                f,
                "Duration: up to about {}, assuming {ASSUMED_PLIES} plies per game",
                clock_time(duration)
            ),
            None => write!(f, "Duration: unknown until some games are played"),
        }
    }
}

/// Formats a duration as hours, minutes, and seconds.
pub fn clock_time(duration: Duration) -> String {
    let seconds = duration.as_secs();
    format!(
        "{:02}:{:02}:{:02}",
        seconds / 3_600,
        seconds / 60 % 60,
        seconds % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Experiment;
    use std::path::Path;

    fn estimate(limits: &str, workers: usize) -> Estimate {
        let text = format!(
            "schema_version = 1\nname = \"t\"\nseed = 1\n[tournament]\nformat = \"round-robin\"\n\
             pairs = 1\n[limits]\n{limits}\n\
             [[engines]]\nname = \"A\"\ntype = \"native\"\nhash_mib = 64\n\
             [[engines]]\nname = \"B\"\ntype = \"native\"\npreset = \"alpha-beta\"\n\
             limits = {{ type = \"depth\", depth = 2 }}\n\
             [[engines]]\nname = \"C\"\ntype = \"random\"\n"
        );
        let text = if limits.contains("movetime") {
            text.replace("limits = {", "#")
        } else {
            text
        };
        let text = if limits.contains("movetime") {
            text.replace("alpha-beta", "full")
        } else {
            text
        };
        let experiment = Experiment::parse(&text, Path::new("/")).unwrap();
        let schedule = Schedule::new(&experiment.config, &experiment.suite);
        Estimate::new(&experiment.config, &schedule, workers)
    }

    #[test]
    fn memory_counts_one_pairing_per_worker() {
        // The second engine has no table, so its size does not matter.
        assert_eq!(estimate("type = \"nodes\"\nnodes = 5", 3).hash_mib, 3 * 64);
        assert_eq!(
            estimate("type = \"movetime\"\nmovetime_ms = 5", 2).hash_mib,
            2 * (64 + 16)
        );
    }

    #[test]
    fn duration_is_only_estimated_for_timed_budgets() {
        assert_eq!(estimate("type = \"nodes\"\nnodes = 5", 1).duration, None);
        let timed = estimate("type = \"movetime\"\nmovetime_ms = 100", 4);
        assert_eq!(timed.duration, Some(Duration::from_millis(2 * 120 * 100)));
        assert_eq!(clock_time(Duration::from_secs(3_661)), "01:01:01");
    }
}
