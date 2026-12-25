//! Where and when an experiment runs. Nothing here identifies a person or a
//! host.

use serde::{Deserialize, Serialize};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// The machine and the software an experiment runs on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Environment {
    /// The version of this crate.
    pub arena_version: String,
    /// The Git commit the arena was built from.
    pub git_commit: String,
    /// Whether there were uncommitted changes when it was built.
    pub git_dirty: String,
    /// The compiler that built it.
    pub rustc: String,
    /// `debug` or `release`.
    pub profile: String,
    /// The operating system.
    pub os: String,
    /// The processor architecture.
    pub arch: String,
    /// The processor model, if known.
    pub cpu: Option<String>,
    /// The number of logical cores available to the process.
    pub logical_cores: usize,
}

impl Environment {
    /// Describes the current process.
    pub fn collect() -> Self {
        Self {
            arena_version: env!("CARGO_PKG_VERSION").to_owned(),
            git_commit: env!("ARENA_GIT_COMMIT").to_owned(),
            git_dirty: env!("ARENA_GIT_DIRTY").to_owned(),
            rustc: env!("ARENA_RUSTC_VERSION").to_owned(),
            profile: env!("ARENA_PROFILE").to_owned(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu: cpu(),
            logical_cores: logical_cores(),
        }
    }
}

/// Returns the number of logical cores available to the process, at least one.
pub fn logical_cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

fn cpu() -> Option<String> {
    if cfg!(target_os = "macos") {
        let output = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()?;
        let name = String::from_utf8(output.stdout).ok()?.trim().to_owned();
        return (!name.is_empty()).then_some(name);
    }
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info
        .lines()
        .find(|line| line.starts_with("model name") || line.starts_with("CPU part"))?;
    Some(line.split_once(':')?.1.trim().to_owned())
}

/// Returns the current time in UTC, for example `2026-01-31T23:59:59Z`.
pub fn utc_now() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    format_utc(seconds)
}

/// Formats seconds since 1970 as a date and time in UTC.
fn format_utc(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // Howard Hinnant's algorithm: years begin in March, so that the leap day is
    // the last of its year. Day 0 is then 1 March of the year 0.
    let days = days + 719_468;
    let era = days / 146_097;
    let day_of_era = days % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = era * 400 + year_of_era + u64::from(month <= 2);
    let (hour, minute, second) = (rest / 3_600, rest / 60 % 60, rest % 60);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_correct() {
        // Compared with `date -u`.
        for (seconds, text) in [
            (0, "1970-01-01T00:00:00Z"),
            (951_782_399, "2000-02-28T23:59:59Z"),
            (951_782_400, "2000-02-29T00:00:00Z"),
            (1_709_251_199, "2024-02-29T23:59:59Z"),
            (4_107_542_400, "2100-03-01T00:00:00Z"),
        ] {
            assert_eq!(format_utc(seconds), text);
        }
    }
}
