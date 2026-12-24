//! Information about the machine and the source code.

use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

/// Everything about the environment that a result may depend on. Nothing
/// identifies the user or the host.
#[derive(Clone, Debug)]
pub(crate) struct Metadata {
    pub(crate) entries: Vec<(&'static str, String)>,
}

impl Metadata {
    pub(crate) fn collect() -> Self {
        let unknown = || "unknown".to_owned();
        let seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |time| time.as_secs());
        let revision = output("git", &["rev-parse", "HEAD"]);
        let dirty = output("git", &["status", "--porcelain"]).map(|status| !status.is_empty());
        let threads = std::thread::available_parallelism().map_or(0, usize::from);
        Self {
            entries: vec![
                ("engine_version", env!("CARGO_PKG_VERSION").to_owned()),
                ("git_revision", revision.unwrap_or_else(unknown)),
                (
                    "git_dirty",
                    dirty.map_or_else(unknown, |dirty| dirty.to_string()),
                ),
                (
                    "build",
                    if cfg!(debug_assertions) {
                        "debug".to_owned()
                    } else {
                        "release".to_owned()
                    },
                ),
                // The compiler now on the path, normally the one that was used.
                (
                    "rustc",
                    output("rustc", &["--version"]).unwrap_or_else(unknown),
                ),
                ("os", std::env::consts::OS.to_owned()),
                ("arch", std::env::consts::ARCH.to_owned()),
                ("cpu", cpu().unwrap_or_else(unknown)),
                ("hardware_threads", threads.to_string()),
                ("unix_time", seconds.to_string()),
            ],
        }
    }

    pub(crate) fn get(&self, key: &str) -> &str {
        self.entries
            .iter()
            .find(|(name, _)| *name == key)
            .map_or("unknown", |(_, value)| value)
    }
}

/// Runs a program and returns its trimmed output, or `None` if it fails.
fn output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_owned())
}

fn cpu() -> Option<String> {
    if cfg!(target_os = "macos") {
        return output("sysctl", &["-n", "machdep.cpu.brand_string"]);
    }
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info
        .lines()
        .find(|line| line.starts_with("model name") || line.starts_with("CPU part"))?;
    Some(line.split_once(':')?.1.trim().to_owned())
}
