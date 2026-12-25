//! Records the source revision and compiler, so that an executable copied to
//! another machine still knows what it was built from.

use std::path::Path;
use std::process::Command;

fn main() {
    // Cargo reruns the script when one of these changes, and always if one is
    // missing, so only existing paths are listed.
    for path in [
        "../../.git/logs/HEAD",
        "../../.git/index",
        "../../Cargo.lock",
        "../",
    ] {
        if Path::new(path).exists() {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_owned());
    let commit = output("git", &["rev-parse", "HEAD"]);
    let dirty =
        output("git", &["status", "--porcelain"]).map(|text| (!text.is_empty()).to_string());
    for (key, value) in [
        ("ARENA_RUSTC_VERSION", output(&rustc, &["--version"])),
        ("ARENA_GIT_COMMIT", commit),
        ("ARENA_GIT_DIRTY", dirty),
        ("ARENA_PROFILE", std::env::var("PROFILE").ok()),
    ] {
        println!(
            "cargo:rustc-env={key}={}",
            value.unwrap_or_else(|| "unknown".to_owned())
        );
    }
}

fn output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_owned())
}
