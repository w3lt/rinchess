//! Links a part of Clang that ONNX Runtime needs on a Mac.
//!
//! Its CoreML code asks for the version of the system. The function for that also
//! exists in the standard library of Rust, but link-time optimization removes it, and
//! then a release build fails with an undefined `___isPlatformVersionAtLeast`.

use std::env;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    let is_needed = env::var_os("CARGO_FEATURE_RUNTIME").is_some()
        && env::var("CARGO_CFG_TARGET_OS").is_ok_and(|system| system == "macos");
    if !is_needed {
        return;
    }
    let output = Command::new("clang").arg("--print-resource-dir").output();
    let found = output
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok());
    let directory = Path::new(found.as_deref().unwrap_or_default().trim()).join("lib/darwin");
    if directory.join("libclang_rt.osx.a").is_file() {
        println!("cargo::rustc-link-search=native={}", directory.display());
        println!("cargo::rustc-link-lib=static=clang_rt.osx");
    } else {
        println!("cargo::warning=clang has no libclang_rt.osx.a, so a release build may not link");
    }
}
