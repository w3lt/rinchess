//! Passes the linker arguments of extension modules, which macOS needs.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "extension")]
    pyo3_build_config::add_extension_module_link_args();
}
