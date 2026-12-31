//! The module and what it contains.

mod arrays;
mod dataset;
mod environment;
mod errors;
mod game;
mod pool;
mod random;
mod records;
mod relations;
mod rules;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rinchess_rl::dataset::{Source, Split};
use rinchess_rl::encode::{CONTEXT_FIELDS, CONTRACT_VERSION, NO_SQUARE};
use rinchess_rl::episode::EndReason;
use rinchess_rl::relations::{GEOMETRY_FIELDS, NOT_ALIGNED};
use rinchess_rl::vector::NO_ACTION;

/// The native part of `rinchess_rl`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<environment::VectorEnv>()?;
    module.add_class::<dataset::Dataset>()?;
    module.add_class::<game::Game>()?;
    module.add_class::<random::Rng>()?;
    module.add_function(wrap_pyfunction!(game::describe_moves, module)?)?;
    module.add_function(wrap_pyfunction!(records::check_records, module)?)?;
    module.add_function(wrap_pyfunction!(records::record_rows, module)?)?;
    module.add_function(wrap_pyfunction!(records::playout, module)?)?;
    module.add_function(wrap_pyfunction!(records::decisions, module)?)?;
    module.add_function(wrap_pyfunction!(records::replacements, module)?)?;
    module.add_function(wrap_pyfunction!(records::continuation, module)?)?;
    module.add_function(wrap_pyfunction!(records::start_fen, module)?)?;
    module.add_function(wrap_pyfunction!(relations::geometry, module)?)?;
    module.add_function(wrap_pyfunction!(relations::relation_features, module)?)?;
    module.add("BatchError", py.get_type::<errors::BatchError>())?;
    module.add("DatasetError", py.get_type::<errors::DatasetError>())?;
    module.add("CONTRACT_VERSION", CONTRACT_VERSION)?;
    module.add("CONTEXT_FIELDS", CONTEXT_FIELDS.to_vec())?;
    module.add("GEOMETRY_FIELDS", GEOMETRY_FIELDS.to_vec())?;
    module.add("NO_ACTION", NO_ACTION)?;
    module.add("NO_SQUARE", NO_SQUARE)?;
    module.add("NOT_ALIGNED", NOT_ALIGNED)?;
    let reasons = PyDict::new(py);
    for reason in EndReason::ALL {
        reasons.set_item(reason as u8, reason.to_string())?;
    }
    module.add("END_REASONS", reasons)?;
    module.add("SOURCES", Source::ALL.map(Source::as_str).to_vec())?;
    module.add("SPLITS", Split::ALL.map(Split::as_str).to_vec())?;
    // A slow extension should not pass for a fast one in measurements.
    module.add("IS_RELEASE_BUILD", !cfg!(debug_assertions))?;
    Ok(())
}
