//! Datasets of episode starts.

use super::errors::{DatasetError, value_error};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rinchess_core::Position;
use rinchess_rl::dataset::{self, Source, Split};
use std::path::PathBuf;
use std::sync::Arc;

pub(super) fn parse_split(name: &str) -> PyResult<Split> {
    let found = Split::ALL.into_iter().find(|split| split.as_str() == name);
    found.ok_or_else(|| value_error(format!("unknown split {name:?}")))
}

pub(super) fn parse_source(name: &str) -> PyResult<Source> {
    let found = Source::ALL
        .into_iter()
        .find(|source| source.as_str() == name);
    found.ok_or_else(|| value_error(format!("unknown source {name:?}")))
}

/// A verified dataset in memory.
#[pyclass(module = "rinchess_rl._native", frozen)]
pub(super) struct Dataset(pub(super) Arc<dataset::Dataset>, String);

#[pymethods]
impl Dataset {
    #[new]
    fn new(py: Python<'_>, directory: PathBuf) -> PyResult<Self> {
        let result = py.detach(|| dataset::Dataset::open(&directory));
        let (dataset, manifest) =
            result.map_err(|error| DatasetError::new_err(error.to_string()))?;
        let manifest = serde_json::to_string(&manifest).map_err(value_error)?;
        Ok(Self(Arc::new(dataset), manifest))
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// The manifest as JSON.
    fn manifest(&self) -> &str {
        &self.1
    }

    /// The approximate memory in bytes.
    fn memory(&self) -> usize {
        self.0.memory()
    }

    /// The position, or `None` for the initial one, and the moves to a start.
    fn start(&self, index: usize) -> PyResult<(Option<String>, String)> {
        self.check(index)?;
        let start = self.0.start(index);
        let moves: Vec<String> = start.moves.iter().map(ToString::to_string).collect();
        let is_standard = start.position == Position::startpos();
        let fen = (!is_standard).then(|| start.position.to_fen());
        Ok((fen, moves.join(" ")))
    }

    fn info<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyDict>> {
        self.check(index)?;
        let info = self.0.info(index);
        let dict = PyDict::new(py);
        dict.set_item("id", info.id)?;
        dict.set_item("trajectory", info.trajectory)?;
        dict.set_item("ply", info.ply)?;
        dict.set_item("source", info.source.as_str())?;
        dict.set_item("split", info.split.as_str())?;
        dict.set_item("group", info.group)?;
        dict.set_item("category", info.category)?;
        dict.set_item("generator", info.generator)?;
        dict.set_item("evaluation_overlap", info.evaluation_overlap)?;
        Ok(dict)
    }

    /// The starts of a source in a split.
    fn stratum<'py>(
        &self,
        py: Python<'py>,
        source: &str,
        split: &str,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let starts = self.0.stratum(parse_source(source)?, parse_split(split)?);
        let starts: Vec<i64> = starts.iter().map(|&index| i64::from(index)).collect();
        Ok(starts.into_pyarray(py))
    }

    fn sample<'py>(
        &self,
        py: Python<'py>,
        seed: u64,
        first: u64,
        count: usize,
        split: &str,
        weights: [f64; 4],
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let split = parse_split(split)?;
        let sampled = py.detach(|| self.0.sample(seed, first, count, split, weights));
        let sampled = sampled.map_err(|error| DatasetError::new_err(error.to_string()))?;
        let sampled: Vec<i64> = sampled.into_iter().map(i64::from).collect();
        Ok(sampled.into_pyarray(py))
    }
}

impl Dataset {
    fn check(&self, index: usize) -> PyResult<()> {
        if index < self.0.len() {
            Ok(())
        } else {
            Err(PyIndexError::new_err(format!("there is no start {index}")))
        }
    }
}
