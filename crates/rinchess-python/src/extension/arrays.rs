//! Results as dictionaries of NumPy arrays, which own their memory.

use super::errors::value_error;
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{Element, IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rinchess_rl::encode::CONTEXT_SIZE;
use rinchess_rl::vector::{ObservationBatch, StepBatch};

/// Copies an argument, which another thread may change meanwhile.
pub(super) fn flat<T: Element + Copy>(array: &PyReadonlyArray1<'_, T>) -> Vec<T> {
    array.as_array().iter().copied().collect()
}

pub(super) fn array1<'py, T: Element>(
    dict: &Bound<'py, PyDict>,
    name: &str,
    values: Vec<T>,
) -> PyResult<()> {
    dict.set_item(name, Array1::from_vec(values).into_pyarray(dict.py()))
}

pub(super) fn array2<T: Element>(
    dict: &Bound<'_, PyDict>,
    name: &str,
    shape: (usize, usize),
    values: Vec<T>,
) -> PyResult<()> {
    let array = Array2::from_shape_vec(shape, values).map_err(value_error)?;
    dict.set_item(name, array.into_pyarray(dict.py()))
}

pub(super) fn observation<'py>(
    py: Python<'py>,
    batch: ObservationBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let ObservationBatch {
        slots,
        history,
        actions,
        ..
    } = batch;
    let dict = PyDict::new(py);
    array2(&dict, "pieces", (slots, 64), batch.pieces)?;
    let boards = Array3::from_shape_vec((slots, history, 64), batch.history_pieces);
    let boards = boards.map_err(value_error)?;
    dict.set_item("history_pieces", boards.into_pyarray(py))?;
    array2(
        &dict,
        "history_valid",
        (slots, history),
        batch.history_valid,
    )?;
    array2(&dict, "context", (slots, CONTEXT_SIZE), batch.context)?;
    let shape = (slots, actions);
    array2(&dict, "from_square", shape, batch.from_square)?;
    array2(&dict, "to_square", shape, batch.to_square)?;
    array2(&dict, "promotion", shape, batch.promotion)?;
    array2(&dict, "action_kind", shape, batch.action_kind)?;
    array2(&dict, "claim_rule", shape, batch.claim_rule)?;
    array2(&dict, "legal_mask", shape, batch.legal_mask)?;
    array1(&dict, "action_count", batch.action_count)?;
    array1(&dict, "generation", batch.generation)?;
    Ok(dict)
}

pub(super) fn transition(py: Python<'_>, batch: StepBatch) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    array1(&dict, "stepped", batch.stepped)?;
    array1(&dict, "actor", batch.actor)?;
    array1(&dict, "reward", batch.reward)?;
    array1(&dict, "terminated", batch.terminated)?;
    array1(&dict, "truncated", batch.truncated)?;
    array1(&dict, "reason", batch.reason)?;
    Ok(dict)
}
