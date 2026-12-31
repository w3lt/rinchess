//! Features of pairs of squares.

use super::errors::value_error;
use super::pool::pool;
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rinchess_rl::relations::{self, GEOMETRY_FIELDS};

/// The static features of all ordered pairs of squares.
#[pyfunction]
pub(super) fn geometry(py: Python<'_>) -> PyResult<Bound<'_, PyArray3<i8>>> {
    let values: Vec<i8> = relations::geometry().concat();
    let array = Array3::from_shape_vec((GEOMETRY_FIELDS.len(), 64, 64), values);
    Ok(array.map_err(value_error)?.into_pyarray(py))
}

pub(super) type RelationArrays<'py> = (Bound<'py, PyArray3<bool>>, Bound<'py, PyArray3<u8>>);

/// Computes attacks and the pieces between squares from piece codes.
#[pyfunction]
pub(super) fn relation_features<'py>(
    py: Python<'py>,
    pieces: PyReadonlyArray2<'py, u8>,
    workers: usize,
) -> PyResult<RelationArrays<'py>> {
    let &[boards, 64] = pieces.shape() else {
        return Err(value_error("pieces must have the shape [B, 64]"));
    };
    let pool = pool(workers)?;
    let pieces: Vec<u8> = pieces.as_array().iter().copied().collect();
    let result = py.detach(|| pool.install(|| relations::relations(&pieces)));
    let result = result.map_err(value_error)?;
    let shape = (boards, 64, 64);
    let attacks = Array3::from_shape_vec(shape, result.attacks).map_err(value_error)?;
    let between = Array3::from_shape_vec(shape, result.between).map_err(value_error)?;
    Ok((attacks.into_pyarray(py), between.into_pyarray(py)))
}
