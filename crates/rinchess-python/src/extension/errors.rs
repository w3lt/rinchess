//! The exceptions of the module.

use pyo3::create_exception;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rinchess_rl::vector;

create_exception!(
    _native,
    BatchError,
    PyValueError,
    "A batch was rejected and nothing has changed."
);
create_exception!(
    _native,
    DatasetError,
    PyValueError,
    "A dataset is damaged or cannot provide what was asked."
);

pub(super) fn batch_error(error: vector::BatchError) -> PyErr {
    BatchError::new_err(error.to_string())
}

pub(super) fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}
