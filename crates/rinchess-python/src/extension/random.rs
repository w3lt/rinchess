//! Seeded random numbers.

use super::errors::value_error;
use pyo3::prelude::*;

/// The generator of all seeded decisions, see `rinchess_rl::rng`.
#[pyclass(module = "rinchess_rl._native")]
pub(super) struct Rng(pub(super) rinchess_rl::rng::Rng);

#[pymethods]
impl Rng {
    /// Creates a generator for one purpose.
    #[new]
    fn new(seed: u64, stream: &str) -> Self {
        Self(rinchess_rl::rng::Rng::for_stream(seed, stream))
    }

    /// Continues a sequence from the number in `state`.
    #[staticmethod]
    fn from_state(state: u64) -> Self {
        Self(rinchess_rl::rng::Rng::new(state))
    }

    #[getter]
    fn state(&self) -> u64 {
        self.0.state()
    }

    /// Returns a uniform index below `bound`.
    fn below(&mut self, bound: usize) -> PyResult<usize> {
        if bound == 0 {
            return Err(value_error("an empty range has no elements"));
        }
        Ok(self.0.below(bound))
    }

    /// Returns a uniform number in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        self.0.unit()
    }
}
