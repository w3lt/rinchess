//! Threads for functions that belong to no environment.

use super::errors::value_error;
use pyo3::prelude::*;
use std::sync::{Arc, Mutex, PoisonError};

/// How many pools are kept for later calls.
const MAX_POOLS: usize = 4;

/// Returns a pool with a number of threads. The latest ones are kept, because
/// starting threads takes as long as the work. A process that tries many numbers
/// must not collect threads until the system refuses more. A pool that is
/// dropped here still finishes the calls that use it.
pub(super) fn pool(workers: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    /// Latest first.
    static POOLS: Mutex<Vec<Arc<rayon::ThreadPool>>> = Mutex::new(Vec::new());
    if !(1..=256).contains(&workers) {
        return Err(value_error("workers must be between 1 and 256"));
    }
    let mut pools = POOLS.lock().unwrap_or_else(PoisonError::into_inner);
    let known = pools
        .iter()
        .position(|pool| pool.current_num_threads() == workers);
    let pool = if let Some(index) = known {
        pools.remove(index)
    } else {
        pools.truncate(MAX_POOLS - 1);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build();
        Arc::new(pool.map_err(value_error)?)
    };
    pools.insert(0, Arc::clone(&pool));
    Ok(pool)
}
