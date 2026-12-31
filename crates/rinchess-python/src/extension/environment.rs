//! The batched environment.

use super::arrays::{flat, observation, transition};
use super::dataset::Dataset;
use super::errors::batch_error;
use super::rules::{parse_perspective, parse_policy};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rinchess_rl::episode::{EndReason, EpisodeRules, EpisodeStart, Status};
use rinchess_rl::vector::{self, VectorConfig};
use std::sync::Arc;

/// Many episodes behind one call.
#[pyclass(module = "rinchess_rl._native")]
pub(super) struct VectorEnv(vector::VectorEnv);

#[pymethods]
impl VectorEnv {
    #[new]
    #[pyo3(signature = (slots, *, draw_policy, max_plies, perspective, history, workers))]
    fn new(
        slots: usize,
        draw_policy: &str,
        max_plies: Option<u32>,
        perspective: &str,
        history: usize,
        workers: usize,
    ) -> PyResult<Self> {
        let config = VectorConfig {
            slots,
            rules: EpisodeRules {
                draw_policy: parse_policy(draw_policy)?,
                max_plies,
            },
            perspective: parse_perspective(perspective)?,
            history,
            workers,
        };
        vector::VectorEnv::new(config)
            .map(Self)
            .map_err(batch_error)
    }

    /// Starts episodes from positions and moves.
    fn reset<'py>(
        &mut self,
        py: Python<'py>,
        slots: Vec<usize>,
        starts: Vec<(Option<String>, String)>,
        allow_terminal: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = &mut self.0;
        let batch = py.detach(|| {
            let mut parsed = Vec::with_capacity(starts.len());
            let mut problems = Vec::new();
            for (index, (fen, moves)) in starts.iter().enumerate() {
                match EpisodeStart::parse(fen.as_deref(), moves) {
                    Ok(start) => parsed.push(start),
                    Err(error) => {
                        let slot = slots.get(index).copied().unwrap_or(index);
                        problems.push((slot, error.to_string()));
                    }
                }
            }
            if !problems.is_empty() {
                return Err(vector::BatchError::Slots(problems));
            }
            env.reset(&slots, &parsed, allow_terminal)?;
            Ok(env.observe())
        });
        observation(py, batch.map_err(batch_error)?)
    }

    /// Starts episodes from a dataset.
    fn reset_from<'py>(
        &mut self,
        py: Python<'py>,
        slots: Vec<usize>,
        dataset: PyRef<'py, Dataset>,
        indices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let dataset = Arc::clone(&dataset.0);
        let env = &mut self.0;
        let batch = py.detach(|| {
            let is_missing = |index: &&usize| **index >= dataset.len();
            if let Some(index) = indices.iter().find(is_missing) {
                return Err(vector::BatchError::Shape(format!(
                    "the dataset has {} starts, so there is no start {index}",
                    dataset.len()
                )));
            }
            let starts: Vec<_> = indices.iter().map(|&index| dataset.start(index)).collect();
            env.reset(&slots, &starts, false)?;
            Ok(env.observe())
        });
        observation(py, batch.map_err(batch_error)?)
    }

    fn deactivate<'py>(
        &mut self,
        py: Python<'py>,
        slots: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = &mut self.0;
        let batch = py.detach(|| {
            env.deactivate(&slots)?;
            Ok(env.observe())
        });
        observation(py, batch.map_err(batch_error)?)
    }

    /// Performs one action per slot and observes all slots.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
        generations: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        let (actions, generations) = (flat(&actions), flat(&generations));
        let env = &mut self.0;
        let result = py.detach(|| {
            let step = env.step(&actions, &generations)?;
            Ok((step, env.observe()))
        });
        let (step, batch) = result.map_err(batch_error)?;
        Ok((transition(py, step)?, observation(py, batch)?))
    }

    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let env = &self.0;
        let batch = py.detach(|| env.observe());
        observation(py, batch)
    }

    /// Chooses uniformly, reproducibly for each slot and generation.
    fn random_actions<'py>(&self, py: Python<'py>, seed: u64) -> Bound<'py, PyArray1<i64>> {
        self.0.random_actions(seed).into_pyarray(py)
    }

    /// Describes the actions of a slot in the order of their indices.
    fn action_names(&self, slot: usize) -> PyResult<Vec<String>> {
        self.check(slot)?;
        let candidates = self.0.candidates(slot).iter();
        Ok(candidates
            .map(|candidate| candidate.action.to_string())
            .collect())
    }

    /// Describes the complete state of a slot.
    fn diagnostics<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyDict>> {
        self.check(slot)?;
        let dict = PyDict::new(py);
        dict.set_item("slot", slot)?;
        dict.set_item("generation", self.0.generation(slot))?;
        let Some(episode) = self.0.episode(slot) else {
            dict.set_item("status", "inactive")?;
            return Ok(dict);
        };
        let (status, reason) = match episode.status() {
            Status::Active => ("active", None),
            Status::Truncated => ("truncated", Some(EndReason::MaxPlies)),
            Status::Terminated(reason) => ("terminated", Some(reason)),
        };
        let game = episode.game();
        let moves: Vec<String> = game.moves().map(|mv| mv.to_string()).collect();
        dict.set_item("status", status)?;
        dict.set_item("reason", reason.map(|reason| reason.to_string()))?;
        dict.set_item("fen", game.position().to_fen())?;
        dict.set_item("initial_fen", episode.initial_position().to_fen())?;
        dict.set_item("moves", moves.join(" "))?;
        dict.set_item("plies", episode.plies())?;
        dict.set_item("prefix_plies", episode.prefix_plies())?;
        dict.set_item("repetition_count", game.repetition_count())?;
        dict.set_item("actions", self.action_names(slot)?)?;
        Ok(dict)
    }
}

impl VectorEnv {
    fn check(&self, slot: usize) -> PyResult<()> {
        if slot < self.0.config().slots {
            Ok(())
        } else {
            Err(PyIndexError::new_err(format!("there is no slot {slot}")))
        }
    }
}
