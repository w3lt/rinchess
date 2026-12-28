//! The module and its classes.

use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use rinchess_core::{DrawClaim, Position};
use rinchess_rl::dataset::{self, Source, Split};
use rinchess_rl::encode::{
    ActionCode, CONTEXT_FIELDS, CONTEXT_SIZE, CONTRACT_VERSION, NO_SQUARE, Perspective,
};
use rinchess_rl::episode::{DrawPolicy, EndReason, EpisodeRules, EpisodeStart, Status};
use rinchess_rl::record::{self, MoveCode, Record};
use rinchess_rl::relations::{self, GEOMETRY_FIELDS, NOT_ALIGNED};
use rinchess_rl::starts;
use rinchess_rl::vector::{self, NO_ACTION, ObservationBatch, StepBatch, VectorConfig};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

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

fn batch_error(error: vector::BatchError) -> PyErr {
    BatchError::new_err(error.to_string())
}

fn value_error(error: impl ToString) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Copies an argument unless it is contiguous.
fn flat<T: Element + Copy>(array: &PyReadonlyArray1<'_, T>) -> Vec<T> {
    array.as_array().iter().copied().collect()
}

fn array1<'py, T: Element>(dict: &Bound<'py, PyDict>, name: &str, values: Vec<T>) -> PyResult<()> {
    dict.set_item(name, Array1::from_vec(values).into_pyarray(dict.py()))
}

fn array2<T: Element>(
    dict: &Bound<'_, PyDict>,
    name: &str,
    shape: (usize, usize),
    values: Vec<T>,
) -> PyResult<()> {
    let array = Array2::from_shape_vec(shape, values).map_err(value_error)?;
    dict.set_item(name, array.into_pyarray(dict.py()))
}

fn observation<'py>(py: Python<'py>, batch: ObservationBatch) -> PyResult<Bound<'py, PyDict>> {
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

fn transition(py: Python<'_>, batch: StepBatch) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    array1(&dict, "stepped", batch.stepped)?;
    array1(&dict, "actor", batch.actor)?;
    array1(&dict, "reward", batch.reward)?;
    array1(&dict, "terminated", batch.terminated)?;
    array1(&dict, "truncated", batch.truncated)?;
    array1(&dict, "reason", batch.reason)?;
    Ok(dict)
}

fn parse_policy(name: &str) -> PyResult<DrawPolicy> {
    match name {
        "auto" => Ok(DrawPolicy::AutoClaim),
        "explicit" => Ok(DrawPolicy::ExplicitClaim),
        _ => Err(value_error("draw_policy must be 'auto' or 'explicit'")),
    }
}

fn parse_perspective(name: &str) -> PyResult<Perspective> {
    match name {
        "actor" => Ok(Perspective::Actor),
        "absolute" => Ok(Perspective::Absolute),
        _ => Err(value_error("perspective must be 'actor' or 'absolute'")),
    }
}

fn parse_split(name: &str) -> PyResult<Split> {
    let found = Split::ALL.into_iter().find(|split| split.as_str() == name);
    found.ok_or_else(|| value_error(format!("unknown split {name:?}")))
}

fn parse_source(name: &str) -> PyResult<Source> {
    let found = Source::ALL
        .into_iter()
        .find(|source| source.as_str() == name);
    found.ok_or_else(|| value_error(format!("unknown source {name:?}")))
}

/// Many episodes behind one call.
#[pyclass(module = "rinchess_rl._native")]
struct VectorEnv(vector::VectorEnv);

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
        // Copied so that another thread may change the arguments meanwhile.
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

/// A verified dataset in memory.
#[pyclass(module = "rinchess_rl._native", frozen)]
struct Dataset(Arc<dataset::Dataset>, String);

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

/// One game with the rules of the core, for tests and comparisons.
#[pyclass(module = "rinchess_rl._native")]
struct Game(rinchess_core::Game);

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature = (fen=None))]
    fn new(fen: Option<&str>) -> PyResult<Self> {
        Ok(Self(match fen {
            Some(fen) => {
                let position = Position::from_fen(fen).map_err(value_error)?;
                rinchess_core::Game::from_position(position)
            }
            None => rinchess_core::Game::new(),
        }))
    }

    fn play(&mut self, uci: &str) -> PyResult<()> {
        self.0.play_uci(uci).map(|_| ()).map_err(value_error)
    }

    fn legal_moves(&self) -> Vec<String> {
        let moves = self.0.position().legal_moves();
        moves.iter().map(ToString::to_string).collect()
    }

    fn fen(&self) -> String {
        self.0.position().to_fen()
    }

    fn repetition_count(&self) -> usize {
        self.0.repetition_count()
    }

    /// Whether a draw can be claimed, now or by declaring a move.
    #[pyo3(signature = (rule, uci=None))]
    fn can_claim(&self, rule: &str, uci: Option<&str>) -> PyResult<bool> {
        let claim = match rule {
            "threefold-repetition" => DrawClaim::ThreefoldRepetition,
            "fifty-move-rule" => DrawClaim::FiftyMoveRule,
            _ => return Err(value_error(format!("unknown rule {rule:?}"))),
        };
        Ok(match uci {
            Some(uci) => {
                let mv = self.0.position().parse_uci(uci).map_err(value_error)?;
                self.0.can_claim_draw_with(claim, mv)
            }
            None => self.0.can_claim_draw(claim),
        })
    }

    /// Whether the game is over without a claim.
    fn is_over(&self) -> bool {
        self.0.termination().is_some()
    }

    fn is_checkmate(&self) -> bool {
        self.0.position().is_checkmate()
    }
}

/// The notation of a move, whether it captures and gives check, and whether any
/// legal move of its position would have.
type DescribedMove = (String, bool, bool, bool, bool);

/// Plays moves in UCI notation from the initial position, and describes each of
/// them. Also returns the FEN of the last position.
#[pyfunction]
fn describe_moves(py: Python<'_>, moves: Vec<String>) -> PyResult<(Vec<DescribedMove>, String)> {
    let gives_check = |position: &Position, mv| {
        let mut next = position.clone();
        let _ = next.make_legal_move(mv);
        next.is_check()
    };
    py.detach(|| {
        let mut game = rinchess_core::Game::new();
        let mut found = Vec::with_capacity(moves.len());
        for (ply, text) in moves.iter().enumerate() {
            let position = game.position().clone();
            let mv = game
                .play_uci(text)
                .map_err(|error| value_error(format!("ply {ply}, {text:?}: {error}")))?;
            let legal = position.legal_moves();
            found.push((
                rinchess_core::san(&position, mv),
                mv.is_capture(),
                game.position().is_check(),
                legal.iter().any(|other| other.is_capture()),
                legal.iter().any(|&other| gives_check(&position, other)),
            ));
        }
        Ok((found, game.position().to_fen()))
    })
}

/// The static features of all ordered pairs of squares.
#[pyfunction]
fn geometry(py: Python<'_>) -> PyResult<Bound<'_, PyArray3<i8>>> {
    let values: Vec<i8> = relations::geometry().concat();
    let array = Array3::from_shape_vec((GEOMETRY_FIELDS.len(), 64, 64), values);
    Ok(array.map_err(value_error)?.into_pyarray(py))
}

/// How many pools are kept for later calls.
const MAX_POOLS: usize = 4;

/// Returns a pool with a number of threads. The latest ones are kept, because
/// starting threads takes as long as the work. A process that tries many numbers
/// must not collect threads until the system refuses more. A pool that is
/// dropped here still finishes the calls that use it.
fn pool(workers: usize) -> PyResult<Arc<rayon::ThreadPool>> {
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

type RelationArrays<'py> = (Bound<'py, PyArray3<bool>>, Bound<'py, PyArray3<u8>>);

/// Computes attacks and the pieces between squares from piece codes.
#[pyfunction]
fn relation_features<'py>(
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

/// The generator of all seeded decisions, see `rinchess_rl::rng`.
#[pyclass(module = "rinchess_rl._native")]
struct Rng(rinchess_rl::rng::Rng);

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

/// The rules of an episode and how its players see it.
#[derive(FromPyObject)]
struct Rules(String, u32, String);

impl Rules {
    fn parse(&self) -> PyResult<(EpisodeRules, Perspective)> {
        let rules = EpisodeRules {
            draw_policy: parse_policy(&self.0)?,
            max_plies: Some(self.1),
        };
        Ok((rules, parse_perspective(&self.2)?))
    }
}

fn parse_moves(bytes: &[u8]) -> PyResult<Vec<MoveCode>> {
    let (codes, rest) = bytes.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(value_error("moves take two bytes each"));
    }
    let codes = codes
        .iter()
        .map(|code| MoveCode::from_bits(u16::from_le_bytes(*code)));
    Ok(codes.collect())
}

fn move_bytes<'py>(py: Python<'py>, moves: &[MoveCode]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = moves
        .iter()
        .flat_map(|code| code.bits().to_le_bytes())
        .collect();
    PyBytes::new(py, &bytes)
}

/// Packed moves before the start and packed actions.
type PackedRecord = (PyBackedBytes, PyBackedBytes);

fn parse_record((moves, actions): &PackedRecord) -> PyResult<Record> {
    let (codes, rest) = actions.as_chunks::<5>();
    if !rest.is_empty() {
        return Err(value_error("actions take five bytes each"));
    }
    Ok(Record {
        moves: parse_moves(moves)?,
        actions: codes.iter().copied().map(ActionCode::from_fields).collect(),
    })
}

/// The end of a record, or text about what is wrong.
type CheckedRecord = (Option<(f32, bool, bool, u8)>, String);

/// Replays records. Returns the reward, whether it was terminated or truncated, and
/// the reason of each, or text about what is wrong.
#[pyfunction]
fn check_records(
    py: Python<'_>,
    records: Vec<PackedRecord>,
    rules: Rules,
    workers: usize,
) -> PyResult<Vec<CheckedRecord>> {
    let (rules, perspective) = rules.parse()?;
    let records: Vec<Record> = records.iter().map(parse_record).collect::<PyResult<_>>()?;
    let pool = pool(workers)?;
    Ok(py.detach(|| {
        let check = |one: &Record| match record::check(one, rules, perspective) {
            Ok(last) => {
                let is_terminated = matches!(last.status, Status::Terminated(_));
                let reason = last.status.reason().map_or(0, |reason| reason as u8);
                let end = (last.reward, is_terminated, !is_terminated, reason);
                (Some(end), String::new())
            }
            Err(error) => (None, error.to_string()),
        };
        pool.install(|| records.par_iter().map(check).collect())
    }))
}

type RowArrays<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
);

/// Rebuilds the transitions at some plies of some records.
#[pyfunction]
fn record_rows<'py>(
    py: Python<'py>,
    records: Vec<PackedRecord>,
    requests: Vec<(usize, usize)>,
    rules: Rules,
    history: usize,
    workers: usize,
) -> PyResult<RowArrays<'py>> {
    let (rules, perspective) = rules.parse()?;
    if let Some((index, _)) = requests.iter().find(|(index, _)| *index >= records.len()) {
        return Err(PyIndexError::new_err(format!("there is no record {index}")));
    }
    let records: Vec<Record> = records.iter().map(parse_record).collect::<PyResult<_>>()?;
    let pool = pool(workers)?;
    let found = py
        .detach(|| pool.install(|| record::rows(&records, &requests, rules, perspective, history)));
    let found = found.map_err(|(index, error)| value_error(format!("record {index}: {error}")))?;
    let codes: Vec<u8> = found.codes.iter().flat_map(|code| code.fields()).collect();
    let codes = Array2::from_shape_vec((requests.len(), 5), codes).map_err(value_error)?;
    Ok((
        observation(py, found.before)?,
        found.action.into_pyarray(py),
        codes.into_pyarray(py),
        transition(py, found.step)?,
        observation(py, found.after)?,
    ))
}

/// Plays random moves from the initial position, or returns `None`.
#[pyfunction]
fn playout<'py>(
    py: Python<'py>,
    mut rng: PyRefMut<'py, Rng>,
    depth: usize,
    capture_weight: usize,
    rules: Rules,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if capture_weight == 0 {
        return Err(value_error("every legal move needs a weight"));
    }
    let moves = starts::playout(&mut rng.0, depth, capture_weight, rules.parse()?.0);
    Ok(moves.map(|moves| move_bytes(py, &moves)))
}

/// The numbers of the moves of a record that have replacements.
#[pyfunction]
fn decisions(record: PackedRecord, rules: Rules) -> PyResult<Vec<usize>> {
    let (rules, perspective) = rules.parse()?;
    starts::decisions(&parse_record(&record)?, rules, perspective).map_err(value_error)
}

/// The packed moves that could have been played instead at one ply.
#[pyfunction]
fn replacements<'py>(
    py: Python<'py>,
    record: PackedRecord,
    ply: usize,
    rules: Rules,
) -> PyResult<Vec<Bound<'py, PyBytes>>> {
    let (rules, perspective) = rules.parse()?;
    let found = starts::replacements(&parse_record(&record)?, ply, rules, perspective);
    let found = found.map_err(value_error)?;
    Ok(found.iter().map(|&code| move_bytes(py, &[code])).collect())
}

/// The packed moves of a record up to a ply.
#[pyfunction]
fn continuation<'py>(
    py: Python<'py>,
    record: PackedRecord,
    plies: usize,
    rules: Rules,
) -> PyResult<Bound<'py, PyBytes>> {
    let perspective = rules.parse()?.1;
    let found = starts::continuation(&parse_record(&record)?, plies, perspective);
    Ok(move_bytes(py, &found.map_err(value_error)?))
}

/// The FEN of a start, or an error if no episode can start there.
#[pyfunction]
fn start_fen(moves: PyBackedBytes, rules: Rules) -> PyResult<String> {
    let position = record::start_position(&parse_moves(&moves)?, rules.parse()?.0);
    Ok(position.map_err(value_error)?.to_fen())
}

/// The native part of `rinchess_rl`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add_class::<VectorEnv>()?;
    module.add_class::<Dataset>()?;
    module.add_class::<Game>()?;
    module.add_class::<Rng>()?;
    module.add_function(wrap_pyfunction!(describe_moves, module)?)?;
    module.add_function(wrap_pyfunction!(check_records, module)?)?;
    module.add_function(wrap_pyfunction!(record_rows, module)?)?;
    module.add_function(wrap_pyfunction!(playout, module)?)?;
    module.add_function(wrap_pyfunction!(decisions, module)?)?;
    module.add_function(wrap_pyfunction!(replacements, module)?)?;
    module.add_function(wrap_pyfunction!(continuation, module)?)?;
    module.add_function(wrap_pyfunction!(start_fen, module)?)?;
    module.add_function(wrap_pyfunction!(geometry, module)?)?;
    module.add_function(wrap_pyfunction!(relation_features, module)?)?;
    module.add("BatchError", py.get_type::<BatchError>())?;
    module.add("DatasetError", py.get_type::<DatasetError>())?;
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
