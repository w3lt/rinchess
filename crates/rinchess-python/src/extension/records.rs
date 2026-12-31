//! Packed games: their transitions, and starts that are made from them.

use super::arrays::{observation, transition};
use super::errors::value_error;
use super::pool::pool;
use super::random::Rng;
use super::rules::Rules;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;
use rinchess_rl::encode::ActionCode;
use rinchess_rl::episode::Status;
use rinchess_rl::record::{self, MoveCode, Record};
use rinchess_rl::starts;

pub(super) fn parse_moves(bytes: &[u8]) -> PyResult<Vec<MoveCode>> {
    let (codes, rest) = bytes.as_chunks::<2>();
    if !rest.is_empty() {
        return Err(value_error("moves take two bytes each"));
    }
    let codes = codes
        .iter()
        .map(|code| MoveCode::from_bits(u16::from_le_bytes(*code)));
    Ok(codes.collect())
}

pub(super) fn move_bytes<'py>(py: Python<'py>, moves: &[MoveCode]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = moves
        .iter()
        .flat_map(|code| code.bits().to_le_bytes())
        .collect();
    PyBytes::new(py, &bytes)
}

/// Packed moves before the start and packed actions.
pub(super) type PackedRecord = (PyBackedBytes, PyBackedBytes);

pub(super) fn parse_record((moves, actions): &PackedRecord) -> PyResult<Record> {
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
pub(super) type CheckedRecord = (Option<(f32, bool, bool, u8)>, String);

/// Replays records. Returns the reward, whether it was terminated or truncated, and
/// the reason of each, or text about what is wrong.
#[pyfunction]
pub(super) fn check_records(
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

pub(super) type RowArrays<'py> = (
    Bound<'py, PyDict>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray2<u8>>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
);

/// Rebuilds the transitions at some plies of some records.
#[pyfunction]
pub(super) fn record_rows<'py>(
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
pub(super) fn playout<'py>(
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
pub(super) fn decisions(record: PackedRecord, rules: Rules) -> PyResult<Vec<usize>> {
    let (rules, perspective) = rules.parse()?;
    starts::decisions(&parse_record(&record)?, rules, perspective).map_err(value_error)
}

/// The packed moves that could have been played instead at one ply.
#[pyfunction]
pub(super) fn replacements<'py>(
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
pub(super) fn continuation<'py>(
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
pub(super) fn start_fen(moves: PyBackedBytes, rules: Rules) -> PyResult<String> {
    let position = record::start_position(&parse_moves(&moves)?, rules.parse()?.0);
    Ok(position.map_err(value_error)?.to_fen())
}
