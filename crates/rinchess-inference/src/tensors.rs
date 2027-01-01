//! The inputs of a file, which are the same for every design.

use rinchess_rl::encode::{CONTEXT_SIZE, Observation};
use rinchess_rl::relations::{InvalidPiece, Relations, relations};
use rinchess_rl::vector::ObservationBatch;

/// A size that a file must leave open.
pub(crate) const OPEN: i64 = -1;
/// Stands for the length of the history, which belongs to the agent.
const HISTORY: i64 = -2;

/// The name, the type, and the sizes of every input, in their order.
const INPUTS: [(&str, &str, &[i64]); 13] = [
    ("pieces", "uint8", &[OPEN, 64]),
    ("history_pieces", "uint8", &[OPEN, HISTORY, 64]),
    ("history_valid", "bool", &[OPEN, HISTORY]),
    ("context", "int32", &[OPEN, CONTEXT_SIZE as i64]),
    ("from_square", "uint8", &[OPEN, OPEN]),
    ("to_square", "uint8", &[OPEN, OPEN]),
    ("promotion", "uint8", &[OPEN, OPEN]),
    ("action_kind", "uint8", &[OPEN, OPEN]),
    ("claim_rule", "uint8", &[OPEN, OPEN]),
    ("legal_mask", "bool", &[OPEN, OPEN]),
    ("attacks", "bool", &[OPEN, 64, 64]),
    ("between", "uint8", &[OPEN, 64, 64]),
    ("piece_index", "int64", &[OPEN]),
];

/// The name, the type, and the sizes of one input or output of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Port {
    pub(crate) name: String,
    pub(crate) kind: String,
    pub(crate) sizes: Vec<i64>,
}

/// Returns the inputs that the file of an agent with this history must have.
pub(crate) fn inputs(history: usize) -> Vec<Port> {
    INPUTS
        .iter()
        .map(|&(name, kind, sizes)| Port {
            name: name.to_owned(),
            kind: kind.to_owned(),
            sizes: sizes
                .iter()
                .map(|&size| {
                    if size == HISTORY {
                        history as i64
                    } else {
                        size
                    }
                })
                .collect(),
        })
        .collect()
}

/// Returns the outputs that every file must have.
pub(crate) fn outputs() -> Vec<Port> {
    [
        ("q", "float32", &[OPEN, OPEN][..]),
        ("action", "int64", &[OPEN]),
    ]
    .map(|(name, kind, sizes)| Port {
        name: name.to_owned(),
        kind: kind.to_owned(),
        sizes: sizes.to_vec(),
    })
    .to_vec()
}

/// All inputs of a batch.
pub(crate) struct Tensors {
    pub(crate) batch: ObservationBatch,
    pub(crate) relations: Relations,
    /// 0, 1, 2, ... with one number for each piece on the fullest board. A file
    /// would silently ignore pieces if there were fewer.
    pub(crate) piece_index: Vec<i64>,
}

impl Tensors {
    /// Pads the observations to a common size and computes the relations, in
    /// the current pool of `rayon`.
    pub(crate) fn new(seen: &[&Observation], history: usize) -> Result<Self, InvalidPiece> {
        let batch = ObservationBatch::of(seen, history, vec![0; seen.len()]);
        let relations = relations(&batch.pieces)?;
        let count = |board: &[u8; 64]| board.iter().filter(|&&code| code != 0).count();
        let most = batch.pieces.as_chunks().0.iter().map(count).max();
        let piece_index = (0..most.unwrap_or(0).max(1) as i64).collect();
        Ok(Self {
            batch,
            relations,
            piece_index,
        })
    }
}
