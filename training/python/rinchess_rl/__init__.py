"""Batched chess environments with the rules of RinChess.

``VectorChessEnv`` plays many episodes at once, ``Dataset`` provides their starting
positions, and ``pair_features`` describes pairs of squares. All arrays are NumPy
arrays. ``rinchess_rl.tensors`` converts them for PyTorch and is not imported here,
so PyTorch stays optional.
"""

from rinchess_rl._native import (
    CONTRACT_VERSION,
    NO_ACTION,
    NO_SQUARE,
    NOT_ALIGNED,
    BatchError,
    DatasetError,
)
from rinchess_rl.dataset import DEFAULT_WEIGHTS, SOURCES, SPLITS, Dataset
from rinchess_rl.env import (
    CONTEXT_FIELDS,
    END_REASONS,
    MODEL_INPUTS,
    Observation,
    Start,
    StepResult,
    VectorChessEnv,
)
from rinchess_rl.relations import (
    GEOMETRY_FIELDS,
    Ablation,
    PairFeatures,
    endpoint_relations,
    geometry,
    pair_features,
    ray_relations,
)

__all__ = [
    "CONTEXT_FIELDS",
    "CONTRACT_VERSION",
    "DEFAULT_WEIGHTS",
    "END_REASONS",
    "GEOMETRY_FIELDS",
    "MODEL_INPUTS",
    "NOT_ALIGNED",
    "NO_ACTION",
    "NO_SQUARE",
    "SOURCES",
    "SPLITS",
    "Ablation",
    "BatchError",
    "Dataset",
    "DatasetError",
    "Observation",
    "PairFeatures",
    "Start",
    "StepResult",
    "VectorChessEnv",
    "endpoint_relations",
    "geometry",
    "pair_features",
    "ray_relations",
]
