"""Features of ordered pairs of squares.

Element ``[i, j]`` describes the pair from square ``i`` to square ``j``, both numbered
like the squares of the observation. The features are values and never a mask: every
square may attend to every other.
"""

from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rinchess_rl import _native
from rinchess_rl.env import default_workers

GEOMETRY_FIELDS: tuple[str, ...] = tuple(_native.GEOMETRY_FIELDS)
"""The names of the first dimension of ``geometry()``."""


class Ablation(StrEnum):
    """Which features are computed."""

    TOKENS = "tokens"
    GEOMETRY = "geometry"
    ATTACKS = "attacks"
    GEOMETRY_ATTACKS = "geometry+attacks"
    FULL = "full"


@dataclass(frozen=True, slots=True, eq=False)
class PairFeatures:
    """The features of a batch. What an ablation leaves out is ``None``."""

    geometry: NDArray[np.int8] | None
    """``[12, 64, 64]``: the same read-only array for all batches."""
    attacks: NDArray[np.bool_] | None
    """``[B, 64, 64]``: the piece on ``i`` attacks ``j``."""
    between: NDArray[np.uint8] | None
    """``[B, 64, 64]``: occupied squares between ``i`` and ``j``, 7 if not aligned."""

    def nbytes(self) -> int:
        """Return the memory of the arrays that belong to the batch."""
        arrays = (self.attacks, self.between)
        return sum(array.nbytes for array in arrays if array is not None)


@cache
def geometry() -> NDArray[np.int8]:
    """Return the static features, computed once and read-only."""
    values = _native.geometry()
    values.flags.writeable = False
    return values


def pair_features(
    pieces: NDArray[np.uint8],
    ablation: Ablation | str = Ablation.FULL,
    *,
    workers: int | None = None,
) -> PairFeatures:
    """Compute the features for ``Observation.pieces`` or any other ``[B, 64]`` boards.

    They depend on the pieces alone and are cheap, so they are computed for a sampled
    batch and not stored.
    """
    ablation = Ablation(ablation)
    with_geometry = ablation in (Ablation.GEOMETRY, Ablation.GEOMETRY_ATTACKS, Ablation.FULL)
    attacks = between = None
    if ablation in (Ablation.ATTACKS, Ablation.GEOMETRY_ATTACKS, Ablation.FULL):
        threads = default_workers() if workers is None else workers
        attacks, between = _native.relation_features(pieces, threads)
    return PairFeatures(
        geometry=geometry() if with_geometry else None,
        attacks=attacks,
        between=between if ablation is Ablation.FULL else None,
    )


def ray_relations(between: Any) -> tuple[Any, Any]:
    """Return the masks ``blocked`` and ``not_aligned`` of ``PairFeatures.between``.

    Works for NumPy arrays and PyTorch tensors, so that only one array has to be moved
    to another device. A square is not aligned with itself.
    """
    not_aligned = between == _native.NOT_ALIGNED
    return (between > 0) & ~not_aligned, not_aligned


def endpoint_relations(pieces: Any) -> tuple[Any, Any]:
    """Return the masks ``ally`` and ``opponent`` with the shape ``[B, 64, 64]``.

    Both squares must be occupied, by pieces of the same or of different players. A
    square is neither to itself. Works for NumPy arrays and PyTorch tensors.
    """
    own = (pieces >= 1) & (pieces <= 6)
    other = pieces >= 7
    same = (own[:, :, None] & own[:, None, :]) | (other[:, :, None] & other[:, None, :])
    opponent = (own[:, :, None] & other[:, None, :]) | (other[:, :, None] & own[:, None, :])
    ally = same.clone() if hasattr(same, "clone") else same.copy()
    squares = range(64)
    ally[:, squares, squares] = False
    return ally, opponent
