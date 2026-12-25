"""Starting positions for episodes."""

import json
from os import PathLike
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from rinchess_rl import _native

type Split = Literal["train", "validation", "test", "control"]
type Source = Literal["standard", "synthetic", "random", "classical"]

SOURCES: tuple[str, ...] = tuple(_native.SOURCES)
SPLITS: tuple[str, ...] = tuple(_native.SPLITS)

DEFAULT_WEIGHTS: dict[Source, float] = {
    "standard": 0.15,
    "synthetic": 0.25,
    "random": 0.20,
    "classical": 0.40,
}
"""The share of each source among episode starts, not among transitions."""


class Dataset:
    """A dataset of ``rinchess-datagen`` in memory.

    Opening it compares all checksums and replays all games. The future of a source
    game cannot be accessed: the moves after its last start are not even stored, and a
    start only contains the moves before it.
    """

    def __init__(self, directory: str | PathLike[str]) -> None:
        """Open and verify a directory."""
        self.native = _native.Dataset(directory)
        self.manifest: dict[str, Any] = json.loads(self.native.manifest())

    def __len__(self) -> int:
        """Return the number of starts, including copies of the initial position."""
        return len(self.native)

    def sample(
        self,
        count: int,
        *,
        seed: int,
        first: int = 0,
        split: Split = "train",
        weights: dict[Source, float] | None = None,
    ) -> NDArray[np.int64]:
        """Draw the indices of starts with replacement.

        First a source is drawn by weight and then one of its starts in the split. The
        initial position belongs to the split ``control`` and is drawn for all splits.
        Draw ``i`` only depends on the seed and ``first + i``, so a stream can be
        continued or divided.
        """
        weights = DEFAULT_WEIGHTS if weights is None else weights
        if unknown := set(weights) - set(SOURCES):
            raise ValueError(f"unknown sources: {sorted(unknown)}")
        ordered = tuple(float(weights.get(cast(Source, source), 0.0)) for source in SOURCES)
        return self.native.sample(
            seed, first, count, split, cast(tuple[float, float, float, float], ordered)
        )

    def indices(self, source: Source, split: Split) -> NDArray[np.int64]:
        """Return all starts of a source in a split."""
        return self.native.stratum(source, split)

    def start(self, index: int) -> tuple[str | None, str]:
        """Return the position, ``None`` for the initial one, and the moves to a start."""
        return self.native.start(index)

    def info(self, index: int) -> dict[str, Any]:
        """Return the origin of a start, which must not reach a model."""
        return self.native.info(index)

    def memory(self) -> int:
        """Return the approximate memory in bytes."""
        return self.native.memory()
