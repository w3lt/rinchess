"""Conversions for PyTorch, which is an optional dependency."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from rinchess_rl.env import Observation
from rinchess_rl.relations import (
    GEOMETRY_FIELDS,
    PairFeatures,
    endpoint_relations,
    ray_relations,
)

CATEGORIES = (
    "pieces",
    "history_pieces",
    "from_square",
    "to_square",
    "promotion",
    "action_kind",
    "claim_rule",
)
"""Inputs that select a row of a table."""


def share(array: NDArray[Any]) -> torch.Tensor:
    """Return a tensor on the memory of an array, without copying."""
    return torch.from_numpy(array)


def length(index: torch.Tensor) -> torch.Tensor:
    """Return the length of the tensor ``0, 1, 2, ...`` as a tensor.

    When a network is exported, a length that is a number can become a constant of the file.
    This one is computed, so the file also works for other lengths. There is none for 0.
    """
    return index.add(1).amax(dim=0)


def raw_inputs(observation: Observation, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Move the model inputs to a device with the types that they have."""
    return {name: share(array).to(device) for name, array in observation.model_inputs().items()}


def widen(tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Turn categories into ``int64``, because PyTorch treats ``uint8`` indices as masks."""
    return {name: one.long() if name in CATEGORIES else one for name, one in tensors.items()}


def model_inputs(observation: Observation, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Move the model inputs to a device, where categories become ``int64``.

    They are moved as bytes, which is faster.
    """
    return widen(raw_inputs(observation, device))


@dataclass(frozen=True, slots=True, eq=False)
class PairTensors:
    """``PairFeatures`` on a device. What an ablation leaves out is ``None``."""

    geometry: torch.Tensor | None = None
    """``[12, 64, 64]`` float32."""
    attacks: torch.Tensor | None = None
    """``[B, 64, 64]`` bool."""
    between: torch.Tensor | None = None
    """``[B, 64, 64]`` uint8."""


def pair_tensors(features: PairFeatures, device: torch.device | str) -> PairTensors:
    """Move the features of pairs to a device."""
    static, attacks, between = features.geometry, features.attacks, features.between
    return PairTensors(
        # Copied once, because PyTorch has no read-only tensors.
        None if static is None else torch.tensor(static, dtype=torch.float32, device=device),
        None if attacks is None else share(attacks).to(device),
        None if between is None else share(between).to(device),
    )


def stack_channels(
    pairs: PairTensors, pieces: torch.Tensor
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Return the channels of ``pair_channels`` from tensors that are on a device already."""
    batch = pieces.shape[0]
    channels: list[torch.Tensor] = []
    names: list[str] = []
    if pairs.geometry is not None:
        channels.append(pairs.geometry.expand(batch, -1, -1, -1))
        names.extend(GEOMETRY_FIELDS)
    dynamic: dict[str, torch.Tensor] = {}
    if pairs.attacks is not None:
        dynamic["attacks"] = pairs.attacks
    if pairs.between is not None:
        blocked, not_aligned = ray_relations(pairs.between)
        ally, opponent = endpoint_relations(pieces)
        dynamic["between"] = pairs.between.masked_fill(not_aligned, 0)
        dynamic |= {
            "blocked": blocked,
            "not_aligned": not_aligned,
            "ally": ally,
            "opponent": opponent,
        }
    if dynamic:
        channels.append(torch.stack([value.float() for value in dynamic.values()], dim=1))
        names.extend(dynamic)
    if not channels:
        return torch.zeros((batch, 0, 64, 64), device=pieces.device), ()
    return torch.cat(channels, dim=1), tuple(names)


def pair_channels(
    features: PairFeatures, pieces: NDArray[np.uint8], device: torch.device | str
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Stack all pair features as ``float32`` channels ``[B, C, 64, 64]``.

    Derived features are computed on the device. Returns the names of the channels too.
    The raw numbers are not scaled. This is dense, 16 KiB for each channel of a board,
    so it is meant for one batch at a time.
    """
    return stack_channels(pair_tensors(features, device), share(pieces).to(device))
