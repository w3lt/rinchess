"""Conversions for PyTorch, which is an optional dependency."""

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


def model_inputs(observation: Observation, device: torch.device | str) -> dict[str, torch.Tensor]:
    """Move the model inputs to a device.

    Categories become ``int64`` there, because PyTorch treats ``uint8`` indices as
    masks. They are moved as bytes, which is faster.
    """
    tensors = {}
    for name, array in observation.model_inputs().items():
        tensor = share(array).to(device)
        tensors[name] = tensor.long() if name in CATEGORIES else tensor
    return tensors


def pair_channels(
    features: PairFeatures, pieces: NDArray[np.uint8], device: torch.device | str
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Stack all pair features as ``float32`` channels ``[B, C, 64, 64]``.

    Derived features are computed on the device. Returns the names of the channels too.
    The raw numbers are not scaled. This is dense, 16 KiB for each channel of a board,
    so it is meant for one batch at a time.
    """
    batch = len(pieces)
    channels: list[torch.Tensor] = []
    names: list[str] = []
    if features.geometry is not None:
        # Copied once, because PyTorch has no read-only tensors.
        static = torch.tensor(features.geometry, dtype=torch.float32, device=device)
        channels.append(static.expand(batch, -1, -1, -1))
        names.extend(GEOMETRY_FIELDS)
    dynamic: dict[str, torch.Tensor] = {}
    if features.attacks is not None:
        dynamic["attacks"] = share(features.attacks).to(device)
    if features.between is not None:
        between = share(features.between).to(device)
        blocked, not_aligned = ray_relations(between)
        ally, opponent = endpoint_relations(share(pieces).to(device))
        dynamic["between"] = between.masked_fill(not_aligned, 0)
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
        return torch.zeros((batch, 0, 64, 64), device=device), ()
    return torch.cat(channels, dim=1), tuple(names)
