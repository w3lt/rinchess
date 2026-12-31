"""From an observation to the tensors that a network needs.

Everything that depends on data and not on parameters happens here, outside the
differentiable part. A batch can be prepared once and evaluated many times.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from rinchess_rl.env import CONTEXT_FIELDS, Observation
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.relations import pair_features
from rinchess_rl.tensors import (
    PairTensors,
    length,
    pair_tensors,
    raw_inputs,
    stack_channels,
    widen,
)

RELATION_SCALES = {
    "file_delta": 7.0,
    "rank_delta": 7.0,
    "file_distance": 7.0,
    "rank_distance": 7.0,
    "manhattan": 14.0,
    "chebyshev": 7.0,
    "between": 6.0,
}
"""The largest value of each count. All other channels are 0 or 1."""


@dataclass(frozen=True, slots=True, eq=False)
class ModelInputs:
    """A batch of ``B`` boards with ``M`` actions and at most ``P`` pieces on a board.

    The first ten are ``rinchess_rl.MODEL_INPUTS``. The others are derived from
    ``pieces``. Pieces are numbered by their square, starting with a1.
    """

    pieces: Tensor
    history_pieces: Tensor
    history_valid: Tensor
    context: Tensor
    from_square: Tensor
    to_square: Tensor
    promotion: Tensor
    action_kind: Tensor
    claim_rule: Tensor
    legal_mask: Tensor
    piece_square: Tensor
    """``[B, P]`` int64: the square of each piece, 0 for padding."""
    piece_mask: Tensor
    """``[B, P]`` bool: whether the piece exists."""
    piece_slot: Tensor
    """``[B, 65]`` int64: the number of the piece on a square, ``P`` without one."""
    piece_to_square: Tensor | None
    """``[B, P, 64, C]``: scaled features from each piece to each square."""
    piece_to_piece: Tensor | None
    """``[B, P, P, C]``: scaled features from each piece to each piece."""
    square_to_square: Tensor | None
    """``[B, 64, 64, C]``: scaled features of all squares, only for the baseline."""

    def to(self, device: torch.device | str) -> "ModelInputs":
        """Move all tensors to a device."""
        tensors = {field.name: getattr(self, field.name) for field in fields(self)}
        moved: dict[str, Any] = {
            name: None if tensor is None else tensor.to(device) for name, tensor in tensors.items()
        }
        return ModelInputs(**moved)

    def nbytes(self) -> int:
        """Return the memory of all tensors."""
        tensors = (getattr(self, field.name) for field in fields(self))
        return sum(tensor.nbytes for tensor in tensors if tensor is not None)


def prepare(
    observation: Observation,
    config: ModelConfig,
    device: torch.device | str = "cpu",
    *,
    perspective: str,
) -> ModelInputs:
    """Prepare an observation for a network with this configuration.

    ``perspective`` is ``VectorChessEnv.perspective``. The arrays do not show it, so the
    caller must state it, and only ``"actor"`` is accepted.
    """
    if perspective != "actor":
        raise ValueError(f"the networks need the perspective 'actor', not {perspective!r}")
    check_shapes(observation, config)
    pairs = PairTensors()
    if config.uses_relations:
        pairs = pair_tensors(pair_features(observation.pieces, config.relations), device)
    piece_index = torch.arange(count_pieces(observation.pieces), device=device)
    return assemble(raw_inputs(observation, device), pairs, piece_index, config)


def assemble(
    arrays: Mapping[str, Tensor], pairs: PairTensors, piece_index: Tensor, config: ModelConfig
) -> ModelInputs:
    """Turn what the native code computes into what a network needs, all on one device.

    ``arrays`` are ``raw_inputs``, and ``piece_index`` is ``0, 1, 2, ...`` with one number for
    each of ``count_pieces``. Exported agents contain this function, so nothing in it may
    depend on the size of a batch, except by the shapes of tensors.
    """
    pieces = arrays["pieces"]
    square, mask, slot = pack_pieces(pieces, piece_index)
    to_square = to_piece = dense = None
    if config.uses_relations:
        relations = scaled_relations(pairs, pieces)
        if config.backbone == "square":
            dense = relations.permute(0, 2, 3, 1).contiguous()
        else:
            to_square, to_piece = gather_relations(relations, square, mask)
    return ModelInputs(
        **widen(arrays),
        piece_square=square,
        piece_mask=mask,
        piece_slot=slot,
        piece_to_square=to_square,
        piece_to_piece=to_piece,
        square_to_square=dense,
    )


def check_shapes(observation: Observation, config: ModelConfig) -> None:
    """Raise ``ValueError`` if the arrays do not fit together or to the configuration."""
    batch, actions = observation.legal_mask.shape
    if actions < 1:
        raise ValueError("there must be room for at least one action")
    expected = {
        "pieces": (batch, 64),
        "history_pieces": (batch, config.history, 64),
        "history_valid": (batch, config.history),
        "context": (batch, len(CONTEXT_FIELDS)),
    }
    names = ("from_square", "to_square", "promotion", "action_kind", "claim_rule")
    expected |= dict.fromkeys(names, (batch, actions))
    for name, shape in expected.items():
        found = getattr(observation, name).shape
        if found != shape:
            raise ValueError(f"{name} has the shape {found} instead of {shape}")


def count_pieces(pieces: NDArray[np.uint8]) -> int:
    """Return the largest number of pieces on a board, but at least 1."""
    return max(1, int((pieces > 0).sum(axis=1).max(initial=0)))


def pack_pieces(pieces: Tensor, piece_index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``piece_square``, ``piece_mask``, and ``piece_slot`` of ``ModelInputs``.

    No board may have more pieces than ``piece_index`` has numbers, or some would be lost.
    """
    occupied = pieces > 0
    index = torch.arange(64, device=pieces.device)
    # Occupied squares come first in their order. All keys differ, so every way to sort
    # them has the same result.
    key = torch.where(occupied, index, index + 64).sort(dim=1).values[:, : piece_index.shape[0]]
    mask = key < 64
    none = length(piece_index)
    slot = torch.where(occupied, occupied.long().cumsum(dim=1) - 1, none)
    slot = torch.cat([slot, none.expand(slot.shape[0], 1)], dim=1)  # For ``NO_SQUARE``.
    return key.masked_fill(~mask, 0), mask, slot


def scaled_relations(pairs: PairTensors, pieces: Tensor) -> Tensor:
    """Return the features of all pairs of squares, ``[B, C, 64, 64]``, at most 1."""
    channels, names = stack_channels(pairs, pieces)
    scales = [RELATION_SCALES.get(name, 1.0) for name in names]
    return channels / torch.tensor(scales, device=pieces.device)[:, None, None]


def gather_relations(relations: Tensor, square: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Select the pairs that start at a piece, and those that end at one too.

    Pairs of padding are zero.
    """
    batch, pieces = square.shape
    board = torch.arange(batch, device=square.device)[:, None]
    to_square = relations.permute(0, 2, 3, 1)[board, square]
    to_square = to_square * mask[:, :, None, None]
    target = square[:, None, :, None].expand(-1, pieces, -1, to_square.shape[-1])
    to_piece = to_square.gather(2, target) * mask[:, None, :, None]
    return to_square, to_piece
