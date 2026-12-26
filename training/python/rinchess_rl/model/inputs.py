"""From an observation to the tensors that a network needs.

Everything that depends on data and not on parameters happens here, outside the
differentiable part. A batch can be prepared once and evaluated many times.
"""

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from rinchess_rl._native import NO_SQUARE
from rinchess_rl.env import CONTEXT_FIELDS, Observation
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.relations import pair_features
from rinchess_rl.tensors import model_inputs, pair_channels, share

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
    square, mask, slot = pack_pieces(observation.pieces)
    piece_square, piece_mask = share(square).to(device), share(mask).to(device)
    to_square = to_piece = dense = None
    if config.uses_relations:
        relations = scaled_relations(observation.pieces, config, device)
        if config.backbone == "square":
            dense = relations.permute(0, 2, 3, 1).contiguous()
        else:
            to_square, to_piece = gather_relations(relations, piece_square, piece_mask)
    return ModelInputs(
        **model_inputs(observation, device),
        piece_square=piece_square,
        piece_mask=piece_mask,
        piece_slot=share(slot).to(device),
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


def pack_pieces(
    pieces: NDArray[np.uint8],
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.int64]]:
    """Return ``piece_square``, ``piece_mask``, and ``piece_slot`` of ``ModelInputs``."""
    occupied = pieces > 0
    counts = occupied.sum(axis=1)
    width = max(1, int(counts.max(initial=0)))
    mask = np.arange(width) < counts[:, None]
    # A stable sort puts the occupied squares first and keeps their order.
    square = np.argsort(~occupied, axis=1, kind="stable")[:, :width].astype(np.int64)
    square[~mask] = 0
    slot = np.full((len(pieces), NO_SQUARE + 1), width, dtype=np.int64)
    board, number = np.nonzero(mask)
    slot[board, square[board, number]] = number
    return square, mask, slot


def scaled_relations(
    pieces: NDArray[np.uint8], config: ModelConfig, device: torch.device | str
) -> Tensor:
    """Return the features of all pairs of squares, ``[B, C, 64, 64]``, at most 1."""
    channels, names = pair_channels(pair_features(pieces, config.relations), pieces, device)
    scales = [RELATION_SCALES.get(name, 1.0) for name in names]
    return channels / torch.tensor(scales, device=device)[:, None, None]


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
