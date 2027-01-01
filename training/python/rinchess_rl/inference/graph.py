"""What an exported file computes: from the numbers of the native encoder to the best action."""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from rinchess_rl.env import MODEL_INPUTS, Observation
from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.targets import legal_argmax
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.inputs import assemble, check_shapes, count_pieces
from rinchess_rl.relations import Ablation, geometry, pair_features
from rinchess_rl.tensors import PairTensors

INPUTS: Mapping[str, str] = MappingProxyType(
    {
        "pieces": "uint8",
        "history_pieces": "uint8",
        "history_valid": "bool",
        "context": "int32",
        "from_square": "uint8",
        "to_square": "uint8",
        "promotion": "uint8",
        "action_kind": "uint8",
        "claim_rule": "uint8",
        "legal_mask": "bool",
        "attacks": "bool",
        "between": "uint8",
        "piece_index": "int64",
    }
)
"""The inputs of every file in their order, and their types.

The first ten are ``rinchess_rl.MODEL_INPUTS``, then come the native features of pairs.
``piece_index`` is 0, 1, 2, ... with one number for each piece on the fullest board."""

OUTPUTS = ("q", "action")
"""``[B, M]`` float32, 0 for padding, and ``[B]`` int64: the first of the best legal actions, or
``M`` for a board without any."""


def require_exportable(config: ModelConfig) -> None:
    """Raise ``ValueError`` if the network needs other inputs than the engine computes."""
    if config.backbone != "relational" or config.relations != Ablation.FULL:
        raise ValueError(
            "only networks with pieces and all relations can be exported, not "
            f"backbone={config.backbone!r} with relations={str(config.relations)!r}"
        )


class PlayingGraph(nn.Module):
    """Steps that training and play do in Python, in the form that is exported."""

    geometry: Tensor

    def __init__(self, agent: Agent) -> None:
        """Wrap an agent, which is not copied."""
        super().__init__()
        require_exportable(agent.network.config)
        self.agent = agent
        static = torch.tensor(geometry(), dtype=torch.float32)
        self.register_buffer("geometry", static, persistent=False)

    def forward(
        self,
        pieces: Tensor,
        history_pieces: Tensor,
        history_valid: Tensor,
        context: Tensor,
        from_square: Tensor,
        to_square: Tensor,
        promotion: Tensor,
        action_kind: Tensor,
        claim_rule: Tensor,
        legal_mask: Tensor,
        attacks: Tensor,
        between: Tensor,
        piece_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return ``OUTPUTS`` for ``INPUTS``."""
        arrays = {
            "pieces": pieces,
            "history_pieces": history_pieces,
            "history_valid": history_valid,
            "context": context,
            "from_square": from_square,
            "to_square": to_square,
            "promotion": promotion,
            "action_kind": action_kind,
            "claim_rule": claim_rule,
            "legal_mask": legal_mask,
        }
        pairs = PairTensors(self.geometry, attacks, between)
        inputs = assemble(arrays, pairs, piece_index, self.agent.network.config)
        q = self.agent(inputs)
        return q, legal_argmax(q, legal_mask)


def feed(observation: Observation, config: ModelConfig) -> dict[str, NDArray[Any]]:
    """Return ``INPUTS`` for an observation. The engine does the same in Rust."""
    check_shapes(observation, config)
    pairs = pair_features(observation.pieces, Ablation.FULL)
    assert pairs.attacks is not None
    assert pairs.between is not None
    found: dict[str, NDArray[Any]] = {
        **{name: getattr(observation, name) for name in MODEL_INPUTS},
        "attacks": pairs.attacks,
        "between": pairs.between,
        "piece_index": np.arange(count_pieces(observation.pieces), dtype=np.int64),
    }
    if types := [name for name, array in found.items() if str(array.dtype) != INPUTS[name]]:
        raise TypeError(f"{types} have other types than the files expect")
    return found
