"""The complete network."""

import torch
from torch import Tensor, nn

from rinchess_rl.model.backbone import SquareBlock, Streams
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.decoder import (
    ActionEncoder,
    DirectDecoder,
    DuelingHead,
    QValues,
    StandardHead,
)
from rinchess_rl.model.encoders import PIECE_CODES, GlobalEncoder, HistoryEncoder, SquareEncoder
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.layers import initialize


class QNetwork(nn.Module):
    """Estimates the value of every legal action for the player to move.

    Use ``build_model`` to get a network whose parameters depend on a seed.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Create all modules that this configuration uses, and no others."""
        super().__init__()
        self.config = config
        self.squares = SquareEncoder(config)
        self.history = HistoryEncoder(config) if config.history > 1 else None
        # Without tokens for pieces, squares must show the current position themselves.
        self.occupancy = nn.Embedding(PIECE_CODES, config.square_width)
        self.context = GlobalEncoder(config)
        self.blocks = nn.ModuleList(SquareBlock(config) for _ in range(config.blocks))
        self.actions = ActionEncoder(config)
        self.decoder = DirectDecoder(config)
        self.head = (DuelingHead if config.head == "dueling" else StandardHead)(config)
        initialize(self)

    def forward(self, inputs: ModelInputs) -> Tensor:
        """Return ``[B, M]`` finite values in the order of the actions, 0 for padding."""
        return self.evaluate(inputs).q

    def evaluate(self, inputs: ModelInputs) -> QValues:
        """Return the values together with the parts of the dueling head."""
        self._check(inputs)
        streams = self.encode(inputs)
        for block in self.blocks:
            streams = block(streams, inputs)
        actions = self.decoder(self.actions(streams, inputs), streams, inputs)
        found: QValues = self.head(actions, streams.globals, inputs.legal_mask)
        return found

    def encode(self, inputs: ModelInputs) -> Streams:
        """Return the state before the first block. Nothing is kept between calls."""
        board = self.squares().expand(len(inputs.pieces), -1, -1)
        if self.history is not None:
            board = board + self.history(inputs.history_pieces, inputs.history_valid)
        board = board + self.occupancy(inputs.pieces)
        return Streams(board, torch.zeros_like(board), self.context(inputs.context))

    def _check(self, inputs: ModelInputs) -> None:
        """Raise ``ValueError`` for inputs that were prepared for another configuration."""
        config = self.config
        if inputs.history_pieces.shape[1] != config.history:
            found = inputs.history_pieces.shape[1]
            raise ValueError(f"the inputs have {found} positions instead of {config.history}")
        if not config.uses_relations:
            return
        relations = inputs.square_to_square
        channels = None if relations is None else relations.shape[-1]
        if channels != config.relation_channels:
            raise ValueError(
                f"the inputs have {channels} channels of relations for this network "
                f"instead of {config.relation_channels}; prepare them with its configuration"
            )


def build_model(config: ModelConfig, *, seed: int | None = None) -> QNetwork:
    """Create a network on the CPU.

    With a seed, the parameters depend only on it and the configuration, and the global
    random state stays as it was.
    """
    if seed is None:
        return QNetwork(config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return QNetwork(config)


def parameter_count(network: nn.Module) -> int:
    """Return the number of parameters, counting shared ones once."""
    return sum(parameter.numel() for parameter in network.parameters())
