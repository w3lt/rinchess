"""The complete network."""

import torch
from torch import Tensor, nn

from rinchess_rl.model.backbone import RelationalBlock, SquareBlock, Streams
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.decoder import (
    ActionEncoder,
    DirectDecoder,
    DuelingHead,
    QValues,
    RelationalDecoder,
    StandardHead,
)
from rinchess_rl.model.edges import EdgeEncoder
from rinchess_rl.model.encoders import (
    PIECE_CODES,
    GlobalEncoder,
    HistoryEncoder,
    PieceEncoder,
    SquareEncoder,
)
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.layers import initialize, maybe_checkpoint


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
        self.pieces: PieceEncoder | None = None
        self.occupancy: nn.Embedding | None = None
        block: type[nn.Module]
        if config.backbone == "relational":
            self.pieces = PieceEncoder(config)
            block = RelationalBlock
        else:
            # Without tokens for pieces, squares must show the current position themselves.
            self.occupancy = nn.Embedding(PIECE_CODES, config.square_width)
            block = SquareBlock
        self.edges = EdgeEncoder(config) if config.dynamic_edges else None
        self.context = GlobalEncoder(config)
        self.blocks = nn.ModuleList(block(config) for _ in range(config.blocks))
        self.actions = ActionEncoder(config)
        decoder = RelationalDecoder if config.decoder == "relational" else DirectDecoder
        self.decoder = decoder(config)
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
            streams = maybe_checkpoint(self.config.checkpoint, block, streams, inputs)
        actions = self.decoder(self.actions(streams, inputs), streams, inputs)
        found: QValues = self.head(actions, streams.globals, inputs.legal_mask)
        return found

    def encode(self, inputs: ModelInputs) -> Streams:
        """Return the state before the first block. Nothing is kept between calls."""
        static = self.squares()
        board = static.expand(inputs.pieces.shape[0], -1, -1)
        if self.history is not None:
            board = board + self.history(inputs.history_pieces, inputs.history_valid)
        if self.occupancy is not None:
            board = board + self.occupancy(inputs.pieces)
        pieces = edges = None
        if self.pieces is not None:
            square, mask = inputs.piece_square, inputs.piece_mask
            pieces = self.pieces(inputs.pieces.gather(1, square), square, mask, static)
        if self.edges is not None:
            edges = self.edges(inputs.piece_to_piece, inputs.piece_mask)
        context = self.context(inputs.context)
        return Streams(board, torch.zeros_like(board), context, pieces, edges)

    def _check(self, inputs: ModelInputs) -> None:
        """Raise ``ValueError`` for inputs that were prepared for another configuration."""
        config = self.config
        if inputs.history_pieces.shape[1] != config.history:
            found = inputs.history_pieces.shape[1]
            raise ValueError(f"the inputs have {found} positions instead of {config.history}")
        if not config.uses_relations:
            return
        is_square = config.backbone == "square"
        relations = inputs.square_to_square if is_square else inputs.piece_to_square
        channels = None if relations is None else relations.shape[-1]
        if channels != config.relation_channels:
            raise ValueError(
                f"the inputs have {channels} channels of relations for this network "
                f"instead of {config.relation_channels}; prepare them with its configuration"
            )


def build_model(config: ModelConfig, *, seed: int | None = None) -> QNetwork:
    """Create a network on the CPU, even if another device is the default.

    With a seed, the parameters depend only on it and the configuration, and the global
    random states of all devices stay as they were. Without one, the parameters come from
    the global random state of the CPU.
    """
    with torch.device("cpu"):
        if seed is None:
            return QNetwork(config)
        with torch.random.fork_rng(devices=[]):
            # Not `torch.manual_seed`, which also seeds every accelerator.
            torch.default_generator.manual_seed(seed)
            return QNetwork(config)


def parameter_count(network: nn.Module) -> int:
    """Return the number of parameters, counting shared ones once."""
    return sum(parameter.numel() for parameter in network.parameters())
