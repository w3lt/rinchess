"""From numbers of the tensor contract to the first state of every stream."""

import torch
from torch import Tensor, nn
from torch.nn import functional

from rinchess_rl._native import NO_SQUARE
from rinchess_rl.env import CONTEXT_FIELDS
from rinchess_rl.model.config import HISTORY_LENGTHS, ModelConfig
from rinchess_rl.model.inputs import RELATION_SCALES
from rinchess_rl.relations import GEOMETRY_FIELDS, geometry

PIECE_CODES = 13
PIECE_TYPES = 6
HALFMOVE_SCALE = 150
"""The game ends after this many plies without a capture or a pawn move."""
REPETITION_SCALE = 5
"""The game ends when a position occurs this often."""

_TARGET = CONTEXT_FIELDS.index("en_passant_target")
_COUNTERS = {"halfmove_clock": HALFMOVE_SCALE, "repetition_count": REPETITION_SCALE}
_FLAGS = [
    index for index, name in enumerate(CONTEXT_FIELDS) if index != _TARGET and name not in _COUNTERS
]


class SquareEncoder(nn.Module):
    """A vector for each square that depends on nothing but the board."""

    scaled_geometry: Tensor

    def __init__(self, config: ModelConfig) -> None:
        """Create the tables of files and ranks and, if enabled, the network for geometry."""
        super().__init__()
        width = config.square_width
        self.file = nn.Embedding(8, width)
        self.rank = nn.Embedding(8, width)
        self.geometry: nn.Sequential | None = None
        if config.geometry_mlp:
            features = len(GEOMETRY_FIELDS)
            self.geometry = nn.Sequential(
                nn.Linear(features, width), nn.GELU(), nn.Linear(width, width)
            )
            scales = torch.tensor([RELATION_SCALES.get(name, 1.0) for name in GEOMETRY_FIELDS])
            scaled = torch.tensor(geometry(), dtype=torch.float32).permute(1, 2, 0) / scales
            self.register_buffer("scaled_geometry", scaled, persistent=False)

    def forward(self) -> Tensor:
        """Return ``[64, S]``."""
        squares = torch.arange(64, device=self.file.weight.device)
        found: Tensor = self.file(squares % 8) + self.rank(squares // 8)
        if self.geometry is not None:
            found = found + self.geometry(self.scaled_geometry).mean(dim=1)
        return found


class HistoryEncoder(nn.Module):
    """What stood on each square in the positions before the current one."""

    def __init__(self, config: ModelConfig) -> None:
        """Create a table for pieces and a projection of all positions together."""
        super().__init__()
        inner = config.square_width // 2
        self.slots = max(HISTORY_LENGTHS) - 1
        self.piece = nn.Embedding(PIECE_CODES, inner)
        # Without a bias, positions that do not exist add nothing.
        self.project = nn.Linear(self.slots * inner, config.square_width, bias=False)

    def forward(self, history: Tensor, valid: Tensor) -> Tensor:
        """Return ``[B, 64, S]``. Position ``n`` before the current one is always slot ``n``."""
        frames = self.piece(history[:, 1:]) * valid[:, 1:, None, None]
        frames = functional.pad(frames, (0, 0, 0, 0, 0, self.slots - frames.shape[1]))
        found: Tensor = self.project(frames.permute(0, 2, 1, 3).flatten(2))
        return found


class PieceEncoder(nn.Module):
    """A token for each piece: its type, its owner, and its square."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the tables. Both players share the types."""
        super().__init__()
        self.kind = nn.Embedding(PIECE_TYPES, config.width)
        self.owner = nn.Embedding(2, config.width)
        self.position = nn.Linear(config.square_width, config.width)

    def forward(self, codes: Tensor, square: Tensor, mask: Tensor, board: Tensor) -> Tensor:
        """Return ``[B, P, D]`` from the code and the square of each piece."""
        index = (codes - 1).clamp(min=0)
        place: Tensor = self.position(board)
        tokens = self.kind(index % PIECE_TYPES) + self.owner(index // PIECE_TYPES) + place[square]
        found: Tensor = tokens * mask[:, :, None]
        return found


class GlobalEncoder(nn.Module):
    """The first state of the global tokens: the context and one learned vector for each."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the projection, the table of en passant targets, and the vectors."""
        super().__init__()
        self.numbers = nn.Linear(len(_FLAGS) + len(_COUNTERS), config.width)
        self.target = nn.Embedding(NO_SQUARE + 1, config.width)
        self.tokens = nn.Parameter(torch.empty(config.global_tokens, config.width))

    def forward(self, context: Tensor) -> Tensor:
        """Return ``[B, K, D]``."""
        counters = [
            context[:, CONTEXT_FIELDS.index(name)].clamp(0, limit) / limit
            for name, limit in _COUNTERS.items()
        ]
        flags = [context[:, index].float() for index in _FLAGS]
        numbers = torch.stack(flags + counters, dim=1)
        found: Tensor = self.numbers(numbers) + self.target(context[:, _TARGET].long())
        return self.tokens + found[:, None]


class EdgeEncoder(nn.Module):
    """The first state of the pairs of pieces."""

    def __init__(self, config: ModelConfig) -> None:
        """Create a projection of the explicit features, if there are any."""
        super().__init__()
        self.width = config.edge_width
        channels = config.relation_channels
        self.project = nn.Linear(channels, config.edge_width) if channels else None

    def forward(self, relations: Tensor | None, mask: Tensor) -> Tensor:
        """Return ``[B, P, P, E]``, zero for pairs with padding and without features."""
        pairs = pair_mask(mask)
        if self.project is None or relations is None:
            return torch.zeros((*pairs.shape[:3], self.width), device=mask.device)
        found: Tensor = self.project(relations) * pairs
        return found


def pair_mask(mask: Tensor) -> Tensor:
    """Return ``[B, P, P, 1]``: whether both pieces of a pair exist."""
    return (mask[:, :, None] & mask[:, None, :])[..., None]
