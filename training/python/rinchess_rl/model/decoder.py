"""From the final streams to one number for each candidate action."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rinchess_rl._native import NO_ACTION
from rinchess_rl.model.backbone import Streams
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.layers import Read, ResidualLinear

CODE_WIDTH = 8
PROMOTIONS = 5
KINDS = 4
RULES = 3


@dataclass(frozen=True, slots=True, eq=False)
class QValues:
    """The values of all actions, and how the dueling head composed them."""

    q: Tensor
    """``[B, M]``: finite values in the order of the actions, 0 for padding."""
    value: Tensor | None = None
    """``[B]``: the mean of all legal values, only of the dueling head."""
    advantage: Tensor | None = None
    """``[B, M]``: the advantages before centering, 0 for padding."""


class ActionEncoder(nn.Module):
    """A token for each action from what moves, where, and how.

    Actions without a move have learned vectors in place of the piece and the squares.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Create the tables. Without pieces, the source square stands for the piece."""
        super().__init__()
        width, square = config.width, config.square_width
        self.no_square = nn.Parameter(torch.empty(square))
        self.square_norm = nn.LayerNorm(square)
        self.has_pieces = config.backbone == "relational"
        if self.has_pieces:
            self.no_piece = nn.Parameter(torch.empty(width))
            self.piece_norm = nn.LayerNorm(width)
        else:
            self.moving = nn.Linear(square, width)
        self.promotion = nn.Embedding(PROMOTIONS, CODE_WIDTH)
        self.kind = nn.Embedding(KINDS, CODE_WIDTH)
        self.rule = nn.Embedding(RULES, CODE_WIDTH)
        self.project = nn.Linear(width + 2 * square + 3 * CODE_WIDTH, width)

    def forward(self, streams: Streams, inputs: ModelInputs) -> Tensor:
        """Return ``[B, M, D]``. Nothing in it depends on the index of an action."""
        squares = self.square_norm(with_sentinel(streams.space, self.no_square))
        source = take(squares, inputs.from_square)
        if self.has_pieces:
            assert streams.pieces is not None
            pieces = self.piece_norm(with_sentinel(streams.pieces, self.no_piece))
            moving = take(pieces, inputs.piece_slot.gather(1, inputs.from_square))
        else:
            moving = self.moving(source)
        parts = [
            moving,
            source,
            take(squares, inputs.to_square),
            self.promotion(inputs.promotion),
            self.kind(inputs.action_kind),
            self.rule(inputs.claim_rule),
        ]
        found: Tensor = self.project(torch.cat(parts, dim=-1))
        return found


def with_sentinel(tokens: Tensor, sentinel: Tensor) -> Tensor:
    """Append one learned token to every board, for indices that mean nothing."""
    return torch.cat([tokens, sentinel.expand(len(tokens), 1, -1)], dim=1)


def take(tokens: Tensor, index: Tensor) -> Tensor:
    """Return the tokens ``[B, M, W]`` with these numbers ``[B, M]``."""
    return tokens.gather(1, index[:, :, None].expand(-1, -1, tokens.shape[-1]))


class GlobalPool(nn.Module):
    """A learned query that turns all global tokens into one vector."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the query and the attention."""
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, config.width))
        self.read = Read(config.width, config.width, config.width, config.heads)

    def forward(self, tokens: Tensor) -> Tensor:
        """Turn ``[B, K, D]`` into ``[B, 1, D]``."""
        found: Tensor = self.read(self.query.expand(len(tokens), 1, -1), tokens, None)
        return found


class DirectDecoder(nn.Module):
    """Combines each action only with the pooled global tokens."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the pool and one residual layer."""
        super().__init__()
        width = config.width
        self.pool = GlobalPool(config)
        self.mix = nn.Sequential(
            nn.LayerNorm(2 * width),
            nn.Linear(2 * width, config.expansion * width),
            nn.GELU(),
            ResidualLinear(config.expansion * width, width, 1),
        )

    def forward(self, actions: Tensor, streams: Streams, inputs: ModelInputs) -> Tensor:
        """Return the final tokens of the actions, ``[B, M, D]``."""
        summary = self.pool(streams.globals).expand_as(actions)
        found: Tensor = actions + self.mix(torch.cat([actions, summary], dim=-1))
        return found


def scorer(width: int) -> nn.Sequential:
    """Return a network from a token to one unbounded number."""
    return nn.Sequential(
        nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1)
    )


class StandardHead(nn.Module):
    """Scores each action alone."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the scorer."""
        super().__init__()
        self.score = scorer(config.width)

    def forward(self, actions: Tensor, globals: Tensor, legal: Tensor) -> QValues:
        """Return the values of ``[B, M, D]`` tokens."""
        return QValues(self.score(actions)[:, :, 0].masked_fill(~legal, 0))


class DuelingHead(nn.Module):
    """Adds the value of the board to the centered advantages of its legal actions."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the pool and both scorers."""
        super().__init__()
        self.pool = GlobalPool(config)
        self.value = scorer(config.width)
        self.advantage = scorer(config.width)

    def forward(self, actions: Tensor, globals: Tensor, legal: Tensor) -> QValues:
        """Return the values of ``[B, M, D]`` tokens."""
        value = self.value(self.pool(globals))[:, :, 0]
        advantage = self.advantage(actions)[:, :, 0].masked_fill(~legal, 0)
        return QValues(center(value, advantage, legal), value[:, 0], advantage)


def center(value: Tensor, advantage: Tensor, legal: Tensor) -> Tensor:
    """Return ``V + A - mean(A)`` over legal actions, and 0 for all others.

    ``value`` is ``[B, 1]``. The mean of the results of a board with actions is its value.
    """
    count = legal.sum(dim=1, keepdim=True).clamp(min=1)
    mean = advantage.masked_fill(~legal, 0).sum(dim=1, keepdim=True) / count
    return (value + advantage - mean).masked_fill(~legal, 0)


def select_greedy(q: Tensor, legal_mask: Tensor) -> Tensor:
    """Return the best legal action of each board, or ``NO_ACTION`` without any.

    The result is an index for ``VectorChessEnv.step``. It must not be used to gather
    values where it is ``NO_ACTION``.
    """
    best = q.masked_fill(~legal_mask, -torch.inf).argmax(dim=1)
    return best.masked_fill(~legal_mask.any(dim=1), NO_ACTION)
