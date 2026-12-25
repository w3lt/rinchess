"""The blocks that relate squares, pieces, pairs of pieces, and global tokens."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.edges import EdgeUpdate, pair_mask
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.layers import CrossAttention, FeedForward, Read, ResidualLinear


@dataclass(frozen=True, slots=True, eq=False)
class Streams:
    """The state between two blocks."""

    board: Tensor
    """``[B, 64, S]``: what is known about each square from the start. Never updated."""
    squares: Tensor
    """``[B, 64, S]``: what the blocks added to ``board``."""
    globals: Tensor
    """``[B, K, D]``."""
    pieces: Tensor | None = None
    """``[B, P, D]``: zero for padding, ``None`` in the baseline."""
    edges: Tensor | None = None
    """``[B, P, P, E]``: zero for padding, ``None`` without states of pairs."""

    @property
    def space(self) -> Tensor:
        """The complete state of the squares, ``[B, 64, S]``."""
        return self.board + self.squares


class GlobalUpdate(nn.Module):
    """The global tokens read every stream, then each other."""

    def __init__(self, config: ModelConfig, sources: Mapping[str, tuple[int, int]]) -> None:
        """Create one attention for each source, given its width and the width of all heads.

        Every source has its own softmax, so many pairs cannot outweigh few pieces.
        """
        super().__init__()
        width, heads, depth = config.width, config.heads, config.blocks
        self.norm = nn.LayerNorm(width)
        self.reads = nn.ModuleDict(
            {name: Read(width, source, inner, heads) for name, (source, inner) in sources.items()}
        )
        self.fuse = ResidualLinear(sum(inner for _, inner in sources.values()), width, depth)
        self.exchange = CrossAttention(width, width, width, heads, depth)
        self.feed = FeedForward(width, config.expansion, depth)

    def forward(
        self, tokens: Tensor, sources: Mapping[str, tuple[Tensor, Tensor | None]]
    ) -> Tensor:
        """Return the new global tokens. ``sources`` contains tokens and their masks."""
        query = self.norm(tokens)
        found = [read(query, *sources[name]) for name, read in self.reads.items()]
        tokens = tokens + self.fuse(torch.cat(found, dim=-1))
        tokens = tokens + self.exchange(tokens, tokens, None)
        result: Tensor = tokens + self.feed(tokens)
        return result


class SquareBlock(nn.Module):
    """A block of the baseline: attention between all squares, occupied or not."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the layers."""
        super().__init__()
        width, heads, depth = config.square_width, config.heads, config.blocks
        self.attention = CrossAttention(width, width, width, heads, depth)
        # Both directions of a pair, as for pieces. A constant would change nothing.
        self.bias = PairBias(config.relation_channels, heads) if config.explicit_bias else None
        self.feed = FeedForward(width, config.expansion, depth)
        self.read = GlobalUpdate(config, {"squares": (width, config.width)})
        self.feedback = (
            CrossAttention(width, config.width, width, heads, depth)
            if config.global_feedback
            else None
        )

    def forward(self, streams: Streams, inputs: ModelInputs) -> Streams:
        """Return the state after this block."""
        board, squares = streams.board, streams.squares
        bias = None
        if self.bias is not None:
            assert inputs.square_to_square is not None
            bias = self.bias(inputs.square_to_square)
        space = board + squares
        squares = squares + self.attention(space, space, None, bias)
        squares = squares + self.feed(board + squares)
        tokens = self.read(streams.globals, {"squares": (board + squares, None)})
        if self.feedback is not None:
            squares = squares + self.feedback(board + squares, tokens, None)
        return Streams(board, squares, tokens)


class RelationalBlock(nn.Module):
    """Pairs change first. Then pieces read pieces, squares pieces, and pieces squares."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the layers that this configuration uses."""
        super().__init__()
        width, square, heads = config.width, config.square_width, config.heads
        depth, channels = config.blocks, config.relation_channels
        explicit = config.explicit_bias
        sources = {"pieces": (width, width), "squares": (square, width)}

        self.edge_update: EdgeUpdate | None = None
        if config.dynamic_edges:
            self.edge_update = EdgeUpdate(config)
            self.edge_norm = nn.LayerNorm(config.edge_width)
            self.edge_bias = PairBias(config.edge_width, heads)
            sources["edges"] = (config.edge_width, config.edge_read_width)

        self.piece_attention = CrossAttention(width, width, width, heads, depth)
        self.piece_bias = PairBias(channels, heads) if explicit else None
        self.piece_feed = FeedForward(width, config.expansion, depth)

        self.influence = CrossAttention(square, width, square, heads, depth)
        self.influence_bias = nn.Linear(channels, heads, bias=False) if explicit else None
        self.square_feed = FeedForward(square, config.expansion, depth)

        self.inspection = CrossAttention(width, square, width, heads, depth)
        self.inspection_bias = nn.Linear(channels, heads, bias=False) if explicit else None

        self.read = GlobalUpdate(config, sources)
        self.piece_feedback = self.square_feedback = None
        if config.global_feedback:
            self.piece_feedback = CrossAttention(width, width, width, heads, depth)
            self.square_feedback = CrossAttention(square, width, square, heads, depth)

    def forward(self, streams: Streams, inputs: ModelInputs) -> Streams:
        """Return the state after this block."""
        assert streams.pieces is not None
        mask = inputs.piece_mask
        exists = mask[:, :, None]
        board, squares, pieces = streams.board, streams.squares, streams.pieces

        # These still see the pieces and the global tokens of the previous block.
        edges = streams.edges
        if self.edge_update is not None:
            edges = self.edge_update(edges, pieces, streams.globals, mask)

        bias = None if self.piece_bias is None else self.piece_bias(inputs.piece_to_piece)
        if self.edge_update is not None:
            learned = self.edge_bias(self.edge_norm(edges))
            bias = learned if bias is None else bias + learned
        pieces = pieces + self.piece_attention(pieces, pieces, mask, bias) * exists
        pieces = pieces + self.piece_feed(pieces) * exists

        # The features always lead from the piece to the square, whoever reads.
        bias = None
        if self.influence_bias is not None:
            bias = self.influence_bias(inputs.piece_to_square).permute(0, 3, 2, 1)
        squares = squares + self.influence(board + squares, pieces, mask, bias)
        squares = squares + self.square_feed(board + squares)

        bias = None
        if self.inspection_bias is not None:
            bias = self.inspection_bias(inputs.piece_to_square).permute(0, 3, 1, 2)
        pieces = pieces + self.inspection(pieces, board + squares, None, bias) * exists

        sources: dict[str, tuple[Tensor, Tensor | None]] = {
            "pieces": (pieces, mask),
            "squares": (board + squares, None),
        }
        if edges is not None:
            sources["edges"] = (edges.flatten(1, 2), pair_mask(mask).flatten(1))
        tokens = self.read(streams.globals, sources)
        if self.piece_feedback is not None and self.square_feedback is not None:
            pieces = pieces + self.piece_feedback(pieces, tokens, None) * exists
            squares = squares + self.square_feedback(board + squares, tokens, None)
        return Streams(board, squares, tokens, pieces, edges)


class PairBias(nn.Module):
    """Logits for attention between tokens of one kind from features of ordered pairs.

    If ``i`` reads ``j``, both the features of ``i -> j`` and of ``j -> i`` count. For
    attacks this tells an attacker from its target.
    """

    def __init__(self, channels: int, heads: int) -> None:
        """Create one projection for both directions."""
        super().__init__()
        self.project = nn.Linear(channels, 2 * heads, bias=False)

    def forward(self, pairs: Tensor) -> Tensor:
        """Turn ``[B, N, N, C]`` into ``[B, heads, N, N]``, the reader first."""
        forward, backward = self.project(pairs).permute(0, 3, 1, 2).chunk(2, dim=1)
        found: Tensor = forward + backward.transpose(2, 3)
        return found
