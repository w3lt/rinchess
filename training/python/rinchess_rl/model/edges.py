"""The state of ordered pairs of pieces, and how it changes."""

import torch
from torch import Tensor, nn

from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.layers import CrossAttention, ResidualLinear


def pair_mask(mask: Tensor) -> Tensor:
    """Return ``[B, P, P, 1]``: whether both pieces of a pair exist."""
    return (mask[:, :, None] & mask[:, None, :])[..., None]


def compose(first: Tensor, second: Tensor, count: Tensor) -> Tensor:
    """Return the sum over ``k`` of ``first[i, k] * second[k, j]``, divided by a scale.

    Both are ``[B, P, P, E]`` and zero for pairs with padding. ``count`` is the number of
    pieces of each board, and the scale is its square root. The channels do not mix, so
    this is one product of matrices for each. It needs no memory for triples of pieces.
    """
    product = first.permute(0, 3, 1, 2) @ second.permute(0, 3, 1, 2)
    scale = count.clamp(min=1).to(product.dtype).sqrt()
    return product.permute(0, 2, 3, 1) / scale[:, None, None, None]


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


class NodeUpdate(nn.Module):
    """What a pair learns from its own state and from both of its pieces."""

    def __init__(self, config: ModelConfig) -> None:
        """Create different projections for the source and the target."""
        super().__init__()
        width = config.edge_width
        self.piece_norm = nn.LayerNorm(config.width)
        self.source = nn.Linear(config.width, width)
        self.target = nn.Linear(config.width, width, bias=False)
        self.mix = nn.Sequential(
            nn.Linear(width, config.expansion * width),
            nn.GELU(),
            ResidualLinear(config.expansion * width, width, config.blocks),
        )

    def forward(self, edges: Tensor, pieces: Tensor) -> Tensor:
        """Return the change of ``[B, P, P, E]`` normalized pairs."""
        pieces = self.piece_norm(pieces)
        source, target = self.source(pieces), self.target(pieces)
        found: Tensor = self.mix(edges + source[:, :, None] + target[:, None, :])
        return found


class Composition(nn.Module):
    """What the pair ``i -> j`` learns from all pairs ``i -> k`` and ``k -> j``."""

    def __init__(self, config: ModelConfig) -> None:
        """Create different projections for the first and the second pair."""
        super().__init__()
        width = config.edge_width
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(width, width)
        self.output = ResidualLinear(width, width, config.blocks)

    def forward(self, edges: Tensor, mask: Tensor) -> Tensor:
        """Return the change of ``[B, P, P, E]`` normalized pairs."""
        pairs = pair_mask(mask)
        found = compose(self.first(edges) * pairs, self.second(edges) * pairs, mask.sum(dim=1))
        change: Tensor = self.output(found)
        return change


class EdgeUpdate(nn.Module):
    """Adds up to three changes, all computed from the state before this block."""

    def __init__(self, config: ModelConfig) -> None:
        """Create the parts that this configuration uses."""
        super().__init__()
        width = config.edge_width
        self.norm = nn.LayerNorm(width)
        self.nodes = NodeUpdate(config) if config.edge_nodes else None
        self.composition = Composition(config) if config.edge_composition else None
        self.feedback = (
            CrossAttention(width, config.width, width, config.heads, config.blocks)
            if config.edge_feedback
            else None
        )

    def forward(self, edges: Tensor, pieces: Tensor, globals: Tensor, mask: Tensor) -> Tensor:
        """Return the new pairs, zero where a piece does not exist."""
        normalized = self.norm(edges)
        change = torch.zeros_like(edges)
        if self.nodes is not None:
            change = change + self.nodes(normalized, pieces)
        if self.composition is not None:
            change = change + self.composition(normalized, mask)
        if self.feedback is not None:
            found = self.feedback(edges.flatten(1, 2), globals, None)
            change = change + found.view_as(edges)
        return (edges + change) * pair_mask(mask)
