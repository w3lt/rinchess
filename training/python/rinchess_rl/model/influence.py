"""How pieces write to the 64 squares."""

import torch
from torch import Tensor, nn

from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.layers import ResidualLinear, attend, join_heads, split_heads


class Influence(nn.Module):
    """Every square reads the pieces, in groups of heads that see different ones.

    The heads of a group see all, only own, or only opposing pieces. Head ``n`` of the own
    group and head ``n`` of the opposing group share all parameters up to the output layer,
    so they apply one relation to both sides.

    A softmax gives the *mean* of what is relevant. The gated sum also tells *how much* of
    it there is: it grows with the root of the number of equal pieces, or with their number if
    ``gated_sum`` is ``plain``.
    """

    def __init__(self, config: ModelConfig) -> None:
        """Create the parameters of the different heads."""
        super().__init__()
        everyone, own, _ = config.influence_heads
        self.everyone, self.paired = everyone, own
        self.distinct = everyone + own
        square, piece = config.square_width, config.width
        inner = square // config.heads * self.distinct
        self.square_norm = nn.LayerNorm(square)
        self.piece_norm = nn.LayerNorm(piece)
        self.query = nn.Linear(square, inner)
        self.key = nn.Linear(piece, inner, bias=False)
        self.value = nn.Linear(piece, inner)
        channels = config.relation_channels if config.explicit_bias else 0
        self.bias = nn.Linear(channels, self.distinct, bias=False) if channels else None
        self.has_gates = config.gated_influence
        self.is_scaled = config.gated_sum == "scaled"
        if self.has_gates:
            self.gate_query = nn.Linear(square, inner)
            # Here a constant matters, because nothing is normalized over the pieces.
            self.gate_key = nn.Linear(piece, inner)
            self.gate_value = nn.Linear(piece, inner)
            self.gate_bias = nn.Linear(channels, self.distinct) if channels else None
        self.output = ResidualLinear((1 + self.has_gates) * square, square, config.blocks)

    def forward(
        self, squares: Tensor, pieces: Tensor, groups: Tensor, relations: Tensor | None
    ) -> Tensor:
        """Return the change of each square, ``[B, 64, S]``.

        ``groups`` is the result of ``side_masks``, and ``relations`` contains the features
        from each piece to each square, ``[B, P, 64, C]``.
        """
        parts = self.parts(squares, pieces, groups, relations)
        change: Tensor = self.output(torch.cat([join_heads(part) for part in parts], dim=-1))
        return change

    def parts(
        self, squares: Tensor, pieces: Tensor, groups: Tensor, relations: Tensor | None
    ) -> list[Tensor]:
        """Return the mean and, with gates, the sum before the output layer.

        Both are ``[B, heads, 64, S / heads]``. The arguments are those of ``forward``.
        """
        squares, pieces = self.square_norm(squares), self.piece_norm(pieces)
        masks = self._per_head(groups)
        bias = None if self.bias is None else self._share(to_logits(self.bias(relations)))
        query, key, value = (
            self._share(split_heads(tensor, self.distinct))
            for tensor in (self.query(squares), self.key(pieces), self.value(pieces))
        )
        found = [attend(query, key, value, masks, bias)]
        if self.has_gates:
            query, key, value = (
                split_heads(tensor, self.distinct)
                for tensor in (
                    self.gate_query(squares),
                    self.gate_key(pieces),
                    self.gate_value(pieces),
                )
            )
            logits = query @ key.transpose(2, 3) / query.shape[-1] ** 0.5
            if self.gate_bias is not None:
                logits = logits + to_logits(self.gate_bias(relations))
            logits, value = self._share(logits), self._share(value)
            found.append(gated_sum(logits, value, masks, self.is_scaled))
        return found

    def _share(self, heads: Tensor) -> Tensor:
        """Turn ``[B, distinct, ...]`` into ``[B, heads, ...]`` by repeating the paired ones."""
        if not self.paired:
            return heads
        return torch.cat([heads, heads[:, self.everyone :]], dim=1)

    def _per_head(self, groups: Tensor) -> Tensor:
        """Turn ``[B, 3, P]`` into ``[B, heads, 1, P]``."""
        sizes = (self.everyone, self.paired, self.paired)
        parts = [groups[:, n : n + 1].expand(-1, size, -1) for n, size in enumerate(sizes)]
        return torch.cat(parts, dim=1)[:, :, None]


def side_masks(codes: Tensor, mask: Tensor) -> Tensor:
    """Return which pieces are visible to each group: all, own, opposing. ``[B, 3, P]``."""
    own = codes <= 6
    return torch.stack([mask, mask & own, mask & ~own], dim=1)


def to_logits(projected: Tensor) -> Tensor:
    """Turn ``[B, P, 64, heads]`` into ``[B, heads, 64, P]``: squares read pieces."""
    return projected.permute(0, 3, 2, 1)


def gated_sum(logits: Tensor, value: Tensor, mask: Tensor, is_scaled: bool = True) -> Tensor:
    """Return the sum of values, each with its own weight between 0 and 1.

    If it is scaled, the sum is divided by the root of the number of allowed pieces, so it grows
    with the number of pieces but not proportionally. Without any, it is 0.
    """
    total = (logits.sigmoid() * mask) @ value
    if not is_scaled:
        return total
    count = mask.sum(dim=-1, keepdim=True).clamp(min=1)
    return total / count.to(value.dtype).sqrt()
