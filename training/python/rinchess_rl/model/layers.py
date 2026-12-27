"""Attention, feed-forward layers, and their initialization."""

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from rinchess_rl.model.sparse import attend_sparsely


class ResidualLinear(nn.Linear):
    """The last layer of a residual branch, which starts smaller in deeper networks."""

    def __init__(self, inputs: int, outputs: int, depth: int) -> None:
        """Create a layer for one of ``depth`` consecutive blocks."""
        super().__init__(inputs, outputs)
        self.depth = depth


def initialize(network: nn.Module) -> None:
    """Set all parameters once. The order of modules and the seed decide the values."""
    for module in network.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            module.reset_parameters()
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, ResidualLinear):
            with torch.no_grad():
                module.weight.mul_(1 / math.sqrt(2 * module.depth))
        for parameter in module.parameters(recurse=False):
            if not isinstance(module, (nn.Linear, nn.LayerNorm, nn.Embedding)):
                # Learned tokens that belong to a module directly.
                nn.init.normal_(parameter, std=0.02)


class FeedForward(nn.Sequential):
    """A residual branch for each token alone, normalized first."""

    def __init__(self, width: int, expansion: int, depth: int) -> None:
        """Create the branch without the addition."""
        super().__init__(
            nn.LayerNorm(width),
            nn.Linear(width, expansion * width),
            nn.GELU(),
            ResidualLinear(expansion * width, width, depth),
        )


def split_heads(tensor: Tensor, heads: int) -> Tensor:
    """Turn ``[B, N, W]`` into ``[B, heads, N, W / heads]``."""
    batch, tokens, width = tensor.shape
    return tensor.reshape(batch, tokens, heads, width // heads).transpose(1, 2)


def join_heads(tensor: Tensor) -> Tensor:
    """Turn ``[B, heads, N, W / heads]`` into ``[B, N, W]``."""
    return tensor.transpose(1, 2).flatten(2)


def attend(
    query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None, bias: Tensor | None = None
) -> Tensor:
    """Return the softmax-weighted values, or zero where no key is allowed.

    All have the shape ``[B, heads, N, width]``. ``mask`` is true for allowed keys and,
    like ``bias``, which is added to the logits, broadcasts to ``[B, heads, N, keys]``.
    """
    if mask is None:
        return functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)
    some = mask.any(dim=-1, keepdim=True)
    # A softmax over nothing is undefined, also in the backward pass. Such rows see
    # everything, and their results are discarded.
    allowed = mask | ~some
    if bias is None:
        found = functional.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
    else:
        logits = bias.masked_fill(~allowed, -torch.inf)
        found = functional.scaled_dot_product_attention(query, key, value, attn_mask=logits)
    return found * some


class Source(nn.Module):
    """Normalized keys and values of tokens, which many queries can share."""

    def __init__(self, width: int, inner: int, heads: int) -> None:
        """Create projections from ``width`` to ``inner`` for all heads together."""
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        # The bias of a key adds the same to all logits of a query and does nothing.
        self.key = nn.Linear(width, inner, bias=False)
        self.value = nn.Linear(width, inner)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        """Return keys and values, ``[B, heads, N, inner / heads]``."""
        tokens = self.norm(tokens)
        key, value = self.key(tokens), self.value(tokens)
        return split_heads(key, self.heads), split_heads(value, self.heads)


class Read(nn.Module):
    """Attention from normalized queries to one kind of tokens, without an output layer."""

    def __init__(
        self, query_width: int, source_width: int, inner: int, heads: int, is_sparse: bool = False
    ) -> None:
        """Create projections to ``inner`` for all heads together.

        ``is_sparse`` weighs the tokens with ``entmax15`` and changes no parameter.
        """
        super().__init__()
        self.heads = heads
        self.is_sparse = is_sparse
        self.query = nn.Linear(query_width, inner)
        self.source = Source(source_width, inner, heads)

    def read(
        self,
        query: Tensor,
        source: tuple[Tensor, Tensor],
        mask: Tensor | None,
        bias: Tensor | None = None,
    ) -> Tensor:
        """Return ``[B, N, inner]``. ``mask`` is ``[B, keys]`` and true for tokens that exist."""
        heads = split_heads(self.query(query), self.heads)
        if self.is_sparse:
            if mask is not None:
                raise ValueError("sparse attention is only defined if all tokens exist")
            return join_heads(attend_sparsely(heads, *source, bias))
        allowed = None if mask is None else mask[:, None, None, :]
        return join_heads(attend(heads, *source, allowed, bias))

    def forward(
        self, query: Tensor, tokens: Tensor, mask: Tensor | None, bias: Tensor | None = None
    ) -> Tensor:
        """Return what each query reads from the tokens, ``[B, N, inner]``."""
        return self.read(query, self.source(tokens), mask, bias)


class CrossAttention(nn.Module):
    """A residual branch: normalize, read one kind of tokens, and project back."""

    def __init__(
        self,
        query_width: int,
        source_width: int,
        inner: int,
        heads: int,
        depth: int,
        is_sparse: bool = False,
    ) -> None:
        """Create the branch without the addition."""
        super().__init__()
        self.norm = nn.LayerNorm(query_width)
        self.attention = Read(query_width, source_width, inner, heads, is_sparse)
        self.output = ResidualLinear(inner, query_width, depth)

    def forward(
        self, query: Tensor, tokens: Tensor, mask: Tensor | None, bias: Tensor | None = None
    ) -> Tensor:
        """Return the change of each query, ``[B, N, query_width]``."""
        found: Tensor = self.output(self.attention(self.norm(query), tokens, mask, bias))
        return found


def maybe_checkpoint(is_enabled: bool, function: Callable[..., Any], *arguments: Any) -> Any:
    """Call a function, and if enabled forget its activations until the backward pass."""
    if not (is_enabled and torch.is_grad_enabled()):
        return function(*arguments)
    # Nothing here is random, so no random state has to be restored.
    return checkpoint(function, *arguments, use_reentrant=False, preserve_rng_state=False)
