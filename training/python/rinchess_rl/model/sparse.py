"""Attention with weights that can be exactly zero.

Entmax-1.5 of logits ``z``, with ``x = (z - max z) / 2``, is

    p[i] = max(x[i] - tau, 0) ** 2        where tau makes the sum of p equal to 1.

A softmax gives every square some weight. Here, squares that are clearly worse than the best
one get none, neither in the result nor in the gradient. That makes nothing faster, because
the result is still a dense tensor.
"""

from typing import Any

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


def entmax15(logits: Tensor) -> Tensor:
    """Return the weights along the last dimension. They add up to 1."""
    found: Tensor = _Entmax15.apply(logits)
    return found


def threshold(shifted: Tensor) -> Tensor:
    """Return ``tau`` for each row of ``x``, whose largest number is 0. ``[..., 1]``.

    For the ``k`` largest numbers with mean ``m`` and variance ``v``, the only candidate is
    ``m - sqrt(1 / k - v)``. The right ``k`` is the largest one whose smallest number is above
    its candidate.

    The weight of the maximum is ``tau ** 2`` and at most 1, so ``tau`` is at least -1, and
    numbers up to -1 have no weight. Replacing them by -1 therefore changes nothing, and it
    keeps the running sums exact, however large the gaps between the logits are.
    """
    ordered = shifted.clamp(min=-1).sort(dim=-1, descending=True).values
    size = torch.arange(1, shifted.shape[-1] + 1, device=shifted.device, dtype=shifted.dtype)
    mean = ordered.cumsum(dim=-1) / size
    variance = ordered.square().cumsum(dim=-1) / size - mean.square()
    # Without a solution, the candidate becomes the mean. The smallest number is not above it, so
    # such a k is not chosen. With all numbers at -1 included, the candidate is exactly -1, so
    # rounding could choose them, although they have no weight.
    candidates = mean - (1 / size - variance).clamp(min=0).sqrt()
    is_inside = (ordered > candidates) & (ordered > -1)
    support = (is_inside * size).amax(dim=-1, keepdim=True).clamp(min=1)
    return candidates.gather(-1, support.long() - 1)


class _Entmax15(torch.autograd.Function):
    """The weights, and their gradient from the result alone.

    With ``s = sqrt(p)``, the derivative of ``p`` is ``diag(s) - s s^T / sum(s)``. Going back
    through the selection of the support is neither needed nor safe, because roots of discarded
    candidates have infinite derivatives.
    """

    @staticmethod
    def forward(ctx: Any, logits: Tensor) -> Tensor:
        shifted = (logits - logits.amax(dim=-1, keepdim=True)) / 2
        tau = threshold(shifted)
        # In this order, what is not a number stays visible.
        root = torch.where(shifted <= tau, 0, shifted - tau)
        ctx.save_for_backward(root)
        found: Tensor = root.square()
        return found

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, gradient: Tensor) -> Tensor:
        (root,) = ctx.saved_tensors
        weighted: Tensor = (root * gradient).sum(dim=-1, keepdim=True) / root.sum(
            dim=-1, keepdim=True
        )
        found: Tensor = root * (gradient - weighted)
        return found


def scaled_logits(query: Tensor, key: Tensor, bias: Tensor | None) -> Tensor:
    """Return ``Q K^T / sqrt(width) + bias``, ``[B, heads, N, keys]``, as in ``attend``."""
    logits = query @ key.transpose(-2, -1) / query.shape[-1] ** 0.5
    found: Tensor = logits if bias is None else logits + bias
    return found


def attend_sparsely(query: Tensor, key: Tensor, value: Tensor, bias: Tensor | None) -> Tensor:
    """Return the values weighted by ``entmax15``. Every key is allowed."""
    return entmax15(scaled_logits(query, key, bias)) @ value
