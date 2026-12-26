"""Sizes of activations and gradients, to find what is dead or explodes.

These numbers describe the computation. They say nothing about what a network learned.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn

from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.network import QNetwork


@dataclass(frozen=True, slots=True)
class LayerReport:
    """One module that owns parameters."""

    parameters: int
    activation_rms: float
    """Root of the mean square of the output, padding included. NaN if it never ran."""
    activation_max: float
    gradient_norm: float
    """Of all parameters together. NaN if one has no gradient."""

    @property
    def is_healthy(self) -> bool:
        """Whether everything ran, is finite, and got a gradient that is not zero."""
        numbers = (self.activation_rms, self.activation_max, self.gradient_norm)
        return all(map(math.isfinite, numbers)) and self.gradient_norm > 0


def probe_loss(q: Tensor, legal_mask: Tensor) -> Tensor:
    """Return a scalar that weighs the legal actions of a board differently.

    Equal weights would hide the advantages of the dueling head, whose mean is zero.
    """
    weight = 1 + torch.arange(q.shape[1], device=q.device, dtype=q.dtype) % 7
    return (q * weight * legal_mask).sum() / legal_mask.sum().clamp(min=1)


def diagnose(
    model: QNetwork,
    inputs: ModelInputs,
    loss: Callable[[Tensor, Tensor], Tensor] = probe_loss,
) -> dict[str, LayerReport]:
    """Run a forward and a backward pass and describe every module with parameters.

    The gradients of the model are zero afterwards, and its parameters are unchanged.
    """
    sizes: dict[str, tuple[Tensor, Tensor]] = {}

    def record(name: str, _module: nn.Module, _inputs: Any, output: Any) -> None:
        if isinstance(output, Tensor):
            found = output.detach()
            sizes[name] = (found.square().mean().sqrt(), found.abs().max())

    owned = {
        name: list(module.parameters(recurse=False))
        for name, module in model.named_modules()
        if next(module.parameters(recurse=False), None) is not None
    }
    handles = [
        model.get_submodule(name).register_forward_hook(partial(record, name)) for name in owned
    ]
    model.zero_grad(set_to_none=True)
    try:
        value: Any = loss(model(inputs), inputs.legal_mask)
        value.backward()
        reports = {}
        for name, parameters in owned.items():
            gradients = [p.grad for p in parameters if p.grad is not None]
            norm = math.nan
            if len(gradients) == len(parameters):
                norm = torch.stack([g.square().sum() for g in gradients]).sum().sqrt().item()
            rms, largest = (
                (size.item() for size in sizes[name]) if name in sizes else (math.nan,) * 2
            )
            count = sum(p.numel() for p in parameters)
            reports[name] = LayerReport(count, rms, largest, norm)
    finally:
        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)
    return reports
