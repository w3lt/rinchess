"""Exact targets, written down by hand and independent of the implementation.

Each function takes a module with ``legal_argmax``, ``select_values``, and
``negamax_targets``, so that the same cases can judge deliberately broken copies.
"""

from collections.abc import Callable
from types import ModuleType

import torch
from torch import Tensor


def target(
    module: ModuleType,
    reward: float = 0.0,
    online: list[float] | None = None,
    frozen: list[float] | None = None,
    legal: list[bool] | None = None,
    is_truncated: bool = False,
) -> float:
    """Return the target of one transition, which is terminal without successor values."""
    is_terminal = online is None
    following = torch.zeros(0)
    if online is not None and frozen is not None:
        mask = torch.tensor([legal or [True] * len(online)])
        following = module.select_values(torch.tensor([online]), torch.tensor([frozen]), mask)
    found: Tensor = module.negamax_targets(
        torch.tensor([reward]),
        torch.tensor([is_terminal]),
        torch.tensor([is_truncated]),
        following,
    )
    assert found.shape == (1,)
    return found.item()


def expect(found: float, expected: float) -> None:
    """Compare up to the rounding of FP32."""
    assert abs(found - expected) < 1e-6, f"{found} instead of {expected}"


def mate(module: ModuleType) -> None:
    """Reward a win of the actor, which has no successor."""
    expect(target(module, reward=1.0), 1.0)


def rule_draw(module: ModuleType) -> None:
    """Value a draw by rule or by a valid claim."""
    expect(target(module), 0.0)


def double_q(module: ModuleType) -> None:
    """Let the online network choose and the target network value the choice."""
    expect(target(module, online=[0.8, 0.2], frozen=[-0.4, 0.9]), 0.4)


def cutoff(module: ModuleType) -> None:
    """Count the last observation before the reset, where the value is 0.6."""
    expect(target(module, online=[0.5, 0.1], frozen=[0.6, 0.0], is_truncated=True), -0.6)


def negative_values(module: ModuleType) -> None:
    """Ignore padding, which is 0 and more than all legal values."""
    legal = [True, True, False]
    expect(target(module, online=[-0.4, -0.2, 0.0], frozen=[-0.1, -0.7, 0.0], legal=legal), 0.7)


def clamped(module: ModuleType) -> None:
    """Keep targets between a loss and a win."""
    expect(target(module, online=[0.1], frozen=[1.3]), -1.0)
    expect(target(module, online=[0.1], frozen=[-1.3]), 1.0)


CASES: dict[str, Callable[[ModuleType], None]] = {
    case.__name__: case for case in (mate, rule_draw, double_q, cutoff, negative_values, clamped)
}
