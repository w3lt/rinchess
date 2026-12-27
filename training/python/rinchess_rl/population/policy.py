"""From values to actions: how much an agent explores, and how one action is drawn.

    p(a) = (1 - epsilon) * softmax((Q - max Q) / T)[a] + epsilon / N        over N legal actions

Everything here is computed in FP64 on the CPU from values that a network has already
returned. So for equal values, a choice does not depend on the device, the slot, or the batch.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np
from numpy.typing import NDArray

SAMPLER_VERSION = 1
"""The meaning of the random numbers of a player, and the rule that turns one into an action."""


@dataclass(frozen=True, slots=True)
class Exploration:
    """How an agent chooses during one generation."""

    epsilon: float
    """The share of uniform choices, from 0 to 1."""
    temperature: float
    """That of the softmax. Positive."""

    def __post_init__(self) -> None:
        """Reject what gives no distribution."""
        if not (isfinite(self.epsilon) and 0 <= self.epsilon <= 1):
            raise ValueError(f"epsilon must be from 0 to 1, not {self.epsilon!r}")
        if not (isfinite(self.temperature) and self.temperature > 0):
            raise ValueError(f"the temperature must be positive, not {self.temperature!r}")


@dataclass(frozen=True, slots=True)
class Schedule:
    """Exploration that depends on the number of successful updates.

    Both numbers are interpolated linearly between the knots, each on its own, and keep their
    last values.
    """

    name: str
    knots: tuple[tuple[int, Exploration], ...]

    def __post_init__(self) -> None:
        """Reject knots without an order."""
        updates = [update for update, _ in self.knots]
        if not updates or updates[0] != 0 or updates != sorted(set(updates)):
            raise ValueError(f"knots must ascend from update 0, not {updates}")

    def at(self, updates: int) -> Exploration:
        """Return the exploration after this many successful updates."""
        if updates < 0:
            raise ValueError(f"there cannot be {updates} updates")
        for (left, low), (right, high) in zip(self.knots, self.knots[1:], strict=False):
            if left <= updates < right:
                share = (updates - left) / (right - left)
                return Exploration(
                    low.epsilon + share * (high.epsilon - low.epsilon),
                    low.temperature + share * (high.temperature - low.temperature),
                )
        return self.knots[-1][1]

    def to_dict(self) -> dict[str, Any]:
        """Return the name and all knots, for JSON and files."""
        knots = [[update, one.epsilon, one.temperature] for update, one in self.knots]
        return {"name": self.name, "knots": knots}


def schedule(name: str, *knots: tuple[int, float, float]) -> Schedule:
    """Return a schedule from rows of updates, epsilon, and temperature."""
    return Schedule(name, tuple((update, Exploration(e, t)) for update, e, t in knots))


def action_probabilities(
    q: NDArray[np.floating[Any]], legal: NDArray[np.bool_], explorations: Sequence[Exploration]
) -> NDArray[np.float64]:
    """Return ``[B, M]`` probabilities, exactly 0 for illegal actions.

    There is one ``Exploration`` for each row. Padding may contain anything. Raises
    ``ValueError`` if a row has no legal action or a legal value that is not finite.
    """
    if q.shape != legal.shape or q.ndim != 2 or len(explorations) != len(q):
        raise ValueError(f"shapes {q.shape} and {legal.shape} for {len(explorations)} rows")
    count = legal.sum(axis=1, keepdims=True)
    if not count.all():
        raise ValueError(f"rows {np.flatnonzero(count[:, 0] == 0).tolist()} have no legal action")
    if not np.isfinite(q[legal]).all():
        raise ValueError("a legal action has a value that is not finite")
    epsilon = np.array([[one.epsilon] for one in explorations])
    temperature = np.array([[one.temperature] for one in explorations])
    values = np.where(legal, q, -np.inf).astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):  # Then a weight is 0, which is right.
        weights = np.exp((values - values.max(axis=1, keepdims=True)) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    found: NDArray[np.float64] = np.where(legal, (1 - epsilon) * weights + epsilon / count, 0.0)
    if not (np.isfinite(found).all() and (abs(found.sum(axis=1) - 1) < 1e-9).all()):
        raise ValueError("the probabilities of a row do not add up to 1")
    return found


def choose(probabilities: NDArray[np.float64], draw: float) -> int:
    """Return the first action whose cumulative probability is greater than ``draw``.

    ``draw`` is uniform in ``[0, 1)``. Because the bound is strict, an action without any
    probability is never chosen, also not for 0. If rounding keeps the sum of all at or below
    ``draw``, the last action with a positive probability is chosen.
    """
    if not 0 <= draw < 1:
        raise ValueError(f"the draw must be in [0, 1), not {draw!r}")
    cumulative = np.cumsum(probabilities)
    index = int(np.searchsorted(cumulative, draw, side="right"))
    if index < len(cumulative):
        return index
    return int(np.flatnonzero(probabilities)[-1])
