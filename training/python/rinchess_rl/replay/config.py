"""How much a replay memory keeps, and how it is drawn from."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayConfig:
    """What each agent retains, and how it samples. The defaults are those of the pilot."""

    recent_capacity: int = 200_000
    """The number of the latest transitions."""
    historical_capacity: int = 50_000
    """The size of the uniform sample of everything that is not recent any more. 0 for none."""
    recent_probability: float = 0.8
    """How likely a draw is from the recent tier, if both have rows."""
    alpha: float = 1.0
    """From 0, where all games of a tier are equally likely, to 1, where all rows are."""

    def __post_init__(self) -> None:
        """Reject what is out of range."""
        if self.recent_capacity < 1:
            raise ValueError(f"recent_capacity must be positive, not {self.recent_capacity}")
        if self.historical_capacity < 0:
            raise ValueError(
                f"historical_capacity must not be negative, not {self.historical_capacity}"
            )
        for name in ("recent_probability", "alpha"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0 <= value <= 1):
                raise ValueError(f"{name} must be from 0 to 1, not {value!r}")
