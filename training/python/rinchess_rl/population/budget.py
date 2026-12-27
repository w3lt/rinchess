"""How many updates a generation pays for, in exact arithmetic.

All learners get the same number of updates. For ``S`` new insertions of all ``K`` agents
together, a replay ratio ``p / q``, and batches of ``B`` rows, that is ``p S / (K q B)``. What
is left over is carried to the next generation in units of ``1 / (K q)`` rows per learner, so
nothing is lost and nothing is rounded twice.
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Budget:
    """The exchange rate from insertions to updates. It cannot change during a run."""

    replay_ratio: Fraction
    """Drawn rows for each inserted row, over all agents."""
    batch_size: int
    learners: int

    def __post_init__(self) -> None:
        """Reject what is out of range or not exact."""
        if not isinstance(self.replay_ratio, Fraction) or self.replay_ratio <= 0:
            raise ValueError(f"replay_ratio must be a positive Fraction, not {self.replay_ratio!r}")
        for name in ("batch_size", "learners"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, not {value!r}")

    @property
    def units_per_row(self) -> int:
        """How many units of the carry are one row of one learner."""
        return self.learners * self.replay_ratio.denominator

    @property
    def units_per_step(self) -> int:
        """How many units one update of every learner costs."""
        return self.units_per_row * self.batch_size

    def spend(self, carry: int, insertions: int) -> tuple[int, int]:
        """Return the updates of each learner, and the new carry.

        ``insertions`` are the new ones of all agents together.
        """
        if not 0 <= carry < self.units_per_step:
            raise ValueError(f"the carry {carry} is not in [0, {self.units_per_step})")
        if insertions < 0:
            raise ValueError(f"there cannot be {insertions} insertions")
        return divmod(carry + self.replay_ratio.numerator * insertions, self.units_per_step)

    def rows(self, carry: int) -> Fraction:
        """Return the carry in rows for each learner."""
        return Fraction(carry, self.units_per_row)
