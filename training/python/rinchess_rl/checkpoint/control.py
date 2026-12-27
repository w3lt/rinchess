"""What has to happen before the next generation, and why a run may have been stopped.

This is the interface of ``evaluations``. Nothing here evaluates anything. A fixture is one piece
of work about one snapshot, named by a definition and an identifier that the evaluation chooses.
Pending fixtures are committed together with the snapshot. Each result is committed once, together
with what remains and with a decision to stop.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from rinchess_rl.strict import StateError, items, record, table


class ControlError(RuntimeError):
    """Something is not allowed now, such as another generation while work is pending."""


class ConflictError(ControlError):
    """There already is another result for the same fixture. Only the first one counts."""


@dataclass(frozen=True, slots=True, order=True)
class Fixture:
    """One piece of work, for example a pair of games against one opponent."""

    snapshot: str
    definition: str
    """Everything that defines the evaluation, by a name or a hash that never changes."""
    fixture: str

    def __post_init__(self) -> None:
        """Reject what no record could name."""
        for name in ("snapshot", "definition", "fixture"):
            value = getattr(self, name)
            if type(value) is not str or not 0 < len(value) <= 200 or not value.isprintable():
                raise StateError(f"the {name} of a fixture cannot be {value!r}"[:300])

    def to_record(self) -> dict[str, str]:
        """Return plain data for ``from_record``."""
        return {
            "snapshot": self.snapshot,
            "definition": self.definition,
            "fixture": self.fixture,
        }

    @classmethod
    def from_record(cls, value: Any) -> "Fixture":
        """Read the result of ``to_record``. Raises ``StateError``."""
        found = record(value, "a fixture", snapshot=str, definition=str, fixture=str)
        return _shared(found["snapshot"], found["definition"], found["fixture"])


@lru_cache(maxsize=4096)
def _shared(snapshot: str, definition: str, fixture: str) -> Fixture:
    """Return one object for equal fixtures.

    Every commit of an evaluation repeats all of the work that remains, so a long history would
    otherwise contain each fixture hundreds of times.
    """
    return Fixture(snapshot, definition, fixture)


@dataclass(frozen=True, slots=True)
class Control:
    """The current state. Every commit contains all of it."""

    pending: tuple[Fixture, ...] = ()
    """In ascending order."""
    stop: str | None = None
    """Why the run must not go on, or ``None``."""
    pins: Mapping[str, str] = field(default_factory=dict)
    """Snapshots that must be kept, with the reasons."""

    def __post_init__(self) -> None:
        """Reject work that occurs twice."""
        if list(self.pending) != sorted(set(self.pending)):
            raise StateError("pending work must ascend and occur once")

    def require_ready(self) -> None:
        """Raise ``ControlError`` unless another generation may begin."""
        if self.stop is not None:
            raise ControlError(f"the run was stopped: {self.stop}")
        if self.pending:
            first = self.pending[0]
            raise ControlError(
                f"{len(self.pending)} fixtures are pending, the first one is "
                f"{first.fixture!r} of {first.definition!r} for {first.snapshot}"
            )

    def scheduled(self, work: tuple[Fixture, ...]) -> "Control":
        """Return the state with more work."""
        return replace(self, pending=tuple(sorted((*self.pending, *work))))

    def without(self, done: Fixture) -> "Control":
        """Return the state after a result."""
        return replace(self, pending=tuple(one for one in self.pending if one != done))

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return {
            "pending": [one.to_record() for one in self.pending],
            "stop": self.stop,
            "pins": dict(self.pins),
        }

    @classmethod
    def from_record(cls, value: Any) -> "Control":
        """Read the result of ``to_record``. Raises ``StateError``."""
        found = record(value, "the control", pending=list, stop=(str, type(None)), pins=dict)
        pending = items(found["pending"], "the pending work", dict)
        return cls(
            tuple(Fixture.from_record(one) for one in pending),
            found["stop"],
            table(found["pins"], "the pins", str),
        )
