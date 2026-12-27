"""Which snapshots and exports exist, as a function of the published history only."""

from collections.abc import Iterable, Mapping
from typing import Protocol

RECOVERY = 3
"""How many of the latest boundaries are kept, with the current one."""
HISTORICAL = 10
"""Every this many generations, all agents are exported for inference, forever."""
MILESTONE = 100
"""Every this many generations, the complete snapshot is kept, forever."""


class Kept(Protocol):
    """What a commit says about its boundary."""

    @property
    def completed(self) -> int:
        """The number of completed generations."""

    @property
    def snapshot_id(self) -> str:
        """The snapshot, which several commits can share."""


def is_historical(completed: int) -> bool:
    """Return whether a boundary gets an export. The initial one never does."""
    return completed > 0 and completed % HISTORICAL == 0


def is_milestone(completed: int) -> bool:
    """Return whether the snapshot of a boundary is kept forever."""
    return completed > 0 and completed % MILESTONE == 0


def retained(
    history: Iterable[Kept], pins: Mapping[str, str], pending: Iterable[str] = ()
) -> dict[str, list[str]]:
    """Return the snapshots to keep, from the oldest one on, each with all of its reasons.

    ``history`` contains all published commits from the oldest one on. Several commits with
    one snapshot, such as those of an evaluation, count as one boundary.
    """
    boundaries = {one.snapshot_id: one.completed for one in history}
    latest = set(list(boundaries)[-RECOVERY:])
    needed = set(pending)
    found = {
        name: [
            reason
            for reason, applies in (
                ("recovery", name in latest),
                ("milestone", is_milestone(completed)),
                (f"pin: {pins.get(name)}", name in pins),
                ("pending work", name in needed),
            )
            if applies
        ]
        for name, completed in boundaries.items()
    }
    return {name: reasons for name, reasons in found.items() if reasons}
