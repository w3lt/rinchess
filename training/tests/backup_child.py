"""A process that makes a backup of a run and is killed at some step.

python backup_child.py <run> <backups> <step> <count>
"""

import sys
from pathlib import Path

from checkpoint_child import die
from rinchess_rl.checkpoint import Backups, RunStore


def main(run: str, place: str, kill: str, kill_at: str) -> None:
    """Continue the backups, and die at the given occurrence of a step."""
    count = 0

    def step(name: str) -> None:
        nonlocal count
        count += name == kill
        if name == kill and count == int(kill_at):
            die()

    with RunStore.open(Path(run), reserve=0) as store:
        backups = Backups(Path(place), step=step)
        backups.attach(store)
        backups.save(store)


if __name__ == "__main__":
    main(*sys.argv[1:])
