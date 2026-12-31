"""Processes that learn, and misbehave as the environment says. See ``test_population_parallel.py``.

``MISBEHAVIOR`` is the name of a function below, and an agent if it is about one. ``MARKS`` is a
directory in which processes leave files, so that tests wait for events and never for a time.
"""

import os
import signal
import struct
import time
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from rinchess_rl.learning import Learner
from rinchess_rl.population import parallel

module: Any = parallel  # Its functions are replaced here.
usual_perform, usual_as_arrays = parallel.perform, parallel.as_arrays


def mark(name: str) -> None:
    """Say that something has happened, and in which process."""
    path = Path(os.environ["MARKS"]) / name
    path.with_suffix(".new").write_text(str(os.getpid()))
    path.with_suffix(".new").rename(path)


def wait_for(name: str, place: Path | None = None, seconds: float = 60) -> int:
    """Wait for a mark, and return the process that left it."""
    path = (place or Path(os.environ["MARKS"])) / name
    limit = time.monotonic() + seconds
    while not path.exists():
        if time.monotonic() > limit:
            raise TimeoutError(name)
        time.sleep(0.01)
    return int(path.read_text())


def die() -> None:
    """End without any chance to clean up."""
    os.kill(os.getpid(), signal.SIGKILL)


def reverse(_: str) -> None:
    """Finish in the reverse order: everybody waits for the agent behind."""
    order = os.environ["ORDER"].split()

    def perform(task: Any, *more: Any) -> Any:
        result = usual_perform(task, *more)
        name = task.ticket.agent
        if name != order[-1]:
            wait_for(f"done {order[order.index(name) + 1]}")
        mark(f"done {name}")
        return result

    module.perform = perform


def fail(agent: str) -> None:
    """Raise an error for one agent, after another one has returned its state."""

    def perform(task: Any, *more: Any) -> Any:
        if task.ticket.agent == agent:
            wait_for("returned")
            raise ValueError("broken")
        return usual_perform(task, *more)

    module.perform = perform


def wrong(change: str) -> None:
    """Return a result with another ticket, or another number of updates."""
    name, value = change.split("=")

    def perform(task: Any, *more: Any) -> Any:
        result = usual_perform(task, *more)
        if name == "updates":
            return replace(result, state=replace(result.state, updates=int(value)))
        changed: Any = int(value) if value.isdecimal() else value
        return replace(result, ticket=replace(result.ticket, **{name: changed}))

    module.perform = perform


def die_first(_: str) -> None:
    """End before the first task was read."""
    die()


def die_learning(agent: str) -> None:
    """End after one update of an agent."""
    usual = Learner.update

    def perform(task: Any, *more: Any) -> Any:
        def update(self: Any, batch: Any) -> Any:
            found = usual(self, batch)
            if task.ticket.agent == agent:
                die()
            return found

        Learner.update = update  # type: ignore[method-assign]
        return usual_perform(task, *more)

    module.perform = perform


def hang(_: str) -> None:
    """Never finish an update."""

    def perform(task: Any, *_: Any) -> Any:
        mark(f"learning {task.ticket.agent}")
        time.sleep(600)

    module.perform = perform


def slow(_: str) -> None:
    """Take a while for each update, and say so if all of them were made."""
    usual = Learner.update

    def update(self: Any, batch: Any) -> Any:
        mark(f"learning {os.getpid()}")
        time.sleep(0.5)
        return usual(self, batch)

    def as_arrays(state: Any) -> Any:
        mark("finished")
        return usual_as_arrays(state)

    Learner.update = update  # type: ignore[method-assign]
    module.as_arrays = as_arrays


def stubborn(_: str) -> None:
    """Refuse to end after all work was done, also if asked politely."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


class Pipe:
    """A pipe that ends the process in the middle of a message."""

    def __init__(self, pipe: Connection, when: str) -> None:
        self.pipe, self.when = pipe, when

    def recv(self) -> Any:
        """Read a task, or only its beginning."""
        if self.when == "receiving":
            os.read(self.pipe.fileno(), 1000)
            die()
        return self.pipe.recv()

    def send(self, _: Any) -> None:
        """Write the beginning of a result."""
        os.write(self.pipe.fileno(), struct.pack("!i", 1 << 24) + bytes(1000))
        die()


def work(pipe: Any, name: str) -> None:
    """Stand in for ``parallel.work``."""
    kind, _, argument = os.environ["MISBEHAVIOR"].partition(" ")
    mark(f"process {os.getpid()}")
    if kind == "die_with_a_message":
        pipe = Pipe(pipe, argument)
    else:
        globals()[kind](argument)
    parallel.work(pipe, name)
    if kind == "stubborn":
        mark("stubborn")
        time.sleep(600)


def main() -> None:
    """Learn in processes that never finish, until somebody kills this one."""
    from fractions import Fraction

    from checkpoint_child import SMALL
    from rinchess_rl.population import Population, smoke_config

    module.work = work
    config = smoke_config(model=SMALL, warmup=0, replay_ratio=Fraction(4))
    Population(config, probes=False, learners=2).run_generation()


if __name__ == "__main__":
    main()
