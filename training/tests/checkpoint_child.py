"""A process that works on managed runs and can be killed at any step.

    python checkpoint_child.py '{"action": "create", "directory": "...", "generations": 2}'

The options are those of ``work``. The profile is always the strict one.
"""

import json
import os
import random
import signal
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from population_cases import EVERYTHING, smoke
from rinchess_rl.checkpoint import Fixture, ManagedRun, use_strict_profile
from rinchess_rl.model import preset
from rinchess_rl.population import runner

SMALL = preset("tiny", blocks=1, width=16)


def fake_schedule(completed: int, snapshot: str) -> list[Fixture]:
    """Ask for two results after the third generation."""
    return [Fixture(snapshot, "fake/1", str(n)) for n in range(2)] if completed == 3 else []


def seed_everything() -> None:
    """Give all global generators the same state in every process. They usually begin anywhere."""
    random.seed(1)
    np.random.seed(2)  # noqa: NPY002
    torch.manual_seed(3)


def die() -> None:
    """End without any chance to clean up."""
    os.kill(os.getpid(), signal.SIGKILL)


def work(
    action: str,
    directory: str,
    generations: int = 0,
    kill: str | None = None,
    has_evaluation: bool = False,
    config: dict[str, Any] | None = None,
) -> None:
    """Create or resume a run, and complete some generations.

    ``kill`` is ``learning gamma`` or the name of a step of ``RunStore``, and applies to the
    last generation, or to the last result if there is an evaluation.
    """
    is_last = False

    def step(name: str) -> None:
        if is_last and name == kill:
            die()

    options: dict[str, Any] = {"workers": 1, "step": step, "reserve": 0}
    if has_evaluation:
        options["schedule"] = fake_schedule
    if action == "create":
        seed_everything()
        found = smoke(**{**EVERYTHING, "model": SMALL}).config
        run = ManagedRun.create(Path(directory), found, is_strict=True, **options)
    else:
        run = ManagedRun.resume(Path(directory), **options)
    learn = runner.Population._learn

    def learn_or_die(self: Any, name: str, *more: Any) -> Any:
        if is_last and kill == "learning gamma" and name == "gamma":
            weight = next(self._learners[name].online.parameters())
            weight.data.zero_()  # As if an update was half done.
            die()
        return learn(self, name, *more)

    runner.Population._learn = learn_or_die  # type: ignore[method-assign, assignment]
    with run:
        finish(run)
        for number in range(generations):
            is_last = number == generations - 1 and not has_evaluation
            run.run_generation()
        for fixture in run.control.pending:
            is_last = len(run.control.pending) == 1
            run.record_result(fixture, {"score": int(fixture.fixture)})


def finish(run: ManagedRun) -> None:
    """Do what an earlier process left."""
    for fixture in run.control.pending:
        run.record_result(fixture, {"score": int(fixture.fixture)})


if __name__ == "__main__":
    use_strict_profile()
    for text in sys.argv[1:]:
        work(**json.loads(text))
