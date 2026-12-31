"""A process that trains and evaluates a small run, and can be killed at any step.

    python evaluation_child.py '{"action": "create", "directory": "...", "completed": 2}'

Every kind of round happens within four generations. The process always has the strict profile, but
only a run with ``is_strict`` demands it from everybody who resumes it.
"""

import json
import random
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from checkpoint_child import die, seed_everything
from eight_cases import small8
from rinchess_rl.checkpoint import ManagedRun, contestants, reports, use_strict_profile
from rinchess_rl.evaluation import Cadence, RunEvaluation, smoke_evaluation
from rinchess_rl.population.collect import NetworkActor
from rinchess_rl.replay import GameRules

RULES = GameRules(draw_policy="auto", max_plies=4, perspective="actor", history=8)
CHANGES: dict[str, Any] = {"rules": RULES, "warmup": 60, "batch_size": 4}
"""Agents learn from the second generation on."""


def protocol(limit: int = 4, **changes: Any) -> RunEvaluation:
    """Return the protocol of the pilot with every number of generations divided by 25.

    A league would then be at C = 0.4, so it is at every second one.
    """
    values: dict[str, Any] = {"cadence": Cadence(2, 1, 4), "rules": RULES, "sampled_plies": 2}
    return RunEvaluation(smoke_evaluation(**(values | changes)), limit)


class Greedy(NetworkActor):
    """A contestant that takes random numbers from all global generators."""

    def values(self, observation: Any) -> Any:
        """Return the usual values."""
        random.random()
        np.random.standard_normal()  # noqa: NPY002
        torch.randn(1)
        return super().values(observation)


def work(
    action: str,
    directory: str,
    completed: int,
    kill: str | None = None,
    kill_at: int = 0,
    results: int | None = None,
    has_evaluation: bool = True,
    is_greedy: bool = False,
    is_strict: bool = False,
) -> None:
    """Create or resume a run, and go on until ``completed`` generations are evaluated.

    ``kill`` is the name of a step of ``RunStore`` and applies to publication ``kill_at`` of this
    process, or ``report`` for the report of the last round. ``results`` pauses the last round after
    so many pairs.
    """
    count = -1

    def step(name: str) -> None:
        nonlocal count
        count += name == "begin"
        if name == kill and count == kill_at:
            die()

    if is_greedy:
        setattr(contestants, "NetworkActor", Greedy)  # noqa: B010
    options: dict[str, Any] = {"workers": 1, "step": step, "reserve": 0}
    if action == "create":
        seed_everything()
        evaluation = protocol() if has_evaluation else None
        run = ManagedRun.create(
            Path(directory),
            small8(**CHANGES),
            is_strict=is_strict,
            probes=False,
            evaluation=evaluation,
            **options,
        )
    else:
        run = ManagedRun.resume(Path(directory), **options)
    write = reports._write_report

    def write_or_die(*arguments: Any) -> None:
        if run.completed == completed and kill == "report":
            die()
        write(*arguments)

    setattr(reports, "_write_report", write_or_die)  # noqa: B010
    with run:
        while True:
            if has_evaluation:
                run.evaluate(limited(results) if run.completed == completed else lambda: True)
            if run.completed >= completed:
                break
            run.run_generation()


def limited(count: int | None) -> Callable[[], bool]:
    """Return a clock that says yes so many times."""
    asked = 0

    def may_begin() -> bool:
        nonlocal asked
        asked += 1
        return count is None or asked <= count

    return may_begin


if __name__ == "__main__":
    use_strict_profile()
    for text in sys.argv[1:]:
        work(**json.loads(text))
