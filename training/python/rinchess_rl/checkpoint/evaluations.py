"""Playing what the evaluation of a stored run still needs.

    boundary with pending pairs -> one commit for each finished pair -> files for people

Contestants always come from published exports and never from the population in memory, so a
round needs nothing but the directory. ``EVALUATION.md`` defines the protocol.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rinchess_rl.checkpoint.contestants import ResultChecker, frozen_actor, load_contestants
from rinchess_rl.checkpoint.reports import write_missing_reports
from rinchess_rl.checkpoint.rounds import (
    fixtures_of,
    has_gap,
    plan_of,
    require_plan,
    require_possible,
)
from rinchess_rl.checkpoint.store import RunStore
from rinchess_rl.evaluation.play import Effort, Games, play_pairs
from rinchess_rl.evaluation.results import PairResult, Side
from rinchess_rl.evaluation.schedule import Contestant, Pairing
from rinchess_rl.population.collect import Actor, Clock
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.telemetry import synchronizer
from rinchess_rl.strict import StateError


@dataclass(slots=True)
class Progress:
    """What one call has done."""

    played: int = 0
    """Pairs that were published."""
    pending: int = 0
    """Pairs that remain."""
    efforts: list[Effort] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    reports: list[Path] = field(default_factory=list)
    """Directories that were written now."""
    warnings: list[str] = field(default_factory=list)


def evaluate_pending(
    checker: ResultChecker,
    device: torch.device,
    *,
    workers: int | None = None,
    may_begin: Callable[[], bool] = lambda: True,
    environment: Mapping[str, Any] | None = None,
) -> Progress:
    """Play what is pending, publish each pair at once, and write the reports that are missing.

    ``may_begin`` is asked before each pair, so somebody can stop in between without losing one.
    An error leaves everything pending that was not published, and nobody has lost because of it.
    """
    store, config, evaluation = checker.store, checker.config, checker.evaluation
    store.require_writer()
    definition, progress = evaluation.definition, Progress()
    require_possible(evaluation, config, device.type)
    head, clock = store.head, Clock(synchronizer(device))
    pending = head.control.pending
    if pending:
        plan = fixtures_of(
            plan_of(evaluation, config, head.completed), definition.name, head.snapshot.id
        )
        require_plan(plan, pending, store.results(), has_gap=has_gap(store, head.completed))
        waiting = set(pending)
        remaining = [pairing for fixture, pairing in plan.items() if fixture in waiting]
        fixtures = {pairing: fixture for fixture, pairing in plan.items()}
        with clock.phase("loading"):
            now = _Side.load(store, config, head.completed, device, definition.rules.perspective)
            checker.sides |= now.sides
        last = time.perf_counter()

        def publish(sides: Mapping[Contestant, Side]) -> Callable[[Pairing, Games], None]:
            def finished(pairing: Pairing, games: Games) -> None:
                nonlocal last
                one, two = pairing.contestants
                result = PairResult(
                    pairing,
                    definition.name,
                    config.identity(),
                    head.snapshot.id,
                    (sides[one], sides[two]),
                    games,
                )
                seconds, last = time.perf_counter() - last, time.perf_counter()
                store.record_result(
                    fixtures[pairing],
                    result.to_document(),
                    telemetry={"seconds": seconds, "environment": dict(environment or {})},
                )
                progress.played += 1

            return finished

        waves: dict[int, list[Pairing]] = {}
        for pairing in remaining:
            waves.setdefault(pairing.second.completed, []).append(pairing)
        # The league has no other contestants. Then one set of earlier selves after the other, so
        # that never more than two sets are on the device.
        for completed in sorted(waves, key=lambda count: (count != head.completed, count)):
            if not may_begin():
                break
            others = _Side({}, {})
            if completed != head.completed:
                with clock.phase("loading"):
                    others = _Side.load(
                        store, config, completed, device, definition.rules.perspective
                    )
                    checker.sides |= others.sides
            effort = play_pairs(
                waves[completed],
                {**now.actors, **others.actors},
                definition,
                publish({**now.sides, **others.sides}),
                may_begin=may_begin,
                workers=workers,
                clock=clock,
            )
            progress.efforts.append(effort)
    progress.pending = len(store.head.control.pending)
    with clock.phase("reports"):
        try:
            progress.reports = write_missing_reports(store, config, evaluation)
        except (OSError, StateError) as error:
            progress.warnings.append(f"the reports can be made again later: {error}")
    progress.seconds = dict(clock.seconds)
    return progress


@dataclass(slots=True)
class _Side:
    """All contestants of one boundary, ready to play."""

    actors: dict[Contestant, Actor]
    sides: dict[Contestant, Side]

    @classmethod
    def load(
        cls,
        store: RunStore,
        config: PopulationConfig,
        completed: int,
        device: torch.device,
        perspective: str,
    ) -> "_Side":
        found = load_contestants(store, config, completed)
        return cls(
            {who: frozen_actor(one.agent, device, perspective) for who, (one, _) in found.items()},
            {who: side for who, (_, side) in found.items()},
        )
