"""Games between the present agents of a run, for people who want to watch early.

An exhibition belongs to no round. It only reads the run, so it changes no standings, no pending
work, and no training, and it also works between two exports and for runs without an evaluation.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch

from rinchess_rl.checkpoint.branches import verify_snapshot
from rinchess_rl.checkpoint.contestants import frozen_actor
from rinchess_rl.checkpoint.identity import check_identity, evaluation_of
from rinchess_rl.checkpoint.store import RunStore
from rinchess_rl.evaluation.definition import EvaluationDefinition
from rinchess_rl.evaluation.play import Games, play_pairs
from rinchess_rl.evaluation.report import ReportSource, Round, build_report
from rinchess_rl.evaluation.results import PairResult, Side, check_games
from rinchess_rl.evaluation.schedule import Contestant, Pairing, plan_exhibition
from rinchess_rl.population.weights import fingerprint
from rinchess_rl.strict import StateError


def exhibit(
    directory: Path,
    device: torch.device,
    *,
    agents: Sequence[str] | None = None,
    seed: int | None = None,
    sampled: int | None = None,
    workers: int | None = None,
) -> dict[str, bytes]:
    """Play the agents of the current boundary, and return the files of a report.

    ``agents`` are all by default. ``seed`` and ``sampled`` replace those of the protocol.
    """
    with RunStore.read(directory) as store:
        config, head = check_identity(store.identity), store.head
        evaluation, branch = evaluation_of(store.identity), store.branch
        names = tuple(sorted(config.variants if agents is None else agents))
        if unknown := [name for name in names if name not in config.variants]:
            raise StateError(f"there are no agents {unknown}, only {list(config.variants)}")
        if evaluation is None:
            definition = EvaluationDefinition(
                label="exhibition", seed=0, device=device.type, rules=config.rules
            )
        else:
            definition = replace(evaluation.definition, device=device.type)
        if seed is not None:
            definition = replace(definition, seed=seed)
        if sampled is not None:
            definition = replace(definition, sampled=sampled)
        plan = plan_exhibition(head.completed, names, definition)
        _, population = verify_snapshot(store.snapshot(head.snapshot), head.snapshot)
    exported = {name: population.exported(name) for name in names}
    sides = {
        name: Side(
            agent=name,
            completed=head.completed,
            run=config.run,
            export=head.snapshot.id,
            export_sha256=head.snapshot.sha256,
            weights_sha256=fingerprint(one.agent),
            variant=one.variant.name,
            updates=one.updates,
        )
        for name, one in exported.items()
    }
    actors = {
        Contestant(name, head.completed): frozen_actor(
            one.agent, device, definition.rules.perspective
        )
        for name, one in exported.items()
    }
    results: dict[Pairing, PairResult | None] = dict.fromkeys(plan)

    def finished(pairing: Pairing, games: Games) -> None:
        both = (sides[pairing.first.agent], sides[pairing.second.agent])
        results[pairing] = PairResult(
            pairing, definition.name, config.identity(), head.snapshot.id, both, games
        )

    play_pairs(plan, actors, definition, finished, workers=workers)
    check_games([one for one in results.values() if one is not None], definition)
    return build_report(
        ReportSource(
            is_official=False,
            run=config.run,
            branch=branch,
            label=config.label,
            configuration=config.identity(),
            snapshot=head.snapshot.id,
            agents=names,
            definition=definition,
            round=Round(head.completed, results),
        )
    )
