"""Agents from published exports, and whether a result is really theirs."""

import io
from dataclasses import dataclass, field
from typing import Any

import torch

from rinchess_rl.checkpoint.bundle import read_bundle
from rinchess_rl.checkpoint.control import Fixture
from rinchess_rl.checkpoint.records import Commit
from rinchess_rl.checkpoint.rounds import (
    ROUND,
    boundaries,
    fixtures_of,
    has_gap,
    known_export,
    plan_of,
    require_exports,
    require_plan,
    round_document,
)
from rinchess_rl.checkpoint.store import RunStore
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.evaluation.results import PairResult, Side, check_games
from rinchess_rl.evaluation.schedule import Contestant
from rinchess_rl.learning.agent import Agent
from rinchess_rl.population.collect import NetworkActor
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.storage import ExportedAgent, import_state
from rinchess_rl.population.weights import fingerprint
from rinchess_rl.strict import StateError, loads


def load_contestants(
    store: RunStore, config: PopulationConfig, completed: int
) -> dict[Contestant, tuple[ExportedAgent, Side]]:
    """Return all agents of one boundary on the CPU, after everything about them was checked."""
    reference = known_export(store.exported(), completed)
    label = f"the export {reference.id} of C = {completed}"
    try:
        manifest, files = read_bundle(store.export(reference), reference)
        about = loads(files["set.json"], "set.json")
        expected = {
            "completed": completed,
            "generation": completed - 1 if completed else None,
            "run": manifest["run"],
        }
        if wrong := [name for name, value in expected.items() if about.get(name) != value]:
            raise StateError(f"it is another set: {wrong}")
        if manifest["completed"] != completed or about["agents"].keys() != config.variants.keys():
            raise StateError("it has other agents")
        models, found = config.models(), {}
        for name in config.variants:
            state = torch.load(
                io.BytesIO(files[f"{name}.pt"]), map_location="cpu", weights_only=True
            )
            one = import_state(state)
            about_it = (one.name, one.generation, one.updates, one.variant.to_dict())
            if about_it != (name, expected["generation"], about["updates"], about["agents"][name]):
                raise StateError(f"{name}.pt contains {one.name} after {one.updates} updates")
            if one.agent.network.config != models[name]:
                raise StateError(f"{name} has another network than its run")
            side = Side(
                agent=name,
                completed=completed,
                run=manifest["run"],
                export=reference.id,
                export_sha256=reference.sha256,
                weights_sha256=fingerprint(one.agent),
                variant=one.variant.name,
                updates=one.updates,
            )
            found[Contestant(name, completed)] = (one, side)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        raise StateError(f"{label} cannot be used: {error}") from None
    return found


def frozen_actor(agent: Agent, device: torch.device, perspective: str) -> NetworkActor:
    """Return an agent that can only be asked for values."""
    return NetworkActor(agent.to(device).eval().requires_grad_(False), perspective)


# Results


def read_result(
    fixture: Fixture, content: Any, config: PopulationConfig, evaluation: RunEvaluation
) -> PairResult:
    """Return a result after everything was checked that needs no export.

    That is its form, what it is about, and both games by the rules. Raises ``StateError``.
    """
    result = PairResult.from_document(content)
    found = (result.pairing.name, result.snapshot, result.definition, result.configuration)
    names = (fixture.fixture, fixture.snapshot, evaluation.definition.name, config.identity())
    if found != names or fixture.definition != evaluation.definition.name:
        raise StateError(f"the result of {fixture.fixture} is about something else")
    check_games([result], evaluation.definition, workers=1)
    return result


@dataclass(slots=True)
class ResultChecker:
    """Decides whether a result is the one of a fixture. ``record_result`` asks it every time.

    It cannot know whether the networks would really choose these moves, because that would need
    all games to be played again on the same device and in the same batches.
    """

    store: RunStore
    config: PopulationConfig
    evaluation: RunEvaluation
    sides: dict[Contestant, Side] = field(default_factory=dict)
    """Contestants whose exports were read already."""

    def check(self, fixture: Fixture, content: Any) -> PairResult:
        """Return a result, or raise ``StateError`` if anything about it is wrong."""
        result = read_result(fixture, content, self.config, self.evaluation)
        for who, side in zip(result.pairing.contestants, result.sides, strict=True):
            if who not in self.sides:
                found = load_contestants(self.store, self.config, who.completed)
                self.sides |= {one: own for one, (_, own) in found.items()}
            if (expected := self.sides[who]) != side:
                if (side.export, side.export_sha256) != (expected.export, expected.export_sha256):
                    raise StateError(f"{fixture.fixture} was played by agents of another export")
                raise StateError(f"{fixture.fixture} was not played by the exported {who}")
        return result


# Checking


def verify_rounds(store: RunStore, config: PopulationConfig, evaluation: RunEvaluation) -> int:
    """Compare all rounds with their plans, and play all games again. Returns the pairs.

    Results of which a recovered run only knows the hash cannot be checked.
    """
    needed = evaluation.definition.cadence.kept(store.head.completed)
    require_exports(store.directory, store.exported(), needed)
    checker = ResultChecker(store, config, evaluation)
    return sum(_check_round(checker, commit) for commit in boundaries(store).values())


def require_round(checker: ResultChecker) -> None:
    """Raise ``StateError`` if the games of the present boundary cannot be trusted.

    Results are checked before they are published. This finds those that came in another way, so
    that nobody trains on from there.
    """
    completed = checker.store.head.completed
    commit = boundaries(checker.store).get(completed)
    if commit is None:
        return
    try:
        _check_round(checker, commit)
    except StateError as error:
        raise StateError(
            f"the evaluation of C = {completed} cannot be used: {error}. Recover to a boundary "
            "before it"
        ) from None


def _check_round(checker: ResultChecker, commit: Commit) -> int:
    """Compare a round with its plan, and check all of its results. Returns their number."""
    store, config, evaluation = checker.store, checker.config, checker.evaluation
    definition, completed = evaluation.definition, commit.completed
    plan = plan_of(evaluation, config, completed)
    if commit.event.kind == "generation":
        if commit.export is None and definition.cadence.is_exported(completed):
            raise StateError(f"the agents of C = {completed} were not exported")
        current = commit.export.id if commit.export else ""
        expected = round_document(evaluation, config, completed, current, store.exported())
        if store.event(commit).get(ROUND) != expected:
            raise StateError(f"C = {completed} was published with other games than it needs")
    fixtures, results = fixtures_of(plan, definition.name, commit.snapshot.id), store.results()
    own = [one for one in store.head.control.pending if one.snapshot == commit.snapshot.id]
    if commit.event.kind == "recovery" and not own and not fixtures.keys() & results.keys():
        return 0  # The source was a fork that began here, or its results are not known.
    require_plan(fixtures, own, results, has_gap=has_gap(store, completed))
    found = store.stored_results(fixtures)
    for fixture, stored in found.items():
        checker.check(fixture, stored.result)
    return len(found)
