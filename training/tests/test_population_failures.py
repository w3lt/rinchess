"""What happens if a generation fails, is interrupted, or finds something changed."""

import copy
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from population_cases import smoke  # noqa: E402
from rinchess_rl.learning import InvalidNetworkError, LearnerConfig, LearnerInvalidError  # noqa: E402
from rinchess_rl.model import preset  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    CollectionError,
    Population,
    PopulationInvalidError,
    runner,
    smoke_config,
)
from rinchess_rl.population.collect import NetworkActor, collect  # noqa: E402
from rinchess_rl.replay import Source  # noqa: E402

SMALL = preset("tiny", blocks=1)
"""Failures do not depend on the size of a network."""
TWICE: dict[str, Any] = {"model": SMALL, "warmup": 0, "replay_ratio": Fraction(2, 3)}
"""Two updates of each learner in every generation."""


FAILURES: dict[str, Callable[[pytest.MonkeyPatch, Population, BaseException], None]] = {}


def failure(function: Any) -> Any:
    FAILURES[function.__name__] = function
    return function


def raising(error: BaseException) -> Callable[..., Any]:
    def fail(*_: Any, **__: Any) -> Any:
        raise error

    return fail


@failure
def while_planning(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    patch.setattr(runner, "expected_games", raising(error))


@failure
def while_playing(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    calls = iter(range(3))
    original = NetworkActor.values

    def values(actor: Any, observation: Any) -> Any:
        if next(calls, None) is None:
            raise error
        return original(actor, observation)

    patch.setattr(NetworkActor, "values", values)


@failure
def while_verifying(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    patch.setattr(runner, "require_complete", raising(error))


@failure
def after_the_commit(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    original = one._memory.commit

    def commit(*arguments: Any) -> Any:
        original(*arguments)
        raise error

    patch.setattr(one._memory, "commit", commit)


@failure
def in_the_third_learner(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    learner = one.learner("delta")  # The third in order, before its second update.
    original, calls = learner.update, iter(range(1))

    def update(batch: Any) -> Any:
        if next(calls, None) is None:
            raise error
        return original(batch)

    patch.setattr(learner, "update", update)


@failure
def before_publishing(patch: pytest.MonkeyPatch, one: Population, error: BaseException) -> None:
    patch.setattr(runner, "GenerationReport", raising(error))


@pytest.mark.parametrize(
    "error", [RuntimeError("broken"), KeyboardInterrupt()], ids=lambda one: type(one).__name__
)
@pytest.mark.parametrize("name", FAILURES)
def test_a_failed_generation_ends_the_run(name: str, error: BaseException) -> None:
    population = smoke(**TWICE)
    first = population.run_generation()
    document, boundary = first.document, population.boundary
    agents = [population.learner(one).online for one in AGENTS]
    learner = population.learner("alpha")
    exported = population.exported("alpha")
    with pytest.MonkeyPatch.context() as patch:
        FAILURES[name](patch, population, error)
        with pytest.raises(type(error)):
            population.run_generation()
    # The cause is gone, but nothing works any more.
    assert population.problem is not None
    assert type(error).__name__ in population.problem
    for use in (
        population.run_generation,
        lambda: population.exported("alpha"),
        lambda: population.memory,
        lambda: population.learner("beta"),
    ):
        with pytest.raises(PopulationInvalidError, match="not completed"):
            use()
    # Neither do references from before.
    for agent in agents:
        with pytest.raises(InvalidNetworkError):
            agent.state_dict()
    with pytest.raises(LearnerInvalidError):
        _ = learner.online
    # What was published before stays as it was.
    assert population.boundary is boundary
    assert population.boundary.report is first
    assert first.document == document
    assert exported.agent.state_dict()


def test_publishing_after_a_failure_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = mutant(
        runner,
        "self._state = _State(self._state.boundary, self._state.replay, reason)",
        "self._state = _State(self._state.boundary, self._state.replay)",
    )
    population = wrong.Population(smoke_config(model=SMALL), probes=False)
    monkeypatch.setattr(wrong, "GenerationReport", raising(RuntimeError("broken")))
    with pytest.raises(RuntimeError, match="broken"):
        population.run_generation()
    assert population.problem is None  # The tests above would notice this.


def test_an_interruption_after_publishing_loses_nothing() -> None:
    class Interrupted(Population):
        def __setattr__(self, name: str, value: Any) -> None:
            super().__setattr__(name, value)
            if name == "_state" and value.problem is None and value.boundary.report is not None:
                raise KeyboardInterrupt

    population = Interrupted(smoke_config(model=SMALL), probes=False)
    for count in (1, 2):
        with pytest.raises(KeyboardInterrupt):
            population.run_generation()
        # The generation is complete, so the run is as good as without the interruption.
        assert population.problem is None
        assert population.boundary.generation == count - 1
        assert population.exported("alpha").generation == count - 1


@pytest.mark.parametrize("what", ["quota", "learner", "memory", "update"])
def test_changes_between_generations_are_errors(what: str) -> None:
    population = smoke(**TWICE)
    population.run_generation()
    if what == "quota":
        population.config.starts.quotas[Source.RANDOM] = 3  # type: ignore[index]
    elif what == "learner":
        population.learner("beta").config = LearnerConfig(polyak=0.5)
    elif what == "memory":
        population.memory.draw("alpha", 1)
    else:
        learner = population.learner("beta")
        draws = copy.deepcopy(population._memory.streams("beta").draws.state)
        batch = population._memory.materialize(population._memory.draw("beta", 4))
        assert population._memory.streams("beta").draws.state != draws
        learner.update(batch.encode(learner.online))  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"changed|used|updates"):
        population.run_generation()
    assert population.problem is not None


def test_a_network_that_changes_while_it_plays_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    population = smoke(model=SMALL)
    network = population.learner("gamma").online
    original = collect

    def careless(*arguments: Any, **options: Any) -> Any:
        with torch.no_grad():
            next(network.parameters()).add_(1e-3)
        return original(*arguments, **options)

    monkeypatch.setattr(runner, "collect", careless)
    with pytest.raises(RuntimeError, match="a learner was changed"):
        population.run_generation()


def test_a_missing_quota_of_the_plan_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    population = smoke(model=SMALL)
    original = population._planner.plan
    monkeypatch.setattr(population._planner, "plan", lambda *args: original(*args)[:0])
    monkeypatch.setattr(runner, "describe_starts", lambda *_: {})
    with pytest.raises(CollectionError, match="does not have the starts"):
        population.run_generation()
