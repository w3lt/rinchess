"""A population that was captured and restored goes on as if nothing had happened."""

import copy
import json
from collections.abc import Callable
from dataclasses import fields, replace
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from population_cases import EVERYTHING, different, smoke, without_times  # noqa: E402
from rinchess_rl.learning import LearnerConfig  # noqa: E402
from rinchess_rl.model import preset  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    ALL_FREE,
    Ancestor,
    Boundary,
    Population,
    PopulationConfig,
    PopulationInvalidError,
    PopulationState,
    config,
    runner,
    smoke_config,
)
from rinchess_rl.population.policy import schedule  # noqa: E402
from rinchess_rl.population.state import parse_game  # noqa: E402
from rinchess_rl.population.telemetry import describe_play  # noqa: E402
from rinchess_rl.population.variants import VARIANTS, Variant  # noqa: E402
from rinchess_rl.replay import GameRules, ReplayConfig, Source, StartConfig  # noqa: E402
from rinchess_rl.replay.state import renamed  # noqa: E402
from rinchess_rl.replay.storage import pack, unpack  # noqa: E402
from rinchess_rl.strict import StateError, dumps, loads  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

SMALL = preset("tiny", blocks=1)
CARRY: dict[str, Any] = {"model": SMALL, "warmup": 0, "replay_ratio": Fraction(1, 5)}
"""The first two generations have (steps, carry) = (0, 96) and (1, 32)."""


def restored(state: PopulationState, module: Any = runner) -> Any:
    return module.Population.restored(state, probes=False)


@pytest.fixture(scope="module")
def played() -> PopulationState:
    """Two generations that paid, with all sources of starts and full tiers."""
    count = torch.get_num_threads()
    torch.set_num_threads(1)  # Comes before the fixture of a test, but is compared with it.
    population = smoke(**EVERYTHING)
    for _ in range(3):
        population.run_generation()
    torch.set_num_threads(count)
    return population.capture()


# Continuation


@pytest.mark.parametrize("before", [0, 1, 2, 3])
def test_a_restored_smoke_run_continues_bit_for_bit(before: int) -> None:
    """Around the threshold of 40 rows: 0, 24, 48, and 72 insertions of each agent."""
    usual = smoke(model=SMALL)
    for _ in range(before):
        usual.run_generation()
    saved = usual.capture()
    one = restored(saved)
    assert different(one.capture(), saved) == []
    assert one.boundary == usual.boundary
    for _ in range(2):
        two, three = one.run_generation(), usual.run_generation()
        assert without_times(two) == without_times(three)
        assert different(one.capture(), usual.capture()) == []
    assert usual.boundary.updates == max(0, before + 1)


def test_everything_that_a_memory_can_contain_is_restored(played: PopulationState) -> None:
    games = played.memory.games().values()
    assert any(one.start.lineage for one in games)
    assert min(one.replacements for one in played.memory.members.values()) > 0
    one, two = restored(played), restored(played)
    control = smoke(**EVERYTHING)
    for _ in range(4):
        last = control.run_generation()
    for again in (one, two):
        assert without_times(again.run_generation()) == without_times(last)
        assert different(again.capture(), control.capture()) == []


def test_the_carry_is_restored() -> None:
    population = smoke(**CARRY)
    found = []
    for _ in range(4):
        report = population.run_generation()
        found.append((report.steps, report.carry))
        population = restored(population.capture())
    assert found == [(0, 96), (1, 32), (0, 128), (1, 64)]


def test_capturing_changes_nothing() -> None:
    usual, watched = smoke(model=SMALL, warmup=0), smoke(model=SMALL, warmup=0)
    for _ in range(2):
        watched.capture()
        assert without_times(usual.run_generation()) == without_times(watched.run_generation())
    state = torch.random.get_rng_state()
    first, second = watched.capture(), watched.capture()
    assert different(first, second) == []
    restored(first)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert different(first, usual.capture()) == []


def test_a_capture_is_independent(played: PopulationState) -> None:
    one = restored(played)
    saved = one.capture()
    one.run_generation()
    assert different(saved, played) == []
    assert different(one.capture(), played) != []


# What cannot be captured


def test_only_a_healthy_boundary_is_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    population = smoke(model=SMALL)
    original = describe_play

    def during(*arguments: Any) -> Any:
        with pytest.raises(PopulationInvalidError, match="is running"):
            population.capture()
        return original(*arguments)

    monkeypatch.setattr(runner, "describe_play", during)
    population.run_generation()
    population.capture()
    population.abandon("the disk is full")
    for use in (population.capture, population.run_generation):
        with pytest.raises(PopulationInvalidError, match="disk is full"):
            use()


@pytest.mark.parametrize("what", ["quota", "learner", "draw", "view", "update", "gradient"])
def test_a_boundary_that_somebody_used_is_not_captured(what: str) -> None:
    population = smoke(model=SMALL, warmup=0)
    population.run_generation()
    if what == "quota":
        population.config.starts.quotas[Source.RANDOM] = 3  # type: ignore[index]
    elif what == "learner":
        population.learner("beta").config = LearnerConfig(polyak=0.5)
    elif what == "draw":
        population.memory.draw("alpha", 1).release()
    elif what == "view":
        view = population.memory.freeze(1)
    elif what == "update":
        population.learner("beta").updates += 1
    else:
        weight = next(population.learner("beta").online.parameters())
        weight.grad = torch.zeros_like(weight)
    with pytest.raises((RuntimeError, StateError), match=r"changed|used|updates|released|applied"):
        population.capture()
    if what == "view":
        view.release()
        population.capture()


# Contradictions


def on_boundary(**changes: Any) -> Callable[[PopulationState], PopulationState]:
    return lambda state: replace(state, boundary=replace(state.boundary, **changes))


def on_memory(**changes: Any) -> Callable[[PopulationState], PopulationState]:
    return lambda state: replace(state, memory=replace(state.memory, **changes))


def swapped(state: PopulationState) -> PopulationState:
    learners = dict(state.learners)
    learners["alpha"], learners["delta"] = learners["delta"], learners["alpha"]
    return replace(state, learners=learners)


def renumbered(state: PopulationState) -> PopulationState:
    """Close the gaps between the numbers of the games, in all columns alike."""
    origin = Population(state.config, probes=False).memory.origin
    document, arrays = pack(state.memory, origin)
    old = arrays["game/serial"]
    for name in arrays:
        if name.endswith("/serials"):
            arrays[name] = np.searchsorted(old, arrays[name]).astype("<i8")
    arrays["game/serial"] = np.arange(len(old), dtype="<i8")
    return replace(state, memory=unpack(document, arrays, origin))


def with_report(edit: Callable[[Any], Any]) -> Callable[[PopulationState], PopulationState]:
    def change(state: PopulationState) -> PopulationState:
        report = state.boundary.report
        assert report is not None
        document = report.to_dict()
        edit(document)
        report = replace(report, document=json.dumps(document))
        return replace(state, boundary=replace(state.boundary, report=report))

    return change


def other_configuration(**changes: Any) -> Callable[[PopulationState], PopulationState]:
    return lambda state: replace(state, config=replace(state.config, **changes))


def undrawn(state: PopulationState) -> PopulationState:
    drawn: dict[str, Any] = dict(state.memory.drawn) | {"alpha": {}}
    return replace(state, memory=replace(state.memory, drawn=drawn))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (on_boundary(carry=0), "carry"),
        (on_boundary(carry=10**6), "not in"),
        (on_boundary(updates=2), "updates"),
        (on_boundary(generation=1), "after generation 2"),
        (on_boundary(first_eligible=1), "eligible insertions|contradicts"),
        (on_boundary(first_eligible=None), "first eligible"),
        (on_boundary(eligible_insertions=5), "do not fit"),
        (on_boundary(mateless=1), "without a mate"),
        (on_boundary(first_mate="x/0/alpha+beta/0/0"), "another run"),
        (on_boundary(report=None), "insertions of the warm-up"),
        (on_memory(serial=10**6), "games in 3 generations"),
        (renumbered, "serial number"),
        (undrawn, "do not fit"),
        (with_report(lambda d: d.update(run="other")), "contradicts the state: .'run'"),
        (with_report(lambda d: d["budget"].pop("carry_in")), "damaged"),
        (with_report(lambda d: d["budget"].update(carry_in=3)), "does not add up"),
        (with_report(lambda d: d["budget"]["cumulative_insertions"].update(alpha=1)), "totals"),
        (with_report(lambda d: d["agents"]["beta"].update(memory={})), "other counts"),
        (other_configuration(run="other"), "another run"),
        (other_configuration(seed=8), "another run, seed"),
        (other_configuration(batch_size=4), "drew|carry|do not fit"),
        (other_configuration(warmup=10**6), "first eligible"),
        (other_configuration(replay=ReplayConfig()), "recent rows"),
        (other_configuration(replay_ratio=Fraction(1, 6)), "do not fit"),
        (other_configuration(learner=LearnerConfig(polyak=0.5)), "configuration"),
        (other_configuration(variants=ALL_FREE), "configuration"),
        (lambda s: replace(s, learners={}), "set of agents"),
        (lambda s: replace(s, ancestry=(Ancestor("a", "b", 9),)), "ancestors"),
        (lambda s: replace(s, ancestry=(Ancestor("smoke", "b", 1),)), "own ancestor"),
        (lambda s: replace(s, ancestry=(Ancestor("a", "b", 3),)), "contradicts"),
        (lambda s: replace(s, memory=renamed(s.memory, "x")), "another run"),
    ],
)
def test_parts_that_contradict_each_other_are_errors(
    played: PopulationState,
    change: Callable[[PopulationState], PopulationState],
    message: str,
) -> None:
    with pytest.raises(StateError, match=message):
        restored(change(played))


def test_learners_of_other_networks_are_errors(played: PopulationState) -> None:
    networks = copy.deepcopy(dict(played.networks))
    networks["beta"]["target"]["configuration"]["gated_sum"] = "scaled"
    with pytest.raises(StateError, match="other classes or configurations"):
        restored(replace(played, networks=networks))
    # Equal shapes, so only their contents tell alpha and delta apart: a file must name them.
    assert different(restored(swapped(played)).capture(), played) != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("            ancestry=self._ancestry,\n", ""),
        ("_State(state.boundary, population", "_State(replace(state.boundary), population"),
    ],
)
def test_the_fields_of_a_state_are_known(old: str, new: str) -> None:
    """The mutants are valid programs. The names below are what a file has to contain."""
    mutant(runner, old, new)
    assert [f.name for f in fields(PopulationState)] == [
        "config", "boundary", "memory", "learners", "networks", "ancestry",
    ]  # fmt: skip
    assert [f.name for f in fields(Boundary)] == [
        "generation", "carry", "updates", "first_eligible", "eligible_insertions", "mateless",
        "first_mate", "report",
    ]  # fmt: skip


def test_names_of_games_can_be_read() -> None:
    found = parse_game("a/run/12/alpha+beta/3/1")
    assert str(found) == "a/run/12/alpha+beta/3/1"
    assert (found.run, found.generation) == ("a/run", 12)
    for wrong in ("", "a/1/2/3/4", "a/x/alpha+beta/0/0", "a/1/alpha+beta/0/2", "1/alpha+beta/0/0"):
        with pytest.raises(StateError, match="no name of a game"):
            parse_game(wrong)


# Configurations

UNUSUAL = PopulationConfig(
    run="a/b ü",
    seed=2**64 - 1,
    label="x",
    variants=dict(ALL_FREE) | {"delta": Variant("own", schedule=schedule("s", (0, 0.1, 1 / 3)))},
    model=preset("small", action_chunk=7, checkpoint=True, influence_heads=(2, 3, 3)),
    rules=GameRules("explicit", 17, "actor", 8),
    starts=StartConfig(quotas={Source.REVERSE: 0, Source.RANDOM: 2}, buckets=((2, 3, 1),)),
    replay=ReplayConfig(recent_capacity=3, historical_capacity=0, alpha=0.1),
    learner=LearnerConfig(first_rate=1e-9, betas=(0.1, 0.2), warmup=3),
    replay_ratio=Fraction(10**20, 3),
    mateless_limit=9,
)


@pytest.mark.parametrize(
    "original",
    [smoke_config(), PopulationConfig(run="pilot", seed=0), UNUSUAL],
    ids=lambda c: c.run,
)
def test_a_configuration_survives_a_file(original: PopulationConfig) -> None:
    text = dumps(original.to_record())
    found = PopulationConfig.from_record(loads(text))
    assert found == original
    assert found.identity() == original.identity()
    assert found.digest() == original.digest()
    assert dumps(found.to_record()) == text


def test_every_choice_is_a_part_of_the_identity() -> None:
    usual = smoke_config()
    changes = {
        "run": "x", "seed": 1, "label": "x", "variants": ALL_FREE,
        "model": preset("tiny", action_chunk=3), "rules": GameRules("auto", 5, "actor", 8),
        "starts": StartConfig(attempts=1), "replay": ReplayConfig(),
        "learner": LearnerConfig(warmup=1), "warmup": 1, "batch_size": 1,
        "replay_ratio": Fraction(2), "slots": 1,
        "inference_batch": 1, "mateless_limit": 1,
    }  # fmt: skip
    # A tournament also needs other agents, and has tests of its own.
    assert {*changes, "tournament"} == {one.name for one in fields(PopulationConfig)}
    names = {replace(usual, **{key: value}).identity() for key, value in changes.items()}  # type: ignore[arg-type]
    assert len(names | {usual.identity()}) == len(changes) + 1


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("version",), 2),
        (("sampler",), 9),
        (("seed",), "0"),
        (("seed",), True),
        (("warmup",), 1.0),
        (("replay_ratio",), {"numerator": 2, "denominator": 6}),
        (("replay_ratio",), {"numerator": 1, "denominator": 0}),
        (("replay_ratio",), 0.5),
        (("model", "width"), 65),
        (("model", "explicit_bias"), 1),
        (("model", "new"), 1),
        (("rules", "perspective"), "absolute"),
        (("rules", "max_plies"), "4"),
        (("starts", "quotas"), {"unknown": 1}),
        (("starts", "buckets"), [[1, 2]]),
        (("starts", "attempts"), 0),
        (("replay", "alpha"), 2.0),
        (("learner", "betas"), [0.9]),
        (("learner", "polyak"), None),
        (("variants", "alpha", "version"), 2),
        (("variants", "alpha", "schedule", "knots"), [[1, 1.0, 1.0]]),
        (("variants", "alpha", "gated_sum"), "other"),
        (("variants", "alpha"), None),
        (("extra",), 1),
    ],
)
def test_a_damaged_configuration_is_an_error(path: tuple[str, ...], value: Any) -> None:
    found = copy.deepcopy(smoke_config().to_record())
    owner = found
    for key in path[:-1]:
        owner = owner[key]
    owner[path[-1]] = value
    with pytest.raises(StateError):
        PopulationConfig.from_record(found)
    with pytest.raises(StateError):
        PopulationConfig.from_record(None)


def test_strict_json() -> None:
    assert loads(b'{"b":1,"a":[1.5,null]}') == {"a": [1.5, None], "b": 1}
    for wrong in (
        b'{"a":1,"a":2}',
        b"[NaN]",
        b"[1e999]",
        b"[-Infinity]",
        b"{",
        b"\xff",
        b"[" * 10**5,
    ):
        with pytest.raises(StateError):
            loads(wrong)
    with pytest.raises(ValueError, match="JSON"):
        dumps([float("nan")])


def test_a_change_of_the_schedule_alone_is_known() -> None:
    free = VARIANTS["free"]
    assert free.can_become(VARIANTS["exploratory"])
    assert not free.can_become(VARIANTS["relational"])
    assert not free.can_become(VARIANTS["spatial"])
    assert all(Variant.from_dict(one.to_dict()) == one for one in VARIANTS.values())
    assert set(AGENTS) == set(smoke_config().variants)
    assert config.POPULATION_VERSION == 1
