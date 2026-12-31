"""Complete generations of eight real networks: accounting, isolation, and failures."""

import itertools
from dataclasses import replace
from fractions import Fraction
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from eight_cases import IDS, population8, real8, small8  # noqa: E402
from mutants import mutant  # noqa: E402
from population_cases import different, without_times  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    EIGHT_FREE,
    Population,
    PopulationConfig,
    PopulationInvalidError,
    manifest,
    pilot8_config,
    runner,
    smoke8_config,
    state,
)
from rinchess_rl.population import collect as collect_module  # noqa: E402
from rinchess_rl.population.collect import collect  # noqa: E402
from rinchess_rl.population.weights import fingerprint, require_separate  # noqa: E402
from rinchess_rl.replay import Source  # noqa: E402
from rinchess_rl.strict import StateError  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

PAID: dict[str, Any] = {"warmup": 0, "replay_ratio": Fraction(1, 2)}
"""448 insertions pay for three updates of each instance."""


def prints(population: Population) -> dict[str, tuple[str, str]]:
    return {
        name: (fingerprint(learner.online), fingerprint(learner.target))
        for name in IDS
        for learner in [population.learner(name)]
    }


def test_four_generations_of_the_specification(monkeypatch: pytest.MonkeyPatch) -> None:
    population = Population(smoke8_config())  # The real networks, with their diagnostics.
    actors_of, original = [], collect

    def watched(games: Any, actors: Any, *args: Any, **options: Any) -> Any:
        before = {name: fingerprint(actor.agent) for name, actor in actors.items()}
        assert options["slots"] == 16
        found = original(games, actors, *args, **options)
        assert before == {name: fingerprint(actor.agent) for name, actor in actors.items()}
        actors_of.append(before)
        return found

    monkeypatch.setattr(runner, "collect", watched)
    boundaries, reports = [prints(population)], []
    for _ in range(4):
        reports.append(population.run_generation())
        boundaries.append(prints(population))
    assert [(one.steps, one.carry) for one in reports] == [(0, 0), (1, 128), (1, 256), (2, 64)]
    assert [one.insertions for one in reports] == [448] * 4
    assert [one.is_eligible for one in reports] == [False, True, True, True]
    assert (population.boundary.updates, population.boundary.first_eligible) == (4, 1)
    assert 4 * 8 * 5 * 8 + 64 == population.boundary.eligible_insertions == 3 * 448
    # Later collections use what was learned, and no earlier one.
    for actors, boundary in zip(actors_of, boundaries, strict=False):
        assert actors == {name: online for name, (online, _) in boundary.items()}
    assert boundaries[0] == boundaries[1]
    assert len({online for online, _ in boundaries[0].values()}) == 8
    for old, new in itertools.pairwise(boundaries[1:]):
        for name in IDS:
            assert old[name][0] != new[name][0]
            assert old[name][1] != new[name][1]
    for number, report in enumerate(reports):
        found = report.to_dict()
        assert (found["label"], found["games"]["games"], found["games"]["plies"]) == (
            "smoke8", 56, 224,
        )  # fmt: skip
        assert found["budget"]["cumulative_insertions"] == dict.fromkeys(IDS, 56 * (number + 1))
        assert found["budget"]["carry_units_per_row"] == 40
        assert len(found["tournament"]["pairs"]) == 28
        for name in IDS:
            agent = found["agents"][name]
            assert (agent["family"], agent["replica"]) == (name[:-1], int(name[-1]))
            assert agent["appearances"] == {"white": 7, "black": 7}
            assert agent["opponents"] == {
                other: {"white": 1, "black": 1, "plies": 8} for other in IDS if other != name
            }
            assert (agent["insertions"], agent["plies"]) == (56, 56)
            assert agent["learning"].get("samples", 0) == 8 * report.steps
            assert agent["seconds"]["inference"] > 0
            assert (agent["seconds"]["learning"] > 0) == (report.steps > 0)
        spent = sum(one["seconds"]["inference"] for one in found["agents"].values())
        assert spent == pytest.approx(found["seconds"]["inference"])
    probes = reports[-1].to_dict()["probes"]
    assert set(probes["architecture"]) == set(IDS)
    assert {key: one["agents"] for key, one in probes["greedy"].items()} == {
        "alpha1+delta1": ["alpha1", "delta1"],
        "alpha2+delta2": ["alpha2", "delta2"],
    }


def test_the_real_schedule_takes_turns() -> None:
    population = population8(real8())
    found = [population.run_generation().to_dict() for _ in range(2)]
    for generation, report in enumerate(found):
        assert report["games"]["games"] == 560
        assert set(report["games"]["games_of_pairs"].values()) == {20}
        pairs = report["tournament"]["pairs"]
        letters = [one["quotas"] for one in pairs.values()]
        assert (letters.count("A"), letters.count("B")) == (14, 14)
        assert pairs["alpha1+alpha2"]["quotas"] == "AB"[generation]
        assert pairs["beta1+beta2"]["quotas"] == "BA"[generation]
        agent = report["agents"]["alpha1"]
        assert agent["pairs_by_quotas"] == [{"A": 4, "B": 3}, {"A": 3, "B": 4}][generation]
        assert agent["starts"]["requested"] == {
            "standard": 28, "random": 18 - generation, "capture-biased": 10 + generation,
            "alternative": 7, "reverse": 7,
        }  # fmt: skip
        assert sum(agent["starts"]["realized"].values()) == 70
        assert agent["appearances"] == {"white": 70, "black": 70}
        assert sum(one["plies"] for one in agent["opponents"].values()) == agent["insertions"]
        everything = {name: report["agents"][name]["insertions"] for name in IDS}
        assert sum(everything.values()) == 2 * report["games"]["plies"]
    assert found[0]["agents"]["alpha1"]["starts"]["fallbacks"] == {
        "no possible parent": 7, "no mate that is long enough": 7,
    }  # fmt: skip
    assert found[1]["agents"]["alpha1"]["starts"]["realized"]["alternative"] > 0
    assert found[1]["budget"]["completed_steps_per_learner"] > 0


# Isolation


def test_siblings_share_nothing() -> None:
    population = population8(small8(**PAID))
    population.run_generation()
    learners = {name: population.learner(name) for name in IDS}
    require_separate(learners)
    owners: dict[int, str] = {}
    for name, learner in learners.items():
        moments = [v for one in learner.optimizer.state.values() for v in one.values()]
        tensors = [*learner.online.state_dict().values(), *learner.target.state_dict().values()]
        places = {t.untyped_storage().data_ptr() for t in (*tensors, *moments)}
        assert len(places) > 100
        assert all(owners.setdefault(place, name) == name for place in places)
    for kind in ("draws", "reservoir"):
        states = {getattr(population.memory.streams(name), kind).state for name in IDS}
        assert len(states) == 8
    one, two = (dict(learners[name].online.named_parameters()) for name in ("beta1", "beta2"))
    key = next(iter(one))
    two[key].data = one[key].data
    with pytest.raises(RuntimeError, match="shares memory"):
        population.run_generation()


def test_siblings_choose_by_random_numbers_of_their_own(monkeypatch: pytest.MonkeyPatch) -> None:
    """In their common games, the name of the family would give both players one sequence."""
    used, original = set(), collect_module.play_stream

    def watched(seed: int, game: Any, agent: str) -> Any:
        used.add((game, agent))
        return original(seed, game, agent)

    monkeypatch.setattr(collect_module, "play_stream", watched)
    population = population8(small8())
    population.run_generation()
    games = {one.id for one in population._memory.capture().games().values()}
    assert used == {(game, name) for game in games for name in game.pair}
    common = [game for game in games if game.pair == ("alpha1", "alpha2")]
    assert len(common) == 2
    first = {original(0, game, name).state for game in common for name in game.pair}
    assert len(first) == 4


def test_a_shared_optimizer_state_is_found() -> None:
    population = population8(small8(**PAID))
    population.run_generation()
    one, two = (population.learner(name).optimizer.state for name in ("alpha1", "alpha2"))
    next(iter(two.values()))["exp_avg"] = next(iter(one.values()))["exp_avg"]
    with pytest.raises(RuntimeError, match="alpha2 moments shares memory with alpha1 moments"):
        population.capture()


@pytest.mark.parametrize("variants", [None, EIGHT_FREE], ids=["templates", "free"])
def test_only_the_updated_instance_changes(variants: Any) -> None:
    changes = {} if variants is None else {"variants": variants}
    population = population8(small8(**changes))
    assert len({online for online, _ in prints(population).values()}) == 8
    population.run_generation()
    before, streams = prints(population), population.memory.state()["agents"]
    expected = population8(population.config)
    expected.run_generation()
    learner, memory = population.learner("alpha1"), population.memory
    draws = memory.draw("alpha1", 8)
    learner.update(memory.materialize(draws).encode(learner.online))  # type: ignore[arg-type]
    after = prints(population)
    assert after.pop("alpha1") != before.pop("alpha1")
    assert after == before
    now = memory.state()["agents"]
    assert now.pop("alpha1") != streams.pop("alpha1")
    assert now == streams
    assert memory.draw("alpha2", 32).ids == expected.memory.draw("alpha2", 32).ids


def test_seeds_by_family_would_be_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names of the family instead of the instance would give both siblings one network."""
    original = PopulationConfig.initial_seeds

    def by_family(self: Any) -> dict[str, int]:
        seeds = original(self)
        return {name: seeds[f"{name[:-1]}1"] for name in seeds}

    monkeypatch.setattr(PopulationConfig, "initial_seeds", by_family)
    population = population8(small8())
    assert len({online for online, _ in prints(population).values()}) < 8


def test_both_players_and_nobody_else_get_all_rows() -> None:
    population = population8(small8())
    population.run_generation()
    games = population._memory.capture().games()
    assert len(games) == 56
    for name in IDS:
        recent = population.memory.tiers(name).recent
        expected = [(n, ply) for n, e in games.items() if name in e.id.pair for ply in range(4)]
        assert list(zip(recent.serials, recent.plies, strict=True)) == expected
        assert len(expected) == 56


def test_the_order_of_the_learners_changes_nothing() -> None:
    one, two = population8(small8(**PAID)), population8(small8(**PAID))
    for _ in range(2):
        first, second = one.run_generation(), two.run_generation(order=IDS[::-1])
        assert without_times(first) == without_times(second)
    assert different(one.capture(), two.capture()) == []


# Continuing and failing


@pytest.mark.parametrize("kind", ["smoke", "real"])
def test_a_restored_run_continues_bit_for_bit(kind: str) -> None:
    """The second generation of the real schedule has the other quotas, evictions, and choices."""
    usual = population8(small8() if kind == "smoke" else real8())
    again = usual
    for _ in range(4 if kind == "smoke" else 3):
        again = Population.restored(again.capture(), probes=False, workers=1)
        assert without_times(again.run_generation()) == without_times(usual.run_generation())
        assert different(again.capture(), usual.capture()) == []
    members = usual.capture().memory.members.values()
    if kind == "real":
        assert min(one.replacements for one in members) > 0
        assert usual.boundary.updates > 0
    else:
        assert (usual.boundary.updates, usual.boundary.carry) == (4, 64)
    for name in IDS:
        assert again.memory.draw(name, 16).ids == usual.memory.draw(name, 16).ids


def test_a_parity_that_begins_again_would_be_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counting generations since the restoration gives a plan that is refused."""
    population = population8(real8())
    population.run_generation()
    again = Population.restored(population.capture(), probes=False, workers=1)
    plan = again._planner.plan

    def forgetful(pair: Any, generation: int, view: Any, *, quotas: Any) -> Any:
        return plan(pair, generation, view, quotas=again.config.quotas(pair, generation - 1))

    monkeypatch.setattr(again._planner, "plan", forgetful)
    with pytest.raises(ValueError, match="does not have the starts"):
        again.run_generation()


def test_retained_games_are_compared_with_their_own_generation() -> None:
    population = population8(real8(warmup=10**6))
    for _ in range(2):
        population.run_generation()
    saved = population.capture()
    games = saved.memory.games()
    assert {one.id.generation for one in games.values()} == {0, 1}
    wrong = mutant(
        state, "config.quotas(name.pair, name.generation)", "config.quotas(name.pair, completed)"
    )
    with pytest.raises(StateError, match="not its quota"):
        wrong.check_population(saved)
    # Exchange the quotas of the whole run. No sum of a generation changes.
    layout = saved.config.tournament
    assert layout is not None
    other = replace(layout, first=layout.second, second=layout.first)
    with pytest.raises(StateError, match="not its quota"):
        state.check_population(replace(saved, config=replace(saved.config, tournament=other)))
    assert sum(one.start.requested == Source.RANDOM for one in games.values()) > 0


@pytest.mark.parametrize("error", [RuntimeError("broken"), KeyboardInterrupt()])
def test_a_failure_in_the_eighth_learner_publishes_nothing(error: BaseException) -> None:
    population = population8(small8(**PAID))
    population.run_generation()
    saved, boundary = population.capture(), population.boundary
    control = Population.restored(saved, probes=False, workers=1)
    before, last = prints(population), population.learner("gamma2")
    original, calls = last.update, iter(range(2))

    def update(batch: Any) -> Any:
        if next(calls, None) is None:
            raise error
        return original(batch)

    last.update = update  # type: ignore[method-assign]
    with pytest.raises(type(error)):
        population.run_generation()
    # 3 updates and half a one, and then 4: seven learners have made them, and one only 2.
    assert boundary.updates == 3
    assert [population._learners[name].updates for name in IDS] == [7] * 7 + [5]
    assert population.boundary is boundary
    with pytest.raises(PopulationInvalidError):
        population.capture()
    again = Population.restored(saved, probes=False, workers=1)
    assert prints(again) == before
    assert without_times(again.run_generation()) == without_times(control.run_generation())
    assert different(again.capture(), control.capture()) == []


def test_a_divisor_of_four_would_be_found() -> None:
    wrong = mutant(
        runner,
        "self._config.budget.spend(",
        "type(self._config.budget)(self._config.budget.replay_ratio, 8, 4).spend(",
    )
    population = wrong.Population(small8(warmup=0), probes=False, workers=1)
    population.run_generation()
    with pytest.raises(StateError, match=r"carry|updates"):
        population.capture()


def test_a_manifest_names_what_differs_from_the_right_pilot() -> None:
    assert manifest(pilot8_config(seed=0), "cpu")["overrides"] == {}
    assert set(manifest(pilot8_config(seed=0, variants=EIGHT_FREE), "cpu")["overrides"]) == {
        "variants"
    }
