"""Complete generations of real networks: accounting, isolation, and failures."""

import itertools
import json
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from population_cases import GREEDY, smoke  # noqa: E402
from rinchess_rl import Observation  # noqa: E402
from rinchess_rl.learning import LearnerConfig  # noqa: E402
from rinchess_rl.model import preset  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    ALL_FREE,
    EXPLICIT_RULES,
    Population,
    PopulationConfig,
    runner,
    smoke_config,
)
from rinchess_rl.population.collect import collect  # noqa: E402
from rinchess_rl.population.weights import fingerprint, require_separate  # noqa: E402
from rinchess_rl.replay import GameRules, ReplayConfig, StartConfig  # noqa: E402
from rinchess_rl.replay import memory as memory_module  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")


def prints(population: Population) -> dict[str, tuple[str, str]]:
    return {
        name: (fingerprint(learner.online), fingerprint(learner.target))
        for name in AGENTS
        for learner in [population.learner(name)]
    }


def test_three_generations_of_the_specification(monkeypatch: pytest.MonkeyPatch) -> None:
    population = Population(smoke_config())
    schedules, played = [], []
    original = collect

    def watched(games: Any, actors: Any, explorations: Any, *args: Any, **kwargs: Any) -> Any:
        schedules.append(explorations)
        played.append({name: fingerprint(actor.agent) for name, actor in actors.items()})
        assert not any(actor.agent.training for actor in actors.values())
        return original(games, actors, explorations, *args, **kwargs)

    monkeypatch.setattr(runner, "collect", watched)
    boundaries = [prints(population)]
    reports = []
    for _ in range(3):
        reports.append(population.run_generation())
        boundaries.append(prints(population))
    assert [report.generation for report in reports] == [0, 1, 2]
    assert [report.is_eligible for report in reports] == [False, True, True]
    assert [report.steps for report in reports] == [0, 1, 1]
    assert [report.insertions for report in reports] == [96, 96, 96]
    assert population.boundary.first_eligible == 1
    assert population.boundary.updates == 2
    # Every generation is played by the networks as they were at its beginning.
    for actors, boundary in zip(played, boundaries, strict=False):
        assert actors == {name: online for name, (online, _) in boundary.items()}
    assert boundaries[0] == boundaries[1]
    for name in AGENTS:
        for old, new in itertools.pairwise(boundaries[1:]):
            assert old[name][0] != new[name][0]
            assert old[name][1] != new[name][1]
    assert schedules[1]["alpha"].epsilon == 1
    assert schedules[2]["alpha"].epsilon == pytest.approx(1 - 0.9 / 5_000)
    assert schedules[2]["delta"].temperature > schedules[2]["alpha"].temperature
    for index, report in enumerate(reports):
        found = report.to_dict()
        assert found["label"] == "smoke"
        assert found["budget"]["cumulative_insertions"] == dict.fromkeys(AGENTS, 24 * (index + 1))
        assert found["games"]["plies"] == 48
        assert list(found["games"]["games_of_pairs"].values()) == [2] * 6
        assert found["games"]["endings"] == {"max-plies": 12}
        assert found["games"]["decisive_share_of_terminated"] is None
        assert found["games"]["shortest_mate"] is None
        for name in AGENTS:
            agent = found["agents"][name]
            assert agent["insertions"] == 24
            assert agent["appearances"] == {"white": 3, "black": 3}
            assert agent["learning"]["steps"] == report.steps
            assert agent["learning"]["samples"] == 8 * report.steps
            assert agent["policy"]["decisions"] == 12
    last = reports[2].to_dict()
    assert reports[0].to_dict()["warnings"] == reports[1].to_dict()["warnings"] == []
    assert last["warnings"] == ["no mate in 3 generations in a row"]
    probes = last["probes"]["architecture"]
    assert set(probes) == set(AGENTS)
    assert last["probes"]["greedy"]["positions"] == 8


class FoolsMate:
    """Plays 1. f3 e5 2. g4 Qh4 mate. Black sees the reflected moves."""

    MOVES = (((14, 30), (13, 21)), ((12, 28), (3, 39)))
    """From the least to the most wanted move of White and of Black."""

    def values(self, observation: Observation) -> Any:
        """Prefer these moves to all others."""
        q = np.zeros(observation.legal_mask.shape)
        for side, moves in enumerate(self.MOVES):
            for value, (origin, goal) in enumerate(moves, start=1):
                is_move = (observation.from_square == origin) & (observation.to_square == goal)
                q[is_move & (observation.context[:, [0]] == side)] = value
        return q


def test_mates_are_reported_and_end_the_count_without_any(monkeypatch: pytest.MonkeyPatch) -> None:
    population = smoke(warmup=10**6, mateless_limit=1)
    assert population.run_generation().to_dict()["first_mate_of_the_run"] is None
    with monkeypatch.context() as patch:

        def mated(games: Any, actors: Any, explorations: Any, *args: Any, **kwargs: Any) -> Any:
            actors = {name: FoolsMate() for name in actors}
            return collect(games, actors, dict.fromkeys(actors, GREEDY), *args, **kwargs)

        patch.setattr(runner, "collect", mated)
        found = population.run_generation().to_dict()
    assert found["games"]["endings"] == {"checkmate": 12}
    assert found["games"]["decisive_share_of_terminated"] == 1
    assert found["games"]["positive_rewards"] == 12
    assert found["games"]["truncated"] == 0
    assert (found["generations_without_mate"], found["warnings"]) == (0, [])
    mate = found["games"]["shortest_mate"]
    assert mate["plies"] == 4
    assert found["first_mate_of_the_run"] == mate["game"]
    last = population.run_generation().to_dict()
    assert last["games"]["shortest_mate"] is None
    assert last["first_mate_of_the_run"] == mate["game"]
    assert last["warnings"] == ["no mate in 1 generations in a row"]


def test_a_run_can_be_repeated_under_another_name() -> None:
    one, two = smoke(), smoke(run="again")
    torch.manual_seed(3)
    for _ in range(2):
        one.run_generation()
    torch.manual_seed(4)
    for _ in range(2):
        two.run_generation()
    assert prints(one) == prints(two)
    assert one.memory.state() == two.memory.state()
    other = smoke(seed=1)
    assert prints(other)["alpha"] != prints(smoke())["alpha"]


def test_the_order_of_the_learners_changes_nothing() -> None:
    changes: dict[str, Any] = {"warmup": 0, "replay_ratio": Fraction(1)}
    one, two = smoke(**changes), smoke(**changes)
    for _ in range(2):
        one.run_generation()
        two.run_generation(order=AGENTS[::-1])
    assert one.boundary.updates == two.boundary.updates == 6
    assert prints(one) == prints(two)
    assert one.memory.state() == two.memory.state()
    with pytest.raises(ValueError, match="every learner once"):
        one.run_generation(order=("alpha", "beta"))
    one.run_generation()  # A wrong argument breaks nothing.


def test_a_learner_cannot_influence_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    changes: dict[str, Any] = {"warmup": 0, "replay_ratio": Fraction(1)}
    usual, changed = smoke(**changes), smoke(**changes)
    usual.run_generation()
    learner = changed.learner("alpha")
    original = learner.update

    def disturbed(batch: Any) -> Any:
        report = original(batch)
        with torch.no_grad():
            for parameter in learner.online.parameters():
                parameter.mul_(1.5)
        return report

    monkeypatch.setattr(learner, "update", disturbed)
    changed.run_generation()
    expected, found = prints(usual), prints(changed)
    assert found.pop("alpha") != expected.pop("alpha")
    assert found == expected
    assert usual.memory.state() == changed.memory.state()


def test_all_free_agents_are_four_different_learners() -> None:
    population = smoke(variants=ALL_FREE)
    assert len({online for online, _ in prints(population).values()}) == 4
    pilot = smoke()
    for name in ("alpha", "beta", "gamma", "delta"):
        # The seed belongs to the name, whatever the variant is.
        assert prints(pilot)[name] == prints(population)[name]
    seeds = population.config.initial_seeds()
    assert len(set(seeds.values())) == 4
    assert max(seeds.values()) < 2**32
    population.run_generation()
    assert population.run_generation().steps == 1


def test_nothing_is_shared() -> None:
    population = smoke(warmup=0, replay_ratio=Fraction(1))
    population.run_generation()
    learners = {name: population.learner(name) for name in AGENTS}
    require_separate(learners)
    states = [population.memory.streams(name) for name in AGENTS]
    assert len({one.draws.state for one in states}) == 4
    assert len({one.reservoir.state for one in states}) == 4
    one, two = (dict(learners[name].online.named_parameters()) for name in ("alpha", "beta"))
    key = next(iter(one))
    two[key].data = one[key].data
    with pytest.raises(RuntimeError, match="shares memory"):
        require_separate(learners)
    with pytest.raises(RuntimeError, match="shares memory"):
        population.run_generation()


def test_shared_random_numbers_of_replay_would_be_found(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = mutant(memory_module, 'stream(seed, "draws", agent)', 'stream(seed, "draws")')
    monkeypatch.setattr(runner, "ReplayMemory", wrong.ReplayMemory)
    population = smoke()
    states = [population.memory.streams(name) for name in AGENTS]
    assert len({one.draws.state for one in states}) == 1


def test_games_of_two_agents_reach_only_their_memories() -> None:
    population = smoke()
    population.run_generation()
    for name in AGENTS:
        games = population.memory.tiers(name).recent.games.values()
        assert {name in game.id.pair for game in games} == {True}
        assert len(games) == 6


def test_playing_changes_neither_optimizer_nor_target() -> None:
    population = smoke()
    before = prints(population)
    population.run_generation()
    assert prints(population) == before
    for name in AGENTS:
        assert not population.learner(name).optimizer.state
        assert all(p.grad is None for p in population.learner(name).online.parameters())


def test_warm_up_waits_for_the_last_agent_and_pays_nothing_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 24 insertions for each agent, but one of them seems to have one less than it needs.
    population = smoke(warmup=48, replay_ratio=Fraction(1))
    original = type(population._memory).tiers
    missing = {"gamma": 1}

    def fewer(memory: Any, agent: str) -> Any:
        from dataclasses import replace

        found = original(memory, agent)
        return replace(found, insertions=found.insertions - missing.get(agent, 0))

    monkeypatch.setattr(type(population._memory), "tiers", fewer)
    first, second = population.run_generation(), population.run_generation()
    totals = second.to_dict()["budget"]["cumulative_insertions"]
    assert totals == {"alpha": 48, "beta": 48, "delta": 48, "gamma": 47}
    assert (first.steps, second.steps, second.carry) == (0, 0, 0)
    assert all(one["draws"] for one in population.memory.state()["agents"].values())
    assert second.to_dict()["agents"]["alpha"]["memory"]["drawn_recent"] == 0
    third = population.run_generation()
    assert (third.is_eligible, third.steps) == (True, 96 // 32)  # And not 288 // 32.
    assert population.boundary.eligible_insertions == 96


def test_paying_for_earlier_games_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = mutant(runner, "insertions = sum(new.values())", "insertions = sum(totals.values())")
    config = smoke_config(warmup=48, replay_ratio=Fraction(1))
    population = wrong.Population(config, probes=False)
    population.run_generation()
    assert population.run_generation().steps == 6  # Instead of 3.


def test_the_carry_survives_generations() -> None:
    population = smoke(warmup=0, replay_ratio=Fraction(5, 36))
    found = [population.run_generation() for _ in range(5)]
    owed = [Fraction(5, 36) * 96 * count / 32 for count in range(1, 6)]
    steps = 0
    for report, expected in zip(found, owed, strict=True):
        steps += report.steps
        assert steps == expected.numerator // expected.denominator
        assert Fraction(report.carry, population.config.budget.units_per_step) == expected - steps
    assert steps == 2


def test_reports_cannot_be_changed() -> None:
    population = smoke()
    report = population.run_generation()
    found = report.to_dict()
    found["agents"]["alpha"]["insertions"] = 0
    assert report.to_dict()["agents"]["alpha"]["insertions"] == 24
    with pytest.raises(AttributeError):
        report.steps = 7  # type: ignore[misc]
    assert json.loads(report.document) == report.to_dict()


def test_explicit_rules_are_a_run_of_their_own() -> None:
    explicit = GameRules(draw_policy="explicit", max_plies=4, perspective="actor", history=8)
    population = smoke(rules=explicit)
    report = population.run_generation()
    assert report.to_dict()["games"]["plies"] == 48
    assert population.memory.rules == explicit
    assert EXPLICIT_RULES.max_plies == 400


def test_the_pilot_is_the_one_of_the_specification() -> None:
    config = PopulationConfig(run="pilot", seed=0)
    assert config.model == preset("tiny")
    assert (config.rules.draw_policy, config.rules.max_plies) == ("auto", 400)
    assert config.replay == ReplayConfig(
        recent_capacity=200_000, historical_capacity=50_000, recent_probability=0.8, alpha=1.0
    )
    assert config.starts == StartConfig()
    assert config.learner == LearnerConfig()
    assert (config.warmup, config.batch_size) == (100_000, 64)
    assert config.replay_ratio == Fraction(1)
    names = {name: one.name for name, one in config.variants.items()}
    assert names == {
        "alpha": "free", "beta": "relational", "gamma": "spatial", "delta": "exploratory",
    }  # fmt: skip
    changed = {name: one.to_dict() for name, one in config.models().items()}
    assert changed["alpha"] == changed["delta"] == preset("tiny").to_dict()
    assert changed["beta"] == {**changed["alpha"], "gated_sum": "plain"}
    assert changed["gamma"] == {**changed["alpha"], "inspection": "entmax15"}
    assert config.digest() == PopulationConfig(run="pilot", seed=0).digest()
    assert config.digest() != PopulationConfig(run="pilot", seed=1).digest()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"variants": {"alpha": ALL_FREE["alpha"]}}, "agents must be"),
        ({"model": preset("tiny", gated_sum="plain")}, "change of a variant"),
        ({"model": preset("tiny", history=4)}, "8 positions"),
        ({"rules": GameRules("auto", 4, "absolute", 8)}, "perspective"),
        ({"replay_ratio": 0.5}, "positive Fraction"),
        ({"warmup": -1}, "warmup"),
        ({"slots": 0}, "slots"),
        ({"inference_batch": 0}, "inference_batch"),
        ({"seed": -1}, "64 bits"),
        ({"label": ""}, "label"),
    ],
)
def test_impossible_configurations_are_errors(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        smoke_config(**changes)


@pytest.mark.parametrize("device", DEVICES)
def test_everything_stays_on_the_device(device: str) -> None:
    # On the virtual GPU the numbers are slightly wrong, but the path is the same.
    population = smoke(device, warmup=0)
    assert population.run_generation().steps == 1
    for name in AGENTS:
        learner = population.learner(name)
        for network in (learner.online, learner.target):
            assert {p.device.type for p in network.parameters()} == {device}
        assert population.exported(name).agent.network.squares is not None
        assert next(population.exported(name).agent.parameters()).device.type == "cpu"
