"""The games of eight instances: who plays whom, with which starts, and what is missing.

The expected numbers are written out or counted here and never come from the program.
"""

import itertools
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import SMALL  # noqa: E402
from mutants import mutant  # noqa: E402
from population_cases import SHARP, Scripted, colors_of, smoke  # noqa: E402
from replay_games import Driver  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    EIGHT_FREE,
    EIGHT_VARIANTS,
    CollectionError,
    Population,
    PopulationConfig,
    Tournament,
    collect,
    pilot8_config,
    runner,
    smoke8_config,
    tournament,
)
from rinchess_rl.population.budget import Budget  # noqa: E402
from rinchess_rl.population.collect import collect as play_games  # noqa: E402
from rinchess_rl.population.collect import require_schedule  # noqa: E402
from rinchess_rl.population.state import games_per_generation  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    Episode,
    GameId,
    GameRules,
    PlannedGame,
    PlannedStart,
    Planner,
    ReplayMemory,
    Source,
    StartConfig,
    pair_games,
)
from rinchess_rl.strict import StateError, dumps, loads  # noqa: E402

IDS = ("alpha1", "alpha2", "beta1", "beta2", "delta1", "delta2", "gamma1", "gamma2")
STANDARD, RANDOM, CAPTURES, ALTERNATIVE, REVERSE = Source
A = {STANDARD: 4, RANDOM: 3, CAPTURES: 1, ALTERNATIVE: 1, REVERSE: 1}
B = {STANDARD: 4, RANDOM: 2, CAPTURES: 2, ALTERNATIVE: 1, REVERSE: 1}
SIBLINGS = {("alpha1", "alpha2"), ("beta1", "beta2"), ("delta1", "delta2"), ("gamma1", "gamma2")}
EVEN_A = {
    ("alpha1", "alpha2"), ("gamma1", "gamma2"),
    ("alpha1", "beta1"), ("alpha1", "delta1"), ("alpha1", "gamma1"),
    ("beta1", "delta1"), ("beta1", "gamma1"), ("delta1", "gamma1"),
    ("alpha2", "beta2"), ("alpha2", "delta2"), ("alpha2", "gamma2"),
    ("beta2", "delta2"), ("beta2", "gamma2"), ("delta2", "gamma2"),
}  # fmt: skip
"""The pairs that play by A in even generations, written out from the rule of the brief."""
FAR = 10**6 + 1
SHORT = GameRules(draw_policy="auto", max_plies=24, perspective="actor", history=8)
PILOT = pilot8_config(seed=0, rules=SHORT)
"""The real schedule with short games."""


def plan(
    config: PopulationConfig, memory: ReplayMemory, generation: int, *, is_reversed: bool = False
) -> list[PlannedStart]:
    planner = Planner(config.run, config.rules, seed=config.seed, config=config.starts)
    view = memory.freeze(generation)
    pairs = config.pairs[::-1] if is_reversed else config.pairs
    found = [
        start
        for pair in pairs
        for start in planner.plan(pair, generation, view, quotas=config.quotas(pair, generation))
    ]
    view.release()
    return sorted(found, key=lambda one: (one.pair, one.ordinal))


def new_memory(config: PopulationConfig) -> ReplayMemory:
    return ReplayMemory(
        config.run, IDS, config.rules, seed=config.seed, config=config.replay, workers=2
    )


def played(config: PopulationConfig, count: int) -> tuple[ReplayMemory, list[list[Episode]]]:
    """Play generations with random moves."""
    memory, found = new_memory(config), []
    for generation in range(count):
        games = pair_games(plan(config, memory, generation))
        episodes = Driver(0).play(games, config.rules, slots=240)
        memory.commit(generation, episodes)
        found.append(sorted(episodes, key=lambda one: one.id))
    return memory, found


@pytest.fixture(scope="module")
def two() -> tuple[ReplayMemory, list[list[Episode]]]:
    return played(PILOT, 2)


# The oracle


def test_there_are_eight_permanent_instances() -> None:
    config = pilot8_config(seed=0)
    assert tuple(config.variants) == IDS
    variants = {name: one.name for name, one in config.variants.items()}
    assert variants == {
        "alpha1": "free", "alpha2": "free", "beta1": "relational", "beta2": "relational",
        "gamma1": "spatial", "gamma2": "spatial", "delta1": "exploratory", "delta2": "exploratory",
    }  # fmt: skip
    seeds = config.initial_seeds()
    assert len(set(seeds.values())) == 8
    assert max(seeds.values()) < 2**32
    assert config.pairs == tuple(itertools.combinations(IDS, 2))
    usual = PopulationConfig(run="x", seed=0)
    for name in ("model", "rules", "starts", "replay", "learner", "warmup", "batch_size"):
        assert getattr(config, name) == getattr(usual, name)
    assert config.replay_ratio == Fraction(1)
    assert (config.slots, config.inference_batch) == (240, 128)


@pytest.mark.parametrize("generation", [0, 1, 2, FAR])
def test_the_quotas_of_every_pair(generation: int) -> None:
    config, is_odd = pilot8_config(seed=0), generation % 2
    everything = Counter[Source]()
    each = {name: Counter[Source]() for name in IDS}
    first = {name: 0 for name in IDS}
    pairs = config.pairs
    assert len(pairs) == len(set(pairs)) == 28
    assert set(pairs) >= SIBLINGS
    assert all(one != two for one, two in pairs)
    for pair in pairs:
        is_first = (pair in EVEN_A) != is_odd
        assert config.quotas(pair, generation) == (A if is_first else B)
        everything.update(config.quotas(pair, generation))
        for name in pair:
            each[name].update(config.quotas(pair, generation))
            first[name] += is_first
    assert everything == {STANDARD: 112, RANDOM: 70, CAPTURES: 42, ALTERNATIVE: 28, REVERSE: 28}
    assert games_per_generation(config) == 560
    for name in IDS:
        has_four = (name[:-1] in ("alpha", "gamma")) != is_odd
        assert first[name] == (4 if has_four else 3)
        expected = (28, 18, 10, 7, 7) if has_four else (28, 17, 11, 7, 7)
        assert tuple(each[name][source] for source in Source) == expected


def test_two_generations_are_balanced() -> None:
    config = pilot8_config(seed=0)
    for generation in (0, 7, FAR):
        each = {name: Counter[Source]() for name in IDS}
        for pair in config.pairs:
            found = Counter(config.quotas(pair, generation))
            found.update(config.quotas(pair, generation + 1))
            assert tuple(found[source] for source in Source) == (8, 5, 3, 2, 2)
            for name in pair:
                each[name].update(found)
                each[name].update(found)  # Both colors.
        for name in IDS:
            assert tuple(each[name][source] for source in Source) == (112, 70, 42, 28, 28)
    families = Counter((one[:-1], two[:-1]) for one, two in EVEN_A if (one, two) not in SIBLINGS)
    assert set(families.values()) == {2}
    assert len(families) == 6


def test_a_generation_has_560_games(two: tuple[ReplayMemory, list[list[Episode]]]) -> None:
    _, generations = two
    for generation, episodes in enumerate(generations):
        names = [one.id for one in episodes]
        assert len(set(names)) == len(names) == 560
        by_start: dict[tuple[Any, int], list[Episode]] = {}
        for one in episodes:
            by_start.setdefault((one.id.pair, one.id.start), []).append(one)
        assert len(by_start) == 280
        for white, black in by_start.values():
            assert white.start.moves == black.start.moves
            assert (white.id.white, white.id.black) == (black.id.black, black.id.white)
        for name in IDS:
            own = [one.id for one in episodes if name in one.id.pair]
            assert (len(own), sum(one.white == name for one in own)) == (140, 70)
            opponents = Counter(({*one.pair} - {name}).pop() for one in own)
            assert opponents == dict.fromkeys(set(IDS) - {name}, 20)
        # The canonical number of a game follows from its name.
        place = {pair: n for n, pair in enumerate(itertools.combinations(IDS, 2))}
        numbers = [20 * place[one.pair] + 2 * one.start + one.leg for one in names]
        assert numbers == list(range(560))
        require_schedule(PILOT, generation, [(one.id, one.start) for one in episodes])
    memory, _ = two
    serials = memory.tiers("beta2").recent.games
    order = [one.id for episodes in generations for one in episodes]
    assert all(order[serial] == episode.id for serial, episode in serials.items())
    first = Counter(one.start.realized for one in generations[0])
    assert first == {STANDARD: 336, RANDOM: 140, CAPTURES: 84}


def test_order_and_slots_and_the_run_change_no_plan(
    two: tuple[ReplayMemory, list[list[Episode]]],
) -> None:
    _, generations = two
    memory = new_memory(PILOT)
    memory.commit(0, generations[0])
    expected = [one.start for one in generations[1][::2]]
    assert plan(PILOT, memory, 1) == plan(PILOT, memory, 1, is_reversed=True) == expected
    games = pair_games(expected[:60])
    usual = {one.id: one.actions for one in generations[1]}
    for order in (None, list(range(16))[::-1]):
        again = Driver(0).play(games[::-1], PILOT.rules, slots=16, order=order)
        assert len(again) == 120
        assert all(one.actions == usual[one.id] for one in again)
    other = replace(PILOT, run="child")
    renamed = plan(other, new_memory(other), 0)
    assert [replace(one, run=PILOT.run) for one in renamed] == [
        one.start for one in generations[0][::2]
    ]


def test_every_derived_start_has_a_parent_of_exactly_its_pair(
    two: tuple[ReplayMemory, list[list[Episode]]],
) -> None:
    _, generations = two
    derived = [one.start for one in generations[1] if one.start.lineage is not None]
    assert {one.pair for one in derived} >= SIBLINGS
    for start in derived:
        assert start.lineage is not None
        assert start.lineage.parent.pair == start.pair
    start = next(one for one in derived if one.pair == ("alpha1", "beta1"))
    assert start.lineage is not None
    borrowed = replace(start.lineage.parent, pair=("alpha2", "beta1"))
    with pytest.raises(ValueError, match="another run or pair"):
        replace(start, lineage=replace(start.lineage, parent=borrowed))


# What a generation must not lack

Games = list[tuple[GameId, PlannedStart]]


def missing_pair(games: Games) -> Games:
    return [one for one in games if one[0].pair != ("beta1", "gamma2")]


def missing_leg(games: Games) -> Games:
    return games[:-1]


def missing_siblings(games: Games) -> Games:
    return [one for one in games if one[0].pair not in SIBLINGS]


def doubled_leg(games: Games) -> Games:
    return [*games[:-1], games[0]]


def exchanged_quotas(games: Games) -> Games:
    """Give one pair the plan of another one. All sums stay as they are."""
    one, two = ("alpha1", "beta1"), ("alpha1", "beta2")
    by_place = {(name.pair, name.start): start for name, start in games}
    other = {one: two, two: one}
    found = []
    for name, start in games:
        if name.pair in other:
            source = by_place[other[name.pair], name.start]
            start = replace(source, pair=name.pair)
        found.append((name, start))
    assert Counter(s.requested for _, s in found) == Counter(s.requested for _, s in games)
    return found


def exchanged_tickets(games: Games) -> Games:
    """Exchange two different starts of one pair, so its quotas stay right too."""
    own = {name.start: start for name, start in games if name.pair == IDS[:2]}
    one, two = next(
        (a, b) for a, b in itertools.combinations(own, 2) if own[a].requested != own[b].requested
    )
    other = {one: replace(own[two], ordinal=one), two: replace(own[one], ordinal=two)}
    return [
        (name, other.get(name.start, start) if name.pair == IDS[:2] else start)
        for name, start in games
    ]


def different_legs(games: Games) -> Games:
    name, start = next(one for one in games if one[1].realized == RANDOM and one[0].leg == 1)
    changed = replace(start, moves=start.moves[:-2] or b"\x0c\x07")
    return [(name, changed) if one[0] == name else one for one in games]


def higher_ordinal(games: Games) -> Games:
    return [
        (replace(name, start=10), replace(start, ordinal=10)) if name.start == 9 else (name, start)
        for name, start in games
    ]


@pytest.mark.parametrize(
    "change",
    [
        missing_pair, missing_leg, missing_siblings, doubled_leg, exchanged_quotas,
        exchanged_tickets, different_legs, higher_ordinal,
    ],
)  # fmt: skip
def test_malformed_schedules_are_errors(
    two: tuple[ReplayMemory, list[list[Episode]]], change: Callable[[Games], Games]
) -> None:
    games = [(one.id, one.start) for one in two[1][0]]
    require_schedule(PILOT, 0, games[::-1])
    with pytest.raises(CollectionError):
        require_schedule(PILOT, 0, change(games))
    with pytest.raises(CollectionError):
        require_schedule(PILOT, 1, games)


@pytest.mark.parametrize("where", ["plan", "games"])
@pytest.mark.parametrize("kind", ["siblings", "leg"])
def test_a_malformed_generation_changes_no_memory(
    monkeypatch: pytest.MonkeyPatch, where: str, kind: str
) -> None:
    """If both the plan and the games lack something, they still agree with each other."""
    population = smoke8()
    state = population._memory.state()

    def lacks(name: GameId) -> bool:
        return name.pair in SIBLINGS if kind == "siblings" else name.leg == 1

    if where == "plan":
        original = pair_games
        monkeypatch.setattr(
            runner, "pair_games", lambda starts: [g for g in original(starts) if not lacks(g.id)]
        )
    else:
        monkeypatch.setattr(runner, "require_complete", lambda *_: None)
        played = play_games

        def fewer(*args: Any, **options: Any) -> Any:
            found = played(*args, **options)
            found.episodes = [one for one in found.episodes if not lacks(one.id)]
            return found

        monkeypatch.setattr(runner, "collect", fewer)
    with pytest.raises(CollectionError):
        population.run_generation()
    assert population._memory.state() == state
    assert population.problem is not None


def smoke8(**changes: Any) -> Population:
    values: dict[str, Any] = {"model": SMALL, **changes}
    return Population(smoke8_config(**values), probes=False, workers=1)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("(generation % 2 == 0)", "True"),  # The parity is forgotten.
        ("one.replica == two.replica", "one.family < two.family"),
        ("is_first = one.family in _FIRST_FAMILIES", "is_first = True"),
    ],
)
def test_wrong_rules_would_be_found(old: str, new: str) -> None:
    wrong = mutant(tournament, old, new).Tournament()
    found = [
        wrong.has_first(pair, g) == ((pair in EVEN_A) == (g % 2 == 0))
        for pair in itertools.combinations(IDS, 2)
        for g in (0, 1)
    ]
    assert not all(found)


def test_a_check_of_sums_would_miss_exchanged_quotas(
    two: tuple[ReplayMemory, list[list[Episode]]],
) -> None:
    wrong = mutant(collect, "requested != requested_sources(", "len(requested) != 10 and (")
    games = [(one.id, one.start) for one in two[1][0]]
    wrong.require_schedule(PILOT, 0, exchanged_quotas(games))


# Playing with scripted networks


def test_slots_are_used_again_for_every_kind_of_game() -> None:
    """More games than slots, both players first, natural ends, and full and partial batches."""
    rules = replace(SHORT, max_plies=60)
    config = pilot8_config(seed=1, rules=rules)
    starts = [one for one in plan(config, new_memory(config), 0) if one.ordinal < 3]
    games = pair_games(starts)
    results = []
    for slots, batch, order in ((16, 5, 1), (240, 128, 1), (31, 7, -1)):
        actors = {name: Scripted(name) for name in IDS}
        results.append(
            play_games(
                games[::order], actors, dict.fromkeys(IDS, SHARP), rules,
                seed=1, slots=slots, inference_batch=batch, workers=2,
            )
        )  # fmt: skip
    expected = {one.id: (one.actions, one.end) for one in results[0].episodes}
    assert len(expected) == 168
    for found in results:
        assert {one.id: (one.actions, one.end) for one in found.episodes} == expected
        assert colors_of(found.episodes) == {n: d.colors for n, d in found.decisions.items()}
        assert found.seconds.keys() == set(IDS)
    assert max(results[0].batches) == 5
    assert len(results[0].batches) == 5
    sides = {len(one.start.moves) // 2 % 2 for one in results[0].episodes}
    assert sides == {0, 1}
    ends = Counter(one.end.terminated for one in results[0].episodes)
    assert ends[True] > 0
    assert ends[False] > 0


# Budget and configuration


def test_the_budget_of_eight() -> None:
    budget = Budget(Fraction(1), 64, 8)
    assert budget.spend(0, 308_000) == (601, 288)
    assert budget.rows(288) == 36
    assert budget.spend(288, 308_000) == (602, 64)
    assert pilot8_config(seed=0).budget == budget
    carry, steps = 0, []
    for _ in range(3):
        step, carry = smoke8_config().budget.spend(carry, 448)
        steps.append((step, carry))
    assert steps == [(1, 128), (1, 256), (2, 64)]


@pytest.mark.parametrize(
    "config",
    [
        pilot8_config(seed=3),
        smoke8_config(),
        pilot8_config(seed=2**64 - 1, run="a b", label="x", variants=EIGHT_FREE),
    ],
    ids=["pilot8", "smoke8", "free"],
)
def test_a_tournament_survives_a_file(config: PopulationConfig) -> None:
    text = dumps(config.to_record())
    found = PopulationConfig.from_record(loads(text))
    assert found == config
    assert (found.identity(), found.digest()) == (config.identity(), config.digest())
    stored = json.loads(text)["tournament"]
    assert stored["roster_version"] == stored["quota_version"] == 1
    assert stored["roster"]["delta2"] == {
        "family": "delta", "replica": 2, "template": "exploratory",
    }  # fmt: skip


def test_the_control_has_the_same_schedule() -> None:
    usual, free = pilot8_config(seed=0), pilot8_config(seed=0, variants=EIGHT_FREE)
    assert usual.tournament == free.tournament
    assert usual.initial_seeds() == free.initial_seeds()
    assert plan(usual, new_memory(usual), 0) == plan(free, new_memory(free), 0)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: d["tournament"].update(roster_version=2), "roster_version"),
        (lambda d: d["tournament"].update(quota_version=2), "quota_version"),
        (lambda d: d["tournament"]["first"].update(random=4), "equally many"),
        (lambda d: d["tournament"]["first"].update(unknown=0), "impossible"),
        (lambda d: d["tournament"]["first"].update(random=3.0), "table"),
        (lambda d: d["tournament"].update(first=B), "two generations"),
        (lambda d: d["tournament"]["roster"].pop("beta2"), "another one: .'beta2'"),
        (lambda d: d["tournament"]["roster"]["beta2"].update(replica=1), "beta2"),
        (lambda d: d["tournament"]["roster"]["beta2"].update(template="free"), "beta2"),
        (lambda d: d["tournament"]["roster"].update(beta3=d["tournament"]["roster"]["beta2"]),
         "beta3"),
        (lambda d: d["variants"].pop("alpha2"), "agents must be"),
        (lambda d: d.pop("tournament"), "agents must be"),
        (lambda d: d.update(tournament=None), "tournament"),
        (lambda d: d["starts"]["quotas"].update(random=6), "two generations"),
    ],
)  # fmt: skip
def test_a_damaged_tournament_is_an_error(edit: Callable[[Any], Any], message: str) -> None:
    found = json.loads(dumps(pilot8_config(seed=0).to_record()))
    edit(found)
    with pytest.raises(StateError, match=message):
        PopulationConfig.from_record(found)


def test_four_agents_have_no_tournament() -> None:
    """These names were computed by the revision before there were tournaments."""
    pilot = PopulationConfig(run="pilot", seed=0)
    assert pilot.digest() == "d8081bd80934f224"
    assert pilot.identity() == "3ce6588e956c5b025cca56619a9d40b691ad9f5c5fe1d4e3c5869ab54206175d"
    small = smoke().config
    assert small.digest() == "96d4f26a804b2cc0"
    assert small.identity() == "87e9c61446c76b4602d8c3e8c2feeb1b59a0d283b498d7b9c42a968fc63bb16c"
    assert small.initial_seeds() == {
        "alpha": 207792485, "beta": 2283285814, "delta": 827773832, "gamma": 3925015959,
    }  # fmt: skip
    for one in (pilot, small):
        assert "tournament" not in one.to_record()
        assert "tournament" not in one.to_dict()
        assert (one.record_version, one.pairs) == (1, tuple(itertools.combinations(AGENTS, 2)))
    assert games_per_generation(pilot) == 240
    for pair, generation in itertools.product(pilot.pairs, (0, 1)):
        assert tuple(pilot.quotas(pair, generation).values()) == (8, 5, 3, 2, 2)


def test_no_name_is_read_for_its_meaning() -> None:
    layout = Tournament()
    with pytest.raises(ValueError, match="no pair"):
        layout.has_first(("alpha1", "alpha1"), 0)
    with pytest.raises(ValueError, match="no generation"):
        layout.has_first(("alpha1", "alpha2"), -1)
    for wrong in ({"variants": EIGHT_VARIANTS}, {"tournament": layout}):
        with pytest.raises(ValueError, match="agents must be"):
            PopulationConfig(run="x", seed=0, **wrong)
    with pytest.raises(ValueError, match="two generations"):
        smoke8_config(starts=StartConfig(quotas={STANDARD: 1}))
    game = PlannedGame(plan(PILOT, new_memory(PILOT), 0)[0], 0)
    assert np.unique([game.id.white, game.id.black]).tolist() == ["alpha1", "alpha2"]
