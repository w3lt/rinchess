"""Playing a generation: the plan, who chooses, random numbers, and what is missing."""

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from population_cases import (  # noqa: E402
    EXPLICIT,
    GREEDY,
    RULES,
    SHARP,
    colors_of,
    play,
    scripted,
    start,
)
from rinchess_rl import CONTEXT_FIELDS, END_REASONS  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    POPULATION_RULES,
    CollectionError,
)
from rinchess_rl.population import collect as collect_module  # noqa: E402
from rinchess_rl.population.collect import (  # noqa: E402
    acting_slots,
    expected_games,
    require_complete,
)
from rinchess_rl.replay import (  # noqa: E402
    PILOT_RULES,
    Episode,
    EpisodeError,
    PlannedGame,
    Planner,
    ReplayMemory,
    Source,
    pair_games,
)

KNIGHTS = "g1f3 g8f6 f3g1 f6g8"
MATE = "f2f3 e7e5 g2g4"
"""Black mates with d8h4."""


@pytest.fixture(scope="module")
def plan() -> list[PlannedGame]:
    """Return the complete first generation, with short games."""
    memory = ReplayMemory("test", AGENTS, RULES, seed=0)
    planner, view = Planner("test", RULES, seed=0), memory.freeze(0)
    return pair_games(one for pair in memory.pairs for one in planner.plan(pair, 0, view))


@pytest.fixture(scope="module")
def episodes(plan: list[PlannedGame]) -> list[Episode]:
    return play(plan).episodes


def test_side_to_move_is_the_first_field() -> None:
    assert CONTEXT_FIELDS[0] == "side_to_move"  # ``colors_of`` relies on this.


def test_a_generation_has_the_games_of_the_specification(
    plan: list[PlannedGame], episodes: list[Episode]
) -> None:
    expected = expected_games(plan)
    require_complete(expected, episodes)
    assert len(expected) == len(episodes) == 240
    requested = Counter(game.start.requested for game in plan)
    assert requested == {
        Source.STANDARD: 96,
        Source.RANDOM: 60,
        Source.CAPTURES: 36,
        Source.ALTERNATIVE: 24,
        Source.REVERSE: 24,
    }
    realized = Counter(game.start.realized for game in plan)
    assert realized == {Source.STANDARD: 144, Source.RANDOM: 60, Source.CAPTURES: 36}
    assert {game.start.fallback for game in plan if game.start.requested.is_derived} == {
        "no possible parent", "no mate that is long enough",
    }  # fmt: skip
    for name in AGENTS:
        assert sum(game.id.white == name for game in plan) == 60
        assert sum(game.id.black == name for game in plan) == 60
    memory = ReplayMemory("test", AGENTS, RULES, seed=0)
    report = memory.commit(0, episodes)
    assert report.insertions == 2 * sum(episode.plies for episode in episodes)


def test_the_player_follows_from_the_side_and_not_from_the_plies(
    plan: list[PlannedGame],
) -> None:
    assert any(len(game.start.moves) // 2 % 2 for game in plan)  # Black begins somewhere.
    actors = scripted()
    found = play(plan, actors)
    expected = colors_of(found.episodes)
    assert {name: one.colors for name, one in found.decisions.items()} == expected
    rows = {name: sum(colors.values()) for name, colors in expected.items()}
    assert {name: actor.rows for name, actor in actors.items()} == rows
    assert sum(size * count for size, count in found.batches.items()) == sum(rows.values())


def test_a_player_chosen_by_plies_is_found(plan: list[PlannedGame]) -> None:
    right = "game.black if observation.context[slot, _SIDE] else"
    by_plies = "game.black if observation.generation[slot] % 2 == 0 else"
    wrong = mutant(collect_module, right, by_plies)
    found = play(plan, slots=240, function=wrong.collect)
    expected = colors_of(found.episodes)
    assert {name: one.colors for name, one in found.decisions.items()} != expected


def actions(episodes: list[Episode]) -> dict[Any, tuple[Any, ...]]:
    return {one.id: (one.start, one.actions, one.end) for one in episodes}


@pytest.mark.parametrize("slots", [1, 7, 240])
@pytest.mark.parametrize("batch", [3, 240])
def test_choices_do_not_depend_on_slots_or_order(
    plan: list[PlannedGame], episodes: list[Episode], slots: int, batch: int
) -> None:
    few = plan[:40] if slots == 1 else plan
    order = np.random.default_rng(slots).permutation(len(few))
    found = play([few[index] for index in order], slots=slots, inference_batch=batch, workers=1)
    everything = actions(episodes)
    assert actions(found.episodes) == {game.id: everything[game.id] for game in few}
    assert max(found.batches) <= batch


def test_the_name_of_the_run_and_global_random_numbers_change_nothing(
    plan: list[PlannedGame], episodes: list[Episode]
) -> None:
    np.random.seed(1)  # noqa: NPY002
    torch.manual_seed(1)
    renamed = [PlannedGame(replace(game.start, run="other"), game.leg) for game in plan]
    found = {(one.id.pair, one.id.start, one.id.leg): one for one in play(renamed).episodes}
    for episode in episodes:
        key = (episode.id.pair, episode.id.start, episode.id.leg)
        assert found[key].actions == episode.actions


def test_both_legs_of_a_start_are_played_independently(episodes: list[Episode]) -> None:
    games = {one.id: one for one in episodes}
    pairs = [(one, games[replace(one.id, leg=1)]) for one in episodes if one.id.leg == 0]
    assert len(pairs) == 120
    assert all(one.start == two.start for one, two in pairs)
    assert sum(one.actions != two.actions for one, two in pairs) > 100


def scenario(moves: str, plies: int, name: str, rules: Any = RULES) -> Any:
    """Play one game where every player wants exactly one action, if it is there."""

    class Wants:
        def __init__(self, agent: str) -> None:
            self.agent = agent

        def values(self, observation: Any) -> Any:
            kinds = observation.action_kind
            q = np.where(kinds >= 2, 50.0, 0.0) if name == "claim" else np.zeros(kinds.shape)
            if name == "d8h4":  # Reflected for Black: d1h5.
                q = q + 50.0 * ((observation.from_square == 3) & (observation.to_square == 39))
            return q

    games = pair_games([start(moves, rules=replace(rules, max_plies=plies))])
    actors = {agent: Wants(agent) for agent in AGENTS}
    found = play(games, actors, exploration=GREEDY)
    require_complete(expected_games(games), found.episodes)
    return found


def test_a_mate_on_the_last_ply_is_no_cutoff() -> None:
    for episode in scenario(MATE, 1, "d8h4").episodes:
        assert END_REASONS[episode.end.reason] == "checkmate"
        assert episode.end.reward == 1
        assert episode.end.terminated
        assert not episode.end.truncated


def test_a_cutoff_is_no_draw() -> None:
    for episode in scenario("", 1, "none").episodes:
        assert END_REASONS[episode.end.reason] == "max-plies"
        assert episode.end.reward == 0
        assert episode.end.truncated
        assert not episode.end.terminated


def test_only_explicit_rules_have_claims() -> None:
    assert (POPULATION_RULES.draw_policy, PILOT_RULES.draw_policy) == ("auto", "explicit")
    almost = f"{KNIGHTS} g1f3 g8f6 f3g1"
    assert "claim" not in {END_REASONS[e.end.reason] for e in scenario(almost, 3, "claim").episodes}
    claimed = scenario(f"{KNIGHTS} {KNIGHTS}", 3, "claim", EXPLICIT)
    for episode in claimed.episodes:
        assert episode.plies == 1
        assert episode.end.terminated
        assert "threefold" in END_REASONS[episode.end.reason]


def without_a_leg(found: list[Episode]) -> list[Episode]:
    return found[1:]


def without_a_pair(found: list[Episode]) -> list[Episode]:
    missing = found[0].id
    return [one for one in found if replace(one.id, leg=0) != replace(missing, leg=0)]


def twice(found: list[Episode]) -> list[Episode]:
    return [*found, found[0]]


def foreign(found: list[Episode]) -> list[Episode]:
    return [*found, replace(found[0], start=replace(found[0].start, ordinal=99))]


def replaced(found: list[Episode]) -> list[Episode]:
    return [*found[1:], found[1]]


def another_prefix(found: list[Episode]) -> list[Episode]:
    """Exchange both legs of a random start for legal games after another legal prefix."""
    chosen = next(one for one in found if one.start.requested == Source.RANDOM)
    other = replace(chosen.start, moves=start("a2a3 a7a6").moves)
    games = play([PlannedGame(other, leg) for leg in (0, 1)]).episodes
    return [one for one in found if one.start != chosen.start] + games


def another_label(found: list[Episode]) -> list[Episode]:
    """Claim another reason for a start, which a memory does not check."""
    chosen = next(one for one in found if one.start.fallback).start
    other = replace(chosen, fallback="something else")
    return [replace(one, start=other) if one.start == chosen else one for one in found]


@pytest.mark.parametrize(
    ("change", "message", "is_accepted_by_memory"),
    [
        (without_a_leg, "1 of 240 games are missing", True),
        (without_a_pair, "2 of 240 games are missing", True),
        (twice, "more than once", False),
        (foreign, "not planned", True),
        (replaced, "more than once", False),
        (another_prefix, "planned start", True),
        (another_label, "planned start", True),
    ],
)
def test_other_games_than_the_planned_ones_are_errors(
    plan: list[PlannedGame],
    episodes: list[Episode],
    change: Callable[[list[Episode]], list[Episode]],
    message: str,
    is_accepted_by_memory: bool,
) -> None:
    wrong = change(sorted(episodes, key=lambda one: one.id))
    with pytest.raises(CollectionError, match=message):
        require_complete(expected_games(plan), wrong)
    # The memory alone cannot notice most of these.
    memory = ReplayMemory("test", AGENTS, RULES, seed=0)
    if is_accepted_by_memory:
        assert memory.commit(0, wrong).games == len(wrong)
    else:
        with pytest.raises(EpisodeError):
            memory.commit(0, wrong)


def test_a_check_that_ignores_missing_games_is_found(
    plan: list[PlannedGame], episodes: list[Episode]
) -> None:
    wrong = mutant(collect_module, "missing := expected.keys() - counts.keys()", "missing := set()")
    wrong.require_complete(expected_games(plan), without_a_pair(episodes))  # Accepts it.


def test_a_plan_with_equal_names_is_an_error(plan: list[PlannedGame]) -> None:
    with pytest.raises(CollectionError, match="planned twice"):
        expected_games([*plan, plan[3]])


def test_values_that_are_not_finite_stop_the_collection(plan: list[PlannedGame]) -> None:
    class Broken:
        def values(self, observation: Any) -> Any:
            return np.where(observation.legal_mask, math.nan, 0)

    with pytest.raises(ValueError, match="not finite"):
        play(plan[:2], dict.fromkeys(AGENTS, Broken()))


def test_diagnostics_describe_what_was_sampled(plan: list[PlannedGame]) -> None:
    from rinchess_rl.population.telemetry import describe_decisions, describe_play

    found = play(plan)
    for one in found.decisions.values():
        report = describe_decisions(one, SHARP)
        assert report["decisions"] == sum(report["decisions_by_color"].values())
        assert 0 < report["entropy_share_of_uniform"]["mean"] < 1
        assert 0 < report["distance_from_uniform"]["mean"] < 1
        assert -1 <= report["legal_q"]["p0"] <= report["legal_q"]["p100"] <= 1
        assert report["mean_value"]["white"] is not None
    report = describe_play(found, found.episodes)
    assert report["plies"] == report["evaluated_rows"] == sum(e.plies for e in found.episodes)
    assert sum(report["endings"].values()) == report["games"] == 240
    assert report["truncated"] == report["endings"]["max-plies"]
    assert sum(report["evaluated_rows_histogram"].values()) == report["evaluations"]


def test_acting_slots_are_ordered(plan: list[PlannedGame]) -> None:
    env = RULES.environment(6)
    games = plan[:6]
    observation = env.reset([game.env_start for game in games])
    playing = {slot: games[slot] for slot in (4, 1, 5, 0)}
    found = acting_slots(playing, observation)
    assert sorted(slot for rows in found.values() for slot in rows.tolist()) == [0, 1, 4, 5]
    assert all(rows.tolist() == sorted(rows.tolist()) for rows in found.values())
    assert list(found) == sorted(found)
