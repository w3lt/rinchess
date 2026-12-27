"""Independent memories: retention, sampling, ownership, and rejected commits."""

import gc
import itertools
import math
import weakref
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from replay_cases import (  # noqa: E402
    PAIR,
    RULES,
    Script,
    assert_same_rows,
    game,
    mate_in,
    planned,
    play,
)
from replay_games import reference_rows  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    PILOT_RULES,
    Episode,
    EpisodeError,
    ReplayConfig,
    ReplayMemory,
    StaleHandleError,
    TransitionId,
    pair_games,
    tiers,
)

AGENTS = ("anna", "ben", "cleo")


def memory(recent: int = 10, historical: int = 4, seed: int = 0, **changes: Any) -> ReplayMemory:
    config = ReplayConfig(recent_capacity=recent, historical_capacity=historical, **changes)
    return ReplayMemory("test", AGENTS, RULES, seed=seed, config=config)


def fill(found: ReplayMemory, lengths: Sequence[int], pair: tuple[str, str] = PAIR) -> None:
    """Commit one game of each length, each in its own generation."""
    for plies in lengths:
        generation = (found.generation or 0) + 1
        found.commit(generation, [game(plies, pair, generation)])


def rows(tier: tiers.Tier) -> list[tuple[int, int]]:
    """Return the generation and the ply of each row, in the order of the slots."""
    return [
        (tier.games[s].start.generation, p)
        for s, p in zip(tier.serials.tolist(), tier.plies.tolist(), strict=True)
    ]


def ids(tier: tiers.Tier) -> set[TransitionId]:
    return {
        TransitionId(tier.games[serial].id, ply)
        for serial, ply in zip(tier.serials.tolist(), tier.plies.tolist(), strict=True)
    }


# Retention


def test_the_small_trace_is_exact() -> None:
    """Recent capacity 3, historical 2, and the stream a to g in one game of seven plies."""
    letters = "abcdefg"
    episode = game(7)
    empty = tiers.Tier.empty()

    def letters_of(tier: tiers.Tier) -> list[str]:
        return [letters[ply] for ply in tier.plies]

    random = Script([(3, 2), (4, 0)])
    recent, evicted = empty.appended([(0, episode)], capacity=3)
    assert letters_of(recent) == ["e", "f", "g"]
    assert letters_of(evicted) == ["a", "b", "c", "d"]
    first = tiers.offer(empty, evicted.take(slice(2)), 0, 2, random)
    assert (letters_of(first.tier), first.seen) == (["a", "b"], 2)
    last = tiers.offer(first.tier, evicted.take(slice(2, None)), first.seen, 2, random)
    assert (letters_of(last.tier), last.seen) == (["d", "b"], 4)
    assert (last.replaced, last.discarded) == (1, 1)
    assert not random.expected


def test_every_eviction_is_equally_likely_to_be_retained() -> None:
    """All choices of a tiny reservoir, each as likely as any other."""
    evictions, capacity = 6, 2
    evicted = tiers.Tier.empty().appended([(0, game(evictions))], capacity=evictions)[0]
    bounds = range(capacity + 1, evictions + 1)
    found: Counter[int] = Counter()
    outcomes = list(itertools.product(*map(range, bounds)))
    for choices in outcomes:
        random = Script(zip(bounds, choices, strict=True))
        result = tiers.offer(tiers.Tier.empty(), evicted, 0, capacity, random)
        kept = result.tier.plies.tolist()
        assert len(set(kept)) == capacity
        found.update(kept)
    assert found == {ply: len(outcomes) * capacity // evictions for ply in range(evictions)}


def test_early_and_late_evictions_are_retained_alike() -> None:
    """Fixed seeds. Each count is binomial, and the bound is 4.5 standard deviations."""
    trials, evictions, capacity = 2000, 20, 5
    evicted = tiers.Tier.empty().appended([(0, game(evictions))], capacity=evictions)[0]
    found = np.zeros(evictions)
    for seed in range(trials):
        one = memory(recent=1, historical=capacity, seed=seed)
        state = tiers.offer(tiers.Tier.empty(), evicted, 0, capacity, one.streams("anna").reservoir)
        found[state.tier.plies] += 1
    p = capacity / evictions
    assert np.abs(found - trials * p).max() < 4.5 * math.sqrt(trials * p * (1 - p))


def test_a_memory_is_a_queue_and_a_sample_of_what_left_it() -> None:
    """A slow model with lists, over many wraparounds and games longer than the queue."""
    lengths = [4, 7, 21, 5, 4, 12, 9, 20, 6, 6, 15, 4, 18]
    for recent, historical in ((10, 4), (3, 2), (50, 7), (1, 1), (8, 0)):
        found = memory(recent, historical)
        queue: list[tuple[int, int]] = []
        kept: list[tuple[int, int]] = []
        seen = replaced = 0
        random = found.streams("anna").reservoir
        for generation, plies in enumerate(lengths, start=1):
            fill(found, [plies])
            for ply in range(plies):
                if len(queue) == recent:
                    row = queue.pop(0)
                    seen += 1
                    if seen <= historical:
                        kept.append(row)
                    elif historical and (slot := random.below(seen)) < historical:
                        kept[slot] = row
                        replaced += 1
                queue.append((generation, ply))
            mine = found.tiers("anna")
            assert rows(mine.recent) == queue
            assert rows(mine.historical) == kept
            assert not ids(mine.recent) & ids(mine.historical)
            stats = found.stats().agents["anna"]
            assert (stats.recent, stats.historical) == (len(queue), len(kept))
            assert (stats.evictions, stats.replacements) == (seen, replaced)
            assert stats.discards == seen - replaced - len(kept)
            assert stats.insertions == sum(lengths[:generation])
        assert found.state()["agents"]["anna"]["reservoir"] == random.state


def test_without_history_nothing_is_drawn() -> None:
    found = memory(recent=3, historical=0)
    before = found.state()["agents"]["anna"]["reservoir"]
    fill(found, [20, 20])
    stats = found.stats().agents["anna"]
    assert (stats.evictions, stats.discards, stats.historical) == (37, 37, 0)
    assert found.state()["agents"]["anna"]["reservoir"] == before


def test_both_players_get_every_action_and_nobody_else() -> None:
    found = memory(recent=100)
    games = [game(7, ordinal=0), game(7, ordinal=0, leg=1), game(5, ("anna", "cleo"))]
    report = found.commit(1, games[::-1])
    assert (report.games, report.plies, report.insertions) == (3, 19, 38)
    counts = {name: agent.insertions for name, agent in found.stats().agents.items()}
    assert counts == {"anna": 19, "ben": 14, "cleo": 5}
    assert ids(found.tiers("ben").recent) == {
        TransitionId(one.id, ply) for one in games[:2] for ply in range(7)
    }
    # The order is canonical, whatever the order of the arguments.
    order = [str(one.id) for one in found.tiers("anna").recent.games.values()]
    assert order == [str(one.id) for one in games]


def test_a_claim_is_one_transition() -> None:
    found = memory(recent=100)
    moves = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 claim:threefold-repetition:f6g8"
    assert found.commit(1, [play(planned(), moves)]).insertions == 16


def test_moves_before_the_start_are_no_transitions() -> None:
    found = memory(recent=100)
    report = found.commit(1, [play(planned("f2f3 e7e5"), "g2g4 d8h4")])
    assert (report.plies, report.insertions) == (2, 4)


def test_configurations_out_of_range_are_errors() -> None:
    wrong: list[dict[str, Any]] = [
        {"recent_capacity": 0},
        {"historical_capacity": -1},
        {"recent_probability": 1.1},
        {"recent_probability": math.nan},
        {"alpha": -0.1},
        {"alpha": 1.5},
        {"alpha": math.inf},
    ]
    for changes in wrong:
        with pytest.raises(ValueError, match=next(iter(changes))):
            ReplayConfig(**changes)
    config = ReplayConfig()
    assert (config.recent_capacity, config.historical_capacity) == (200_000, 50_000)
    assert (config.recent_probability, config.alpha) == (0.8, 1.0)
    for agents in (("a",), ("a", "a"), ("a", "")):
        with pytest.raises(ValueError, match="agents"):
            ReplayMemory("run", agents, RULES, seed=0)


# Sampling


def share(found: ReplayMemory, agent: str, count: int, choose: Callable[[Any], bool]) -> float:
    draws = found.draw(agent, count)
    return sum(map(choose, zip(draws.ids, draws.is_recent, strict=True))) / count


def near(share: float, p: float, count: int) -> bool:
    """Whether a share is within 4.5 standard deviations. All seeds are fixed."""
    return abs(share - p) < 4.5 * math.sqrt(p * (1 - p) / count) + 1e-12


COUNT = 20_000


@pytest.mark.parametrize(
    ("alpha", "p"), [(0.0, 1 / 2), (0.5, 1 / (1 + math.sqrt(5))), (1.0, 1 / 6), (0.3, None)]
)
def test_games_are_weighted_by_the_plies_that_are_retained(alpha: float, p: float | None) -> None:
    """Counts of 4 and 20, which have the ratio of 20 and 100 in the specification."""
    found = memory(recent=24, historical=0, alpha=alpha)
    fill(found, [4, 20])
    p = p if p is not None else 4**alpha / (4**alpha + 20**alpha)
    assert near(share(found, "anna", COUNT, lambda row: row[0].game.generation == 1), p, COUNT)


def test_evicted_plies_do_not_count_any_more() -> None:
    found = memory(recent=21, historical=0)
    fill(found, [4, 20])  # Three of the four plies are gone.
    for alpha, p in ((1.0, 1 / 21), (0.0, 1 / 2), (0.5, 1 / (1 + math.sqrt(20)))):
        tier = found.tiers("anna").recent
        random = found.streams("anna").draws
        chosen = [tier.choose(random, alpha) for _ in range(COUNT)]
        shares = np.bincount(chosen, minlength=21) / COUNT
        assert near(shares[0], p, COUNT), alpha
        # The plies of the other game are equally likely.
        assert all(near(one, (1 - p) / 20, COUNT) for one in shares[1:]), alpha


def test_the_historical_tier_has_its_own_counts() -> None:
    found = memory(recent=4, historical=30, recent_probability=0.0, alpha=0.0)
    fill(found, [20, 5, 4])
    assert found.stats().agents["anna"].historical == 25
    assert near(share(found, "anna", COUNT, lambda row: row[0].game.generation == 1), 0.5, COUNT)


def test_tiers_are_mixed_with_the_configured_probability() -> None:
    found = memory(recent=10, historical=4)
    fill(found, [20])
    assert near(share(found, "anna", COUNT, lambda row: bool(row[1])), 0.8, COUNT)
    stats = found.stats().agents["anna"]
    assert stats.drawn_recent + stats.drawn_historical == COUNT
    assert near(stats.drawn_recent / COUNT, 0.8, COUNT)


def test_a_single_tier_gets_all_draws() -> None:
    found = memory(recent=100, recent_probability=0.0)
    fill(found, [4])
    draws = found.draw("anna", 50)  # More than there are.
    assert draws.is_recent.all()
    assert len(set(draws.ids)) == 4


def test_impossible_draws_use_no_random_numbers() -> None:
    found = memory()
    state = found.state()
    with pytest.raises(ValueError, match="empty"):
        found.draw("anna", 1)
    fill(found, [4])
    with pytest.raises(ValueError, match="empty"):
        found.draw("cleo", 1)
    for size in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="batch_size"):
            found.draw("anna", size)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="agent"):
        found.draw("nobody", 1)
    for agent in AGENTS:
        assert found.state()["agents"][agent]["draws"] == state["agents"][agent]["draws"]


def test_agents_and_purposes_have_their_own_random_numbers() -> None:
    first, second = memory(), memory()
    fill(first, [20])
    fill(second, [20])
    expected = second.draw("ben", 30).ids
    first.draw("anna", 500)
    first.stats()
    first.freeze(2).release()
    assert first.draw("ben", 30).ids == expected
    # Drawing does not change what is retained later.
    fill(first, [21, 9])
    fill(second, [21, 9])
    for agent in PAIR:
        assert rows(first.tiers(agent).historical) == rows(second.tiers(agent).historical)
    assert rows(first.tiers("anna").historical) != rows(first.tiers("ben").historical)


# Rows


def test_rows_from_both_tiers_are_those_of_live_play() -> None:
    found = memory(recent=6, historical=8, recent_probability=0.5)
    fill(found, [9, 12, 5])
    draws = found.draw("anna", 64)
    assert 0 < draws.is_recent.sum() < 64
    batch = found.materialize(draws)
    assert_same_rows(batch, reference_rows(draws.rows, RULES))
    # Changing a batch changes nothing else.
    batch.before.pieces[:] = 0
    batch.codes[:] = 0
    assert_same_rows(found.materialize(draws), reference_rows(draws.rows, RULES))


def test_rows_do_not_change_when_the_last_other_copy_is_evicted() -> None:
    found = memory(recent=6, historical=0)
    fill(found, [6])
    draws = found.draw("anna", 10)
    expected = found.materialize(draws)
    fill(found, [20, 20])
    assert draws.ids[0].game.generation == 1
    assert_same_rows(found.materialize(draws), expected)


# Ownership


def alive(found: Sequence[weakref.ref[Episode]]) -> list[bool]:
    gc.collect()
    return [one() is not None for one in found]


def test_memories_are_independent_and_free_what_nobody_needs() -> None:
    found = memory(recent=8, historical=0)
    first = game(6, ("anna", "ben"), 1)
    reference = weakref.ref(first)
    expected = reference_rows([(first, ply) for ply in range(6)], RULES)
    name = first.id
    found.commit(1, [first])
    del first
    found.commit(2, [game(20, ("anna", "cleo"), 2)])
    # Anna has forgotten the game, Ben has all of it, and Cleo never had it.
    assert {row.game.generation for row in ids(found.tiers("anna").recent)} == {2}
    assert ids(found.tiers("ben").recent) == {TransitionId(name, ply) for ply in range(6)}
    assert {row.game.generation for row in ids(found.tiers("cleo").recent)} == {2}
    draws = found.draw("ben", 200)
    batch = found.materialize(draws)
    order = [row.ply for row in draws.ids]
    assert set(order) == set(range(6))
    assert np.array_equal(batch.before.pieces, expected.before.pieces[order])
    assert np.array_equal(batch.action, expected.action[order])
    draws.release()
    assert alive([reference]) == [True]
    found.commit(3, [game(20, ("ben", "cleo"), 3)])
    assert alive([reference]) == [False]


def test_views_and_draws_keep_games_until_they_are_released() -> None:
    found = memory(recent=6, historical=0)
    found.commit(1, [game(6)])
    reference = weakref.ref(next(iter(found.tiers("anna").recent.games.values())))
    view, draws = found.freeze(2), found.draw("anna", 3)
    fill(found, [20])
    assert found.stats().live_episodes == 2
    assert [one.id.generation for one in view.parents(PAIR)] == [1]
    view.release()
    assert alive([reference]) == [True]
    draws.release()
    assert alive([reference]) == [False]
    assert found.stats().live_episodes == 1
    with pytest.raises(StaleHandleError):
        view.parents(PAIR)
    for use in (lambda: draws.ids, lambda: draws.rows, lambda: found.materialize(draws)):
        with pytest.raises(StaleHandleError):
            use()


def test_draws_belong_to_one_memory() -> None:
    first, second = memory(), memory()
    fill(first, [4])
    fill(second, [4])
    with pytest.raises(StaleHandleError, match="another"):
        second.materialize(first.draw("anna", 1))


def test_old_games_are_reclaimed_over_many_generations() -> None:
    found = memory(recent=30, historical=5)
    references = []
    for generation in range(1, 40):
        one = game(4 + generation % 17, generation=generation)
        references.append(weakref.ref(one))
        found.commit(generation, [one])
        del one
        stats = found.stats()
        living = sum(alive(references))
        # At most five rows in each reservoir, and nine games of four plies or more in 30 rows.
        assert living == stats.live_episodes <= 2 * 5 + 9
    assert stats.payload_bytes == sum(len(held.actions) for r in references if (held := r()))


def test_games_that_only_the_history_needs_are_counted_separately() -> None:
    found = memory(recent=5, historical=3)
    fill(found, [20, 5])
    stats = found.stats()
    assert (stats.live_episodes, stats.sparse_episodes) == (2, 1)
    assert stats.sparse_bytes == 20 * 5
    assert stats.payload_bytes == 25 * 5


# Rejected commits


def forged() -> dict[str, tuple[str, Callable[[Episode], list[Episode]]]]:
    """Return messages and changes of the last of several games."""

    def changed(**changes: Any) -> Callable[[Episode], list[Episode]]:
        return lambda one: [replace(one, start=replace(one.start, **changes))]

    return {
        "an illegal prefix": ("move 0", changed(**_random(b"\x01\x02"))),
        "a forged action": (
            "action 0",
            lambda one: [replace(one, actions=b"\3" + one.actions[1:])],
        ),
        "another end": ("ended", lambda one: [replace(one, end=replace(one.end, reward=0.0))]),
        "an unfinished game": ("not over", lambda one: [replace(one, actions=one.actions[:-5])]),
        "an empty game": ("nothing", lambda one: [replace(one, actions=b"")]),
        "the same game twice": ("twice", lambda one: [one, one]),
        "legs of different starts": (
            "same start",
            lambda one: [one, replace(play(planned("f2f3 e7e5", 9), "g2g4 d8h4", leg=1))],
        ),
        "another run": ("run", changed(run="other")),
        "another seed": ("run", changed(seed=5)),
        "another generation": ("generation", changed(generation=7)),
        "unknown agents": ("agents", changed(pair=("anna", "zoe"))),
        "other rules": ("rules", changed(rules=PILOT_RULES)),
        "games for evaluation": ("evaluation", changed(purpose="evaluation")),
        "another schema": ("schema", changed(schema=2)),
    }  # fmt: skip


def _random(moves: bytes) -> dict[str, Any]:
    source = planned("e2e4").requested
    return {"moves": moves, "requested": source, "realized": source}


@pytest.mark.parametrize("name", forged())
def test_one_wrong_game_changes_nothing(name: str) -> None:
    message, change = forged()[name]
    found, control = memory(recent=6, historical=5), memory(recent=6, historical=5)
    fill(found, [20])
    fill(control, [20])
    state, stats = found.state(), found.stats()
    good = [game(9, generation=2, ordinal=n) for n in range(2)]
    last = replace(game(7, generation=2, ordinal=9), start=planned(generation=2, ordinal=9))
    wrong = change(last)
    if name == "legs of different starts":
        wrong[1] = replace(wrong[1], start=replace(wrong[1].start, generation=2))
    with pytest.raises(EpisodeError, match=message):
        found.commit(2, [*good, *wrong])
    assert (found.state(), found.stats()) == (state, stats)
    # Everything goes on as if nothing had happened.
    for one in (found, control):
        one.commit(2, [*good, last])
    assert found.state() == control.state()
    for agent in PAIR:
        assert rows(found.tiers(agent).historical) == rows(control.tiers(agent).historical)
        assert found.draw(agent, 40).ids == control.draw(agent, 40).ids


def test_one_leg_is_accepted_and_a_missing_one_is_visible() -> None:
    # A memory does not know the plan. Whoever has it compares the identities.
    start = planned("f2f3 e7e5", generation=1)
    games = pair_games([start])
    found = memory(recent=20)
    episode = play(start, "g2g4 d8h4", leg=1)
    report = found.commit(1, [episode])
    assert (report.games, report.insertions) == (1, 4)
    assert {game.id for game in games} - {episode.id} == {games[0].id}


def test_generations_only_go_forward() -> None:
    found = memory()
    fill(found, [4, 4])
    for generation in (1, 2):
        with pytest.raises(EpisodeError, match="after 2"):
            found.commit(generation, [game(4, generation=generation)])
        with pytest.raises(EpisodeError, match="after 2"):
            found.freeze(generation)
    with pytest.raises(EpisodeError, match="no games"):
        found.commit(3, [])
    found.commit(8, [game(4, generation=8)])


def test_an_interruption_while_committing_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    found, control = memory(recent=6, historical=5), memory(recent=6, historical=5)
    for one in (found, control):
        fill(one, [20])
    state, calls = found.state(), []
    offer = tiers.offer

    def interrupted(*arguments: Any) -> Any:
        calls.append(offer(*arguments))
        if len(calls) == 2:  # After the random numbers of the second player were used.
            raise KeyboardInterrupt
        return calls[-1]

    monkeypatch.setattr(tiers, "offer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        found.commit(2, [game(20, generation=2)])
    assert found.state() == state
    monkeypatch.undo()
    fill(found, [20])
    fill(control, [20])
    assert found.state() == control.state()


def test_the_configuration_of_a_memory_is_fixed() -> None:
    # Another capacity in the middle of a run would break the law of the reservoir, and a
    # larger one would fill it with rows that do not exist.
    found = memory(recent=4, historical=2)
    fill(found, [20])
    with pytest.raises(AttributeError):
        found.config = ReplayConfig(recent_capacity=4, historical_capacity=30)  # type: ignore[misc]
    assert found.config.historical_capacity == 2


def test_the_state_is_plain_data() -> None:
    import json

    found = memory()
    fill(found, [20])
    found.draw("anna", 3)
    state = found.state()
    assert json.loads(json.dumps(state)) == state
    assert state["generation"] == 1
    assert state["agents"]["anna"]["evictions"] == 10
    assert mate_in(5).endswith("d1h5")
