"""Two generations from planning to an update, and deliberate errors that must be noticed."""

from collections.abc import Callable
from dataclasses import replace
from types import ModuleType
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import rinchess_rl.replay as package  # noqa: E402
import test_replay_memory  # noqa: E402
import test_replay_records  # noqa: E402
import test_replay_starts  # noqa: E402
from mutants import mutant  # noqa: E402
from replay_cases import PAIR, RULES, assert_same_rows, mate_in  # noqa: E402
from replay_games import Driver, reference_rows  # noqa: E402
from rinchess_rl import END_REASONS  # noqa: E402
from rinchess_rl.learning import Agent, ChessTransitions, Learner  # noqa: E402
from rinchess_rl.model import ModelInputs, build_model, preset  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    Episode,
    GameId,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    StartConfig,
    describe_draws,
    episodes,
    memory,
    pair_games,
    starts,
    tiers,
)

QUOTAS = {Source.STANDARD: 2, Source.RANDOM: 1, Source.ALTERNATIVE: 2, Source.REVERSE: 2}


def two_generations(slots: int, order: list[int] | None = None) -> tuple[ReplayMemory, Any]:
    """Play a generation with known mates, and one with starts that were derived from it."""
    config = ReplayConfig(recent_capacity=300, historical_capacity=60)
    found = ReplayMemory("test", ("ben", "anna", "cleo"), RULES, seed=1, config=config)
    every_distance = ((1, 4, 1),)
    planner = Planner(
        "test", RULES, seed=1, config=StartConfig(quotas=QUOTAS, buckets=every_distance)
    )
    plans = []
    for generation in (1, 2):
        view = found.freeze(generation)
        pairs = found.pairs if order is None else found.pairs[::-1]
        planned = {pair: planner.plan(pair, generation, view) for pair in pairs}
        view.release()
        games = [one for pair in found.pairs for one in pair_games(planned[pair])]
        # Every standard game of the first generation is a mate in 4 to 7 plies.
        scripts = {
            one.id: mate_in(4 + number % 4).split()
            for number, one in enumerate(games)
            if generation == 1 and one.start.realized == Source.STANDARD
        }
        played = Driver(5, scripts).play(games, RULES, slots=slots, order=order)
        found.commit(generation, played)
        plans.append(planned)
    return found, plans


@pytest.fixture(scope="module")
def trained() -> tuple[ReplayMemory, Any]:
    return two_generations(slots=16)


def test_the_second_generation_starts_in_games_of_the_first(trained: Any) -> None:
    found, plans = trained
    for pair, planned in plans[1].items():
        assert {start.realized for start in planned} == set(QUOTAS)
        for start in planned:
            if start.lineage is not None:
                assert start.lineage.parent.pair == pair
                assert start.lineage.parent.generation == 1
    stats = found.stats()
    assert all(one.recent == 300 and one.historical == 60 for one in stats.agents.values())


def test_nothing_depends_on_slots_or_the_order_of_pairs(trained: Any) -> None:
    found, plans = trained
    again, others = two_generations(slots=7, order=[3, 6, 0, 5, 1, 4, 2])
    assert others == plans
    assert again.state() == found.state()
    for agent in found.agents:
        for one, two in zip(
            (found.tiers(agent).recent, found.tiers(agent).historical),
            (again.tiers(agent).recent, again.tiers(agent).historical),
            strict=True,
        ):
            assert np.array_equal(one.serials, two.serials)
            assert np.array_equal(one.plies, two.plies)
            assert [e.id for e in one.games.values()] == [e.id for e in two.games.values()]
            assert [e.actions for e in one.games.values()] == [
                e.actions for e in two.games.values()
            ]
        assert again.streams(agent).draws.state == found.streams(agent).draws.state


def tiny_batch(found: ReplayMemory) -> tuple[Any, ChessTransitions]:
    """Draw until a batch has rows from both tiers, a mate, and a cutoff."""
    for _ in range(200):
        draws = found.draw("anna", 16)
        rows = found.materialize(draws)
        reasons = {END_REASONS.get(int(reason)) for reason in rows.reason}
        if {"checkmate", "max-plies"} <= reasons and 0 < draws.is_recent.sum() < 16:
            return draws, rows
        draws.release()
    raise AssertionError("no such batch")


def test_a_mixed_batch_updates_tiny_and_changes_no_game(trained: Any) -> None:
    found, _ = trained
    stored = {
        episode.id: (episode.start, episode.actions, episode.end)
        for agent in found.agents
        for tier in (found.tiers(agent).recent, found.tiers(agent).historical)
        for episode in tier.games.values()
    }
    draws, rows = tiny_batch(found)
    assert_same_rows(rows, reference_rows(draws.rows, RULES))
    agent = Agent(build_model(preset("tiny"), seed=0))
    learner: Learner[ModelInputs] = Learner(agent)
    cutoff = int(np.flatnonzero(rows.truncated)[0])
    live = np.flatnonzero(~rows.terminated).tolist()
    batch = rows.encode(agent)
    with torch.no_grad():
        following = agent(batch.next_inputs)  # Both networks are still the same.
        legal = batch.next_legal
        assert legal is not None
        best = following.masked_fill(~legal, -torch.inf).amax(dim=1)[live.index(cutoff)].item()
    assert abs(best) > 1e-4
    report = learner.update(batch)
    assert np.isfinite(report.loss)
    assert report.gradient_norm > 0
    # Two separate computations in FP32, so not equal to the last bit.
    assert report.targets[cutoff].item() == pytest.approx(-best, abs=1e-5)
    mates = rows.reward == 1
    assert mates.any()
    assert (report.targets.numpy()[mates] == 1.0).all()
    # Neither drawing nor learning has changed anything that is stored.
    for tier in (found.tiers("anna").recent, found.tiers("anna").historical):
        for episode in tier.games.values():
            assert (episode.start, episode.actions, episode.end) == stored[episode.id]
    assert_same_rows(found.materialize(draws), rows)
    counts = describe_draws([draws])
    assert (counts.rows, counts.recent + counts.historical) == (16, 16)
    assert counts.unique == len(set(draws.ids))


def test_no_origin_of_a_game_reaches_the_network(trained: Any) -> None:
    found, _ = trained
    draws = found.draw("anna", 32)
    renamed = [
        (
            Episode(
                replace(e.start, seed=9, ordinal=77, purpose="?"), 1 - e.leg,
                e.actions, e.end,
            ),
            ply,
        )
        for e, ply in draws.rows
    ]  # fmt: skip
    assert_same_rows(package.rebuild(renamed), found.materialize(draws))


# Deliberate errors. Each must be noticed by the test that exists for it.


def use(monkeypatch: pytest.MonkeyPatch, module: ModuleType, *names: str) -> None:
    """Replace these names wherever the package and its tests use them."""
    places = [memory, starts, tiers, episodes, package]
    places += [test_replay_memory, test_replay_records, test_replay_starts]
    for name in names:
        for place in places:
            if hasattr(place, name):
                monkeypatch.setattr(place, name, getattr(module, name))


def insertion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offer rows to the reservoir when they are inserted."""
    wrong = mutant(
        memory,
        "capacity = self.config.historical_capacity",
        "capacity = self.config.historical_capacity\n"
        "        evicted = Tier.empty().appended(games, 10**6)[0]",
    )
    use(monkeypatch, wrong, "ReplayMemory")


def bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw from one number too many."""
    wrong = mutant(tiers, "random.below(number)", "random.below(number + 1)")
    use(monkeypatch, wrong, "offer")


def original_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """Weight games by all of their plies and not by those that are retained."""
    old = "np.sqrt(self.counts) if alpha == 0.5 else"
    new = "np.array([e.plies**alpha for e in self.games.values()], float) if alpha else"
    wrong = mutant(tiers, old, new)
    monkeypatch.setattr(tiers.Tier, "_sums", wrong.Tier._sums)


def union(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept parents that only one of the players has."""
    wrong = mutant(
        memory,
        "for serial, episode in complete[0].items()\n            if serial in complete[1] and",
        "for serial, episode in sorted((complete[0] | complete[1]).items())\n"
        "            if episode.start.pair == pair and",
    )
    use(monkeypatch, wrong, "ReplayMemory")


def no_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Forget all repetitions from before the start, but keep the last eight positions."""
    rebuild = package.rebuild

    def wrong(rows: Any, workers: int | None = None) -> ChessTransitions:
        found = rebuild(rows, workers)
        found.before.context[:, 8] = 1
        return found

    monkeypatch.setattr(test_replay_records, "rebuild", wrong)


def reset_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return the first position of the next game instead of the last one of this game."""
    rebuild = package.rebuild

    def wrong(rows: Any, workers: int | None = None) -> ChessTransitions:
        found = rebuild(rows, workers)
        first = rebuild([(episode, 0) for episode, _ in rows], workers)
        return replace(found, after=first.before)

    monkeypatch.setattr(test_replay_records, "rebuild", wrong)


def declared_move(monkeypatch: pytest.MonkeyPatch) -> None:
    """Play the move of a claim that declares one."""
    rebuild = package.rebuild

    def wrong(rows: Any, workers: int | None = None) -> ChessTransitions:
        found = rebuild(rows, workers)
        for row in np.flatnonzero(found.codes[:, 0] == 3).tolist():
            origin, target = found.codes[row, 2], found.codes[row, 3]
            seen = found.after.pieces[row]
            seen[target], seen[origin] = seen[origin], 0
        return found

    monkeypatch.setattr(test_replay_records, "rebuild", wrong)


def shifted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start one ply too early."""
    wrong = mutant(
        starts, "ply = parent.plies - distance", "ply = max(0, parent.plies - distance - 1)"
    )
    use(monkeypatch, wrong, "Planner")


def replacement_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the replacement be the first move that is played, and not the last one before."""
    wrong = mutant(
        starts,
        "moves=_native.continuation(parent.packed(), ply, rules) + other",
        "moves=_native.continuation(parent.packed(), ply, rules)",
    )
    use(monkeypatch, wrong, "Planner")


type Check = Callable[[], None]


FAULTS: dict[Callable[[pytest.MonkeyPatch], None], tuple[Check, ...]] = {
    insertion: (test_replay_memory.test_a_memory_is_a_queue_and_a_sample_of_what_left_it,),
    bound: (
        test_replay_memory.test_the_small_trace_is_exact,
        test_replay_memory.test_every_eviction_is_equally_likely_to_be_retained,
    ),
    original_length: (test_replay_memory.test_evicted_plies_do_not_count_any_more,),
    union: (
        test_replay_starts.test_parents_are_complete_in_both_recent_tiers,
        test_replay_starts.test_parents_equal_a_direct_intersection_of_all_rows,
    ),
    no_prefix: (test_replay_records.test_repetitions_older_than_the_frames_are_known,),
    reset_state: (test_replay_records.test_the_last_row_survives_an_immediate_reset,),
    declared_move: (
        lambda: test_replay_records.test_rows_of_special_games_equal_the_reference(
            "threefold declared"
        ),
    ),
    shifted: (test_replay_starts.test_the_worked_reverse_starts,),
    replacement_row: (test_replay_starts.test_the_worked_alternative,),
}


@pytest.mark.parametrize("fault", FAULTS, ids=lambda fault: fault.__name__)
def test_deliberate_errors_are_noticed(
    fault: Callable[[pytest.MonkeyPatch], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    for check in FAULTS[fault]:
        check()
    fault(monkeypatch)
    for check in FAULTS[fault]:
        with pytest.raises((AssertionError, KeyError)):
            check()


def test_identities_of_both_generations_are_different(trained: Any) -> None:
    _, plans = trained
    ids = [one.id for plan in plans for s in plan.values() for one in pair_games(s)]
    assert len(set(ids)) == len(ids) == 2 * 3 * 14
    assert GameId("test", 1, PAIR, 0, 0) in ids
