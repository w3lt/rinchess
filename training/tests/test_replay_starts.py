"""Planned starts: quotas, generated prefixes, possible parents, and derived starts."""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from replay_cases import PAIR, RULES, cut, game, mate_in, planned, play  # noqa: E402
from replay_games import Driver  # noqa: E402
from rinchess_rl import Start, VectorChessEnv, _native  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    PILOT_RULES,
    Episode,
    EpisodeError,
    GameId,
    GameRules,
    Lineage,
    ParentView,
    PlannedGame,
    PlannedStart,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    StaleHandleError,
    StartConfig,
    describe_games,
    describe_starts,
    pair_games,
    rebuild,
    starts,
    to_uci,
)

AGENTS = ("anna", "ben", "cleo", "dora")
REQUESTED = {
    Source.STANDARD: 8,
    Source.RANDOM: 5,
    Source.CAPTURES: 3,
    Source.ALTERNATIVE: 2,
    Source.REVERSE: 2,
}
LONG = GameRules(draw_policy="explicit", max_plies=200, perspective="actor", history=8)


def only(source: Source, count: int, **changes: Any) -> StartConfig:
    """Return a configuration that asks for nothing else."""
    return StartConfig(quotas={source: count}, **changes)


def view(episodes: Iterable[Episode] = (), generation: int = 2) -> ParentView:
    """Return a view with these parents of the pair, which are not filtered."""
    return ParentView(generation, {PAIR: tuple(episodes)})


def plan(
    config: StartConfig | None = None,
    parents: Iterable[Episode] = (),
    seed: int = 0,
    rules: GameRules = RULES,
) -> tuple[PlannedStart, ...]:
    planner = Planner("test", rules, seed=seed, config=config)
    return planner.plan(PAIR, 2, view(parents))


def line(start: PlannedStart) -> list[str]:
    return to_uci(start.moves).split()


def near(count: int, p: float, trials: int) -> bool:
    """Whether a count is within 4.5 standard deviations. All seeds are fixed."""
    return abs(count - p * trials) < 4.5 * math.sqrt(p * (1 - p) * trials) + 1e-9


# Quotas


def six_pairs(order: Sequence[int] = range(6)) -> dict[Any, tuple[PlannedStart, ...]]:
    memory = ReplayMemory("run", AGENTS, PILOT_RULES, seed=3)
    planner = Planner("run", PILOT_RULES, seed=3)
    frozen = memory.freeze(0)
    return {memory.pairs[n]: planner.plan(memory.pairs[n], 0, frozen) for n in order}


def test_six_pairs_get_exact_quotas_and_visible_fallbacks() -> None:
    plans = six_pairs()
    assert len(plans) == 6
    for found in plans.values():
        assert [start.ordinal for start in found] == list(range(20))
        assert Counter(start.requested for start in found) == REQUESTED
        assert Counter(start.realized for start in found) == {
            Source.STANDARD: 12, Source.RANDOM: 5, Source.CAPTURES: 3,
        }  # fmt: skip
        assert all((start.fallback is None) == (not start.requested.is_derived) for start in found)
    all_starts = [start for found in plans.values() for start in found]
    games = pair_games(all_starts)
    assert len({one.id for one in games}) == len(games) == 240
    assert Counter(one.start.realized for one in games) == {
        Source.STANDARD: 144, Source.RANDOM: 60, Source.CAPTURES: 36,
    }  # fmt: skip
    for agent in AGENTS:
        assert sum(one.id.white == agent for one in games) == 60
        assert sum(one.id.black == agent for one in games) == 60
    # Every pair shuffles its tickets on its own.
    assert len({tuple(s.requested for s in found) for found in plans.values()}) > 1


def test_the_order_of_pairs_does_not_matter() -> None:
    assert six_pairs() == six_pairs([4, 2, 5, 0, 3, 1])


def test_both_legs_have_the_same_history_and_exchanged_colors() -> None:
    games = pair_games(plan(only(Source.RANDOM, 6)))
    for white, black in zip(games[::2], games[1::2], strict=True):
        assert white.start is black.start
        assert (white.id.white, white.id.black) == (black.id.black, black.id.white) == PAIR
    env = RULES.environment(12)
    seen = env.reset([one.env_start for one in games])
    for name, array in seen.model_inputs().items():
        assert np.array_equal(array[::2], array[1::2]), name


def test_a_view_of_another_run_is_an_error() -> None:
    memory = ReplayMemory("test", PAIR, RULES, seed=0)
    planner = Planner("test", RULES, seed=0)
    assert len(planner.plan(PAIR, 0, memory.freeze(0))) == 20
    for other in (
        ReplayMemory("other", PAIR, RULES, seed=0),
        ReplayMemory("test", PAIR, RULES, seed=1),
        ReplayMemory("test", PAIR, replace(RULES, max_plies=41), seed=0),
    ):
        with pytest.raises(ValueError, match="other rules, another run, or another seed"):
            planner.plan(PAIR, 0, other.freeze(0))


def test_requests_that_do_not_fit_are_errors() -> None:
    planner = Planner("test", RULES, seed=0)
    with pytest.raises(ValueError, match="generation"):
        planner.plan(PAIR, 3, view())
    with pytest.raises(ValueError, match="pair"):
        planner.plan(("anna", "zoe"), 2, view())
    released = view()
    released.release()
    with pytest.raises(StaleHandleError):
        planner.plan(PAIR, 2, released)
    wrong: list[dict[str, Any]] = [
        {"quotas": {}},
        {"quotas": {Source.RANDOM: -1}},
        {"random_depth": 0},
        {"capture_depth": 0},
        {"capture_weight": 0},
        {"attempts": 0},
        {"buckets": ()},
        {"buckets": ((0, 4, 1),)},
        {"buckets": ((4, 3, 1),)},
        {"buckets": ((1, 4, 0),)},
    ]
    for changes in wrong:
        with pytest.raises(ValueError, match=next(iter(changes))):
            StartConfig(**changes)


# Generated prefixes


def test_depths_are_uniform_and_include_both_ends() -> None:
    for source, limit in ((Source.RANDOM, 80), (Source.CAPTURES, 160)):
        found = [len(line(start)) for start in plan(only(source, 2500))]
        assert (min(found), max(found)) == (1, limit)
    counts = Counter(len(line(s)) for s in plan(only(Source.RANDOM, 3000, random_depth=3)))
    assert set(counts) == {1, 2, 3}
    assert all(near(count, 1 / 3, 3000) for count in counts.values())


def test_every_prefix_is_a_legal_game_that_goes_on() -> None:
    quotas = {Source.RANDOM: 150, Source.CAPTURES: 150}
    for start in plan(StartConfig(quotas=quotas)):
        board = chess.Board()
        for move in line(start):
            board.push(board.parse_uci(move))
            assert board.outcome(claim_draw=False) is None
        VectorChessEnv(1, draw_policy="explicit").reset(Start(moves=to_uci(start.moves)))


def test_captures_are_preferred_by_their_weight() -> None:
    """Compare the captures among first possible ones with four tickets for each."""
    expected = taken = variance = 0.0
    for start in plan(only(Source.CAPTURES, 300)):
        board = chess.Board()
        for move in line(start):
            moves = list(board.legal_moves)
            captures = sum(map(board.is_capture, moves))
            p = 4 * captures / (4 * captures + len(moves) - captures)
            expected += p
            variance += p * (1 - p)
            taken += board.is_capture(board.parse_uci(move))
            board.push_uci(move)
    assert expected > 1000
    # Games that end early are rejected, which hardly changes the share.
    assert abs(taken - expected) < 4.5 * math.sqrt(variance)


def test_failed_attempts_are_repeated_up_to_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    normal = plan(only(Source.RANDOM, 3))
    tried: list[int] = []
    failures = 63

    def failing(rng: Any, depth: int, *arguments: Any) -> bytes | None:
        tried.append(depth)
        return None if len(tried) <= failures else _native.playout(rng, depth, *arguments)

    monkeypatch.setattr(starts, "playout", failing)
    last = plan(only(Source.RANDOM, 3))
    assert (last[0].attempts, last[0].realized) == (64, Source.RANDOM)
    assert len(line(last[0])) == tried[63]
    assert len(set(tried[:64])) > 20  # The depth is drawn again every time.
    assert last[1:] == normal[1:]  # The other tickets have their own random numbers.

    tried.clear()
    failures = 64
    exhausted = plan(only(Source.RANDOM, 3))
    assert (exhausted[0].attempts, exhausted[0].realized) == (64, Source.STANDARD)
    assert exhausted[0].fallback == "no random game reached its depth"
    assert exhausted[0].moves == b""
    assert exhausted[1:] == normal[1:]


# Possible parents


def committed(
    lengths: Sequence[tuple[Any, int]], recent: int = 1000, historical: int = 0
) -> ReplayMemory:
    config = ReplayConfig(recent_capacity=recent, historical_capacity=historical)
    memory = ReplayMemory("test", AGENTS, RULES, seed=0, config=config)
    for generation, (pair, plies) in enumerate(lengths, start=1):
        memory.commit(generation, [game(plies, pair, generation)])
    return memory


def parents(memory: ReplayMemory, pair: Any = PAIR) -> list[int]:
    assert memory.generation is not None
    found = memory.freeze(memory.generation + 1).parents(pair)
    return [episode.id.generation for episode in found]


def test_parents_are_complete_in_both_recent_tiers() -> None:
    other = ("anna", "cleo")
    memory = committed([(PAIR, 6), (PAIR, 5), (other, 9)], recent=20, historical=100)
    assert parents(memory) == [1, 2]
    assert parents(memory, other) == [3]
    assert parents(memory, ("ben", "cleo")) == []
    # One ply of the first game leaves Anna's recent tier, but Ben still has all of it.
    memory.commit(4, [game(4, other, 4)])
    assert memory.tiers("anna").historical.plies.tolist() == [0, 1, 2, 3]
    assert parents(memory) == [2]
    memory.commit(5, [game(20, other, 5)])
    assert len(memory.tiers("anna").historical) == 24
    assert parents(memory) == []


def test_parents_equal_a_direct_intersection_of_all_rows() -> None:
    generator = np.random.default_rng(0)
    memory = committed([], recent=60, historical=10)
    for generation in range(1, 25):
        games = []
        for number, pair in enumerate(memory.pairs):
            if generator.random() < 0.5:
                games.append(game(int(generator.integers(4, 22)), pair, generation, number))
        if not games:
            continue
        memory.commit(generation, games)
        frozen = memory.freeze(generation + 1)
        for pair in memory.pairs:
            rows = [
                {
                    (memory.tiers(agent).recent.games[serial].id, ply)
                    for serial, ply in zip(
                        memory.tiers(agent).recent.serials.tolist(),
                        memory.tiers(agent).recent.plies.tolist(),
                        strict=True,
                    )
                }
                for agent in pair
            ]
            both = Counter(name for name, _ in rows[0] & rows[1])
            lengths = {
                episode.id: episode.plies
                for agent in pair
                for episode in memory.tiers(agent).recent.games.values()
            }
            expected = sorted(name for name, count in both.items() if count == lengths[name])
            assert [episode.id for episode in frozen.parents(pair)] == expected


def test_derived_starts_and_their_fallbacks_are_no_parents() -> None:
    memory = committed([(PAIR, 6)])
    config = StartConfig(quotas={Source.ALTERNATIVE: 2, Source.REVERSE: 2, Source.RANDOM: 1})
    planner = Planner("test", RULES, seed=0, config=config)
    second = planner.plan(PAIR, 2, memory.freeze(2))
    assert {start.realized for start in second} >= {Source.ALTERNATIVE, Source.REVERSE}
    memory.commit(2, Driver(0).play(pair_games(second), RULES))
    fallback = planned(generation=3, requested=Source.REVERSE, fallback="none")
    memory.commit(3, [play(fallback, mate_in(4))])
    found = memory.freeze(4).parents(PAIR)
    assert {episode.start.requested for episode in found} == {Source.STANDARD, Source.RANDOM}
    assert [episode.id.generation for episode in found] == [1, 2, 2]


FIRST = GameId("test", 1, PAIR, 0, 0)
"""A game that ended with f2f3 e7e5 g2g4 d8h4 mate."""


def derived(source: Source, moves: str, ply: int, **changes: Any) -> PlannedStart:
    """Return a start that claims to continue the first game after some of its plies."""
    names: dict[str, Any] = {"parent": FIRST, "ply": ply, "replacement": None, "distance": None}
    names |= changes
    bucket = names.pop("bucket", (1, 4) if source == Source.REVERSE else None)
    return planned(
        moves,
        generation=2,
        requested=source,
        realized=source,
        bucket=bucket,
        lineage=Lineage(**names),
    )


FORGED: dict[str, tuple[str, PlannedStart]] = {
    "a parent that never existed": (
        "no possible parent",
        derived(
            Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 2,
            replacement="g2g3", parent=replace(FIRST, start=99),
        ),
    ),
    "the other leg, which was not committed": (
        "no possible parent",
        derived(Source.REVERSE, "f2f3 e7e5 g2g4", 3, distance=1, parent=replace(FIRST, leg=1)),
    ),
    "another legal prefix": (
        "moves", derived(Source.ALTERNATIVE, "a2a3 a7a6 g2g3", 2, replacement="g2g3"),
    ),
    "the same position in another order": (
        "moves",
        derived(Source.ALTERNATIVE, "g2g3 e7e5 f2f3", 2, replacement="g2g3"),
    ),
    "the move that was played": (
        "replacement", derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g4", 2, replacement="g2g4"),
    ),
    "another move than the named one": (
        "moves", derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 2, replacement="h2h3"),
    ),
    "a replacement that is not legal": (
        "replacement", derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 2, replacement="g2g5"),
    ),
    "a ply behind the end": (
        "replacement", derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 77, replacement="g2g3"),
    ),
    "a negative ply": (
        "replacement", derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", -1, replacement="g2g3"),
    ),
    "a wrong distance": ("distance", derived(Source.REVERSE, "f2f3 e7e5 g2g4", 3, distance=2)),
    "a distance behind the start": (
        "distance", derived(Source.REVERSE, "f2f3", -1, distance=5, bucket=(5, 8)),
    ),
    "a reversed game with another prefix": (
        "moves", derived(Source.REVERSE, "a2a3 a7a6 b2b3", 3, distance=1),
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", FORGED)
def test_a_start_that_does_not_follow_from_its_parent_is_an_error(name: str) -> None:
    message, wrong = FORGED[name]
    memory, control = committed([(PAIR, 4)]), committed([(PAIR, 4)])
    before = memory.state()
    good = game(6, PAIR, 2, ordinal=1)
    with pytest.raises(EpisodeError, match=message):
        memory.commit(2, [good, play(wrong), play(wrong, leg=1)])
    assert memory.state() == before
    for one in (memory, control):
        one.commit(2, [good])
    assert memory.state() == control.state()


def test_genuine_derived_starts_are_accepted() -> None:
    alternative = derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 2, replacement="g2g3")
    reverse = replace(derived(Source.REVERSE, "f2f3 e7e5 g2g4", 3, distance=1), ordinal=1)
    memory = committed([(PAIR, 4)])
    memory.commit(2, [play(start, leg=leg) for start in (alternative, reverse) for leg in (0, 1)])


def test_a_parent_must_be_possible_when_its_child_is_committed() -> None:
    child = play(derived(Source.ALTERNATIVE, "f2f3 e7e5 g2g3", 2, replacement="g2g3"))
    # Only the last three plies are still in the recent tiers. A start cannot be planned from
    # this game any more, so its child cannot be from this generation.
    with pytest.raises(EpisodeError, match="no possible parent"):
        committed([(PAIR, 4)], recent=3, historical=9).commit(2, [child])
    # A child is no parent, although the memory has all of it.
    memory = committed([(PAIR, 4)])
    memory.commit(2, [child])
    ply, other = 0, _native.replacements(child.packed(), 0, RULES.native())[0]
    grandchild = planned(
        "f2f3 e7e5 g2g3 " + to_uci(other),
        generation=3,
        requested=Source.ALTERNATIVE,
        realized=Source.ALTERNATIVE,
        lineage=Lineage(child.id, ply, replacement=to_uci(other)),
    )
    with pytest.raises(EpisodeError, match="no possible parent"):
        memory.commit(3, [play(grandchild)])


def test_only_a_mate_can_be_reversed() -> None:
    memory = committed([])
    parent = cut(planned(), 40)
    assert not parent.is_mate
    memory.commit(1, [parent])
    moves = to_uci(_native.continuation(parent.packed(), 39, RULES.native()))
    start = derived(Source.REVERSE, moves, 39, distance=1)
    with pytest.raises(EpisodeError, match="mate"):
        memory.commit(2, [play(start)])


def test_a_view_does_not_see_later_games() -> None:
    memory = committed([(PAIR, 6)])
    frozen = memory.freeze(2)
    planner = Planner("test", RULES, seed=0)
    expected = planner.plan(PAIR, 2, frozen)
    memory.commit(2, [game(21, PAIR, 2)])
    assert planner.plan(PAIR, 2, frozen) == expected


# Alternative


def options(parent: Episode) -> dict[int, list[str]]:
    """Return all possible replacements by python-chess."""
    board = chess.Board()
    for name in line(parent.start):
        board.push_uci(name)
    played = rebuild([(parent, ply) for ply in range(parent.plies)])
    found: dict[int, list[str]] = {}
    for ply, (kind, _, origin, target, promotion) in enumerate(played.codes.tolist()):
        if kind != 1:
            break
        flip = 0 if board.turn else 56
        move = chess.Move(origin ^ flip, target ^ flip, promotion + 1 if promotion else None)
        for other in list(board.legal_moves):
            board.push(other)
            if other != move and board.outcome(claim_draw=False) is None:
                found.setdefault(ply, []).append(other.uci())
            board.pop()
        board.push(move)
    return found


def test_the_worked_alternative() -> None:
    parent = play(planned(), "f2f3 e7e5 g2g4 d8h4")
    found = plan(only(Source.ALTERNATIVE, 1500), [parent])
    lines = {" ".join(line(start)): start for start in found}
    start = lines["f2f3 e7e5 g2g3"]
    assert start.lineage is not None
    assert (start.lineage.parent, start.lineage.ply) == (parent.id, 2)
    assert (start.lineage.replacement, start.lineage.distance) == ("g2g3", None)
    # The replacement is history. The other player begins a game without any played plies.
    env = RULES.environment(1)
    seen = env.reset(PlannedGame(start, 0).env_start)
    assert (env.diagnostics(0)["plies"], env.diagnostics(0)["prefix_plies"]) == (0, 3)
    assert seen.context[0, 0] == 1
    assert all(start.attempts == 1 for start in found)


def test_alternatives_have_the_specified_distribution() -> None:
    """Games, then decisions, then replacements: many moves or decisions gain nothing."""
    pool = [
        play(planned(ordinal=0), mate_in(4)),
        cut(planned("e2e4 e7e5 d1h5 b8c6", 1), 30, seed=2),
        play(planned("f2f3 e7e5 g2g4", 2), "d8h4"),
    ]
    trials = 6000
    expected = {parent.id: options(parent) for parent in pool}
    found: Counter[Any] = Counter()
    for start in plan(only(Source.ALTERNATIVE, trials), pool):
        assert start.lineage is not None
        name, ply, move = start.lineage.parent, start.lineage.ply, start.lineage.replacement
        parent = next(one for one in pool if one.id == name)
        assert line(start)[: len(line(parent.start))] == line(parent.start)
        assert len(line(start)) == len(line(parent.start)) + ply + 1
        assert line(start)[-1] == move
        assert move in expected[name][ply]
        found.update([name, (name, ply), (name, ply, move)])
    for name, decisions in expected.items():
        assert near(found[name], 1 / 3, trials)
        for ply, moves in decisions.items():
            assert near(found[name, ply], 1 / 3 / len(decisions), trials)
            for move in moves:
                p = 1 / 3 / len(decisions) / len(moves)
                assert abs(found[name, ply, move] - p * trials) < 5 * math.sqrt(p * trials) + 5


def forced_reply() -> tuple[str, str]:
    """Return a random line after which there is only one legal move, and that move."""
    generator = np.random.default_rng(0)
    while True:
        board = chess.Board()
        while board.outcome(claim_draw=False) is None and len(board.move_stack) < 60:
            moves = sorted(board.legal_moves, key=str)
            if len(moves) == 1:
                return " ".join(map(str, board.move_stack)), moves[0].uci()
            board.push(moves[generator.integers(len(moves))])


def test_forced_moves_are_no_decisions() -> None:
    before, forced = forced_reply()
    nothing = play(planned(before, 0, rules=replace(RULES, max_plies=1)), forced)
    assert options(nothing) == {}
    (start,) = plan(only(Source.ALTERNATIVE, 1), [nothing])
    assert start.realized == Source.STANDARD
    assert start.fallback == "no parent has another move"
    # A valid game is not lost because another one has no decision.
    good = play(planned(ordinal=1), mate_in(4))
    for start in plan(only(Source.ALTERNATIVE, 50), [nothing, good]):
        assert start.lineage is not None
        assert start.lineage.parent == good.id


def test_moves_that_end_the_game_and_claims_are_no_alternatives() -> None:
    once = replace(RULES, max_plies=1)
    parent = play(planned("f2f3 e7e5 g2g4", rules=once), "a7a6")
    first = {line(start)[-1] for start in plan(only(Source.ALTERNATIVE, 800), [parent])}
    assert "d8h4" not in first
    assert "a7a6" not in first
    assert len(first) == 28
    knights = "g1f3 g8f6 f3g1 f6g8"
    claimed = play(planned(f"{knights} {knights}"), "claim:threefold-repetition")
    assert options(claimed) == {}
    (start,) = plan(only(Source.ALTERNATIVE, 1), [claimed])
    assert start.fallback == "no parent has another move"


def test_fallbacks_without_parents_are_explained() -> None:
    (alternative,) = plan(only(Source.ALTERNATIVE, 1))
    assert (alternative.fallback, alternative.bucket) == ("no possible parent", None)
    (reverse,) = plan(only(Source.REVERSE, 1))
    assert reverse.fallback == "no mate that is long enough"
    assert reverse.bucket in {(1, 4), (5, 8), (9, 16), (17, 32), (33, 64)}


# Reverse


@pytest.fixture(scope="module")
def long_mate() -> Episode:
    """Return a random game with a generated prefix and a mate after at least 64 plies."""
    prefix = "e2e4 e7e5 g1f3"
    games = [PlannedGame(planned(prefix, n, rules=LONG), leg) for n in range(150) for leg in (0, 1)]
    found = [one for one in Driver(0).play(games, LONG) if one.is_mate and one.plies >= 64]
    return min(found, key=lambda one: one.id)


def test_the_worked_reverse_starts() -> None:
    parent = play(planned(), "f2f3 e7e5 g2g4 d8h4")
    found = plan(only(Source.REVERSE, 300), [parent])
    lines = {start.lineage.distance: line(start) for start in found if start.lineage is not None}
    assert lines == {
        1: ["f2f3", "e7e5", "g2g4"], 2: ["f2f3", "e7e5"], 3: ["f2f3"], 4: [],
    }  # fmt: skip
    misses = [start for start in found if start.fallback is not None]
    assert all(start.bucket != (1, 4) and start.realized == Source.STANDARD for start in misses)
    assert near(len(misses), 0.6, 300)


def test_reverse_starts_may_decline_the_mate() -> None:
    parent = play(planned(), "f2f3 e7e5 g2g4 d8h4")
    (start,) = plan(only(Source.REVERSE, 1, buckets=((1, 1, 1),)), [parent])
    env = RULES.environment(1)
    env.reset(PlannedGame(start, 0).env_start)
    names = env.action_names(0)
    assert {"d8h4", "a7a6"} <= set(names)
    assert len(names) == 30
    declined = play(start, "a7a6")
    assert declined.plies > 1
    first = rebuild([(declined, 0)])
    assert (first.reward[0], first.terminated[0]) == (0.0, False)
    mate = play(start, "d8h4")
    assert (mate.plies, mate.end.reward) == (1, 1.0)


def test_every_distance_leaves_out_exactly_the_last_plies(long_mate: Episode) -> None:
    played = line(long_mate.start) + moves_of(long_mate)
    prefix = len(line(long_mate.start))
    assert prefix == 3
    for distance in range(1, 65):
        config = only(Source.REVERSE, 1, buckets=((distance, distance, 1),))
        (start,) = plan(config, [long_mate], rules=LONG)
        assert line(start) == played[: prefix + long_mate.plies - distance]
        assert start.lineage is not None
        assert start.lineage.ply == long_mate.plies - distance
        assert start.lineage.distance == distance


def moves_of(episode: Episode) -> list[str]:
    """Return the played moves by the environment."""
    env = LONG.environment(1)
    seen = env.reset(PlannedGame(episode.start, 0).env_start)
    for ply in range(episode.plies):
        action = rebuild([(episode, ply)]).action
        seen = env.step(action, seen.generation).observation
    return str(env.diagnostics(0)["moves"]).split()[len(line(episode.start)) :]


def test_a_mate_in_one_ply_leads_back_to_its_start() -> None:
    parent = play(planned("f2f3 e7e5 g2g4"), "d8h4")
    for start in plan(only(Source.REVERSE, 40), [parent]):
        assert start.bucket is not None
        if start.bucket == (1, 4):
            assert start.moves == parent.start.moves
            assert start.lineage is not None
            assert (start.lineage.distance, start.lineage.ply) == (1, 0)
        else:
            assert start.fallback == "no mate that is long enough"


def test_distances_have_the_specified_distribution(long_mate: Episode) -> None:
    trials = 6000
    found = plan(only(Source.REVERSE, trials), [long_mate], rules=LONG)
    distances = Counter(start.lineage.distance for start in found if start.lineage is not None)
    assert set(distances) == set(range(1, 65))
    for low, high, share in ((1, 4, 40), (5, 8, 25), (9, 16, 15), (17, 32, 10), (33, 64, 10)):
        assert near(sum(distances[d] for d in range(low, high + 1)), share / 100, trials)
        for distance in range(low, high + 1):
            assert near(distances[distance], share / 100 / (high - low + 1), trials)


def test_buckets_end_with_the_game_and_choose_among_games_that_reach_them() -> None:
    pool = [game(plies, ordinal=n) for n, plies in enumerate((4, 6, 21))]
    found = plan(only(Source.REVERSE, 3000), pool)
    counts = Counter(
        (start.lineage.parent.start, start.bucket, start.lineage.distance)
        for start in found
        if start.lineage is not None
    )
    for number, bucket, distances, p in (
        (0, (1, 4), 4, 0.4 / 3),
        (1, (1, 4), 4, 0.4 / 3),
        (1, (5, 8), 2, 0.25 / 2),  # Only 5 and 6 of a game with 6 plies.
        (2, (5, 8), 4, 0.25 / 2),
        (2, (9, 16), 8, 0.15),
        (2, (17, 32), 5, 0.1),  # 17 to 21.
    ):
        cells = [count for key, count in counts.items() if key[:2] == (number, bucket)]
        assert len(cells) == distances
        assert all(near(count, p / distances, 3000) for count in cells)
    assert not any(key[:2] == (0, (5, 8)) for key in counts)


def test_only_mates_are_reversed() -> None:
    knights = "g1f3 g8f6 f3g1 f6g8"
    draw = play(planned(f"{knights} {knights}", 0), "claim:threefold-repetition")
    cutoff = cut(planned("", 1), 20)
    for start in plan(only(Source.REVERSE, 30), [draw, cutoff]):
        assert start.fallback == "no mate that is long enough"


# Reports


def test_reports_count_starts_and_games() -> None:
    parent = play(planned(), "f2f3 e7e5 g2g4 d8h4")
    pool = view([parent])
    found = Planner("test", RULES, seed=1).plan(PAIR, 2, pool)
    report = describe_starts(found, pool)
    assert report.requested == REQUESTED
    assert sum(report.realized.values()) == 20
    assert report.parents == {"anna+ben": 1}
    assert report.mates == {"anna+ben": 1}
    assert sum(report.bucket_hits.values()) + sum(report.bucket_misses.values()) == 2
    assert sum(report.fallbacks.values()) == sum(start.fallback is not None for start in found)
    assert report.attempts >= 20
    assert (report.depth.low, report.pieces.high) == (0, 32)
    standard = sum(not start.moves for start in found)
    assert report.duplicate_histories >= standard - 1

    # The same board by another order of moves is a duplicate board and no duplicate history.
    pair = [planned("e2e3 e7e6 d2d3", 0), planned("d2d3 e7e6 e2e3", 1), planned("e2e3", 2)]
    again = describe_starts(pair, pool)
    assert (again.duplicate_boards, again.duplicate_histories) == (1, 0)

    games = describe_games([parent, cut(planned("", 1), 20)])
    assert games.endings == {"checkmate": 1, "max-plies": 1}
    assert (games.games, games.plies) == (2, 24)
