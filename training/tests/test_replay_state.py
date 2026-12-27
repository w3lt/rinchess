"""A memory that was packed and restored is the same memory, slot by slot."""

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from replay_cases import assert_same_rows, mate_in, play  # noqa: E402
from replay_games import Driver  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    GameRules,
    PlannedStart,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    StartConfig,
    pair_games,
    storage,
)
from rinchess_rl.replay.identity import advances, stream  # noqa: E402
from rinchess_rl.replay.state import MemoryState, renamed  # noqa: E402
from rinchess_rl.replay.storage import (  # noqa: E402
    GAME_BYTES,
    ROW_BYTES,
    START_BYTES,
    game_bytes_at_most,
    pack,
    same_state,
    unpack,
)
from rinchess_rl.strict import StateError  # noqa: E402

AGENTS = ("ada", "bob", "cleo")
RULES = GameRules(draw_policy="auto", max_plies=30, perspective="actor", history=8)
STARTS = StartConfig(
    quotas={source: 1 if source is not Source.ALTERNATIVE else 3 for source in Source},
    random_depth=20,
    capture_depth=20,
)


def new(run: str = "one", **changes: Any) -> ReplayMemory:
    values: dict[str, Any] = {"recent_capacity": 907, "historical_capacity": 120, "alpha": 0.5}
    config = ReplayConfig(**(values | changes))
    return ReplayMemory(run, AGENTS, RULES, seed=3, config=config)


def generation(memory: ReplayMemory) -> list[Any]:
    """Plan, play, and commit the next generation, and return its starts."""
    number = 0 if memory.generation is None else memory.generation + 1
    planner = Planner(memory.run, RULES, seed=3, config=STARTS)
    view = memory.freeze(number)
    starts = [one for pair in memory.pairs for one in planner.plan(pair, number, view)]
    view.release()
    memory.commit(number, Driver(3).play(pair_games(starts), RULES))
    return starts


def draw(memory: ReplayMemory, count: int = 40) -> list[Any]:
    found = []
    for agent in AGENTS:
        draws = memory.draw(agent, count)
        found.append((draws.ids, draws.is_recent.tolist()))
        draws.release()
    return found


def filled(generations: int = 7, **changes: Any) -> ReplayMemory:
    memory = new(**changes)
    for _ in range(generations):
        generation(memory)
        draw(memory)
    return memory


@pytest.fixture(scope="module")
def memory() -> ReplayMemory:
    return filled()


def copied(memory: ReplayMemory) -> ReplayMemory:
    """Write a memory as bytes, read them, and restore another memory."""
    document, arrays = pack(memory.capture(), memory.origin)
    text = json.dumps(document)
    data = {name: (one.tobytes(), one.dtype) for name, one in arrays.items()}
    read = {name: np.frombuffer(one, kind) for name, (one, kind) in data.items()}
    found = ReplayMemory(memory.run, AGENTS, memory.rules, seed=memory.seed, config=memory.config)
    found.restore(unpack(json.loads(text), read, found.origin))
    return found


def test_the_size_of_a_memory_is_known(memory: ReplayMemory) -> None:
    state = memory.capture()
    games = state.games().values()
    starts = {one.start for one in games}
    _, arrays = pack(state, memory.origin)
    rows = len(AGENTS) * (907 + 120)
    expected = ROW_BYTES * rows + GAME_BYTES * len(games) + START_BYTES * len(starts)
    expected += sum(len(one.actions) for one in games) + sum(len(one.moves) for one in starts)
    assert sum(one.nbytes for one in arrays.values()) == expected + 2 * 8
    largest = max(GAME_BYTES + START_BYTES + len(g.actions) + len(g.start.moves) for g in games)
    assert largest <= game_bytes_at_most(RULES, STARTS) < 2 * largest


def test_the_fixture_has_everything_that_can_be_lost(memory: ReplayMemory) -> None:
    state = memory.capture()
    games = state.games()
    names = {episode.id for episode in games.values()}
    assert 0 < len(games) < state.serial
    assert list(games) != list(range(min(games), max(games) + 1))  # Gaps.
    lineages = [one.start.lineage for one in games.values() if one.start.lineage]
    assert {one.replacement is None for one in lineages} >= {False}
    assert any(one.parent not in names for one in lineages)  # Orphans,
    assert any(one.parent in names for one in lineages)  # and children of retained games.
    assert any(one.start.fallback for one in games.values())
    for agent, stats in memory.stats().agents.items():
        member = state.members[agent]
        assert (stats.recent, stats.historical) == (907, 120)
        assert min(stats.replacements, stats.discards, stats.drawn_historical) > 0
        assert member.recent.plies[0] != 0  # A game that is partly evicted.
        serials = member.historical.serials
        assert not np.array_equal(serials, np.sort(serials))
        assert len(stats.inserted) > 2


def test_a_copy_is_equal_and_goes_on_equally(memory: ReplayMemory) -> None:
    first, second = copied(memory), copied(memory)
    assert same_state(first.capture(), memory.capture()) == []
    assert replace(first.stats(), index_bytes=0) == replace(memory.stats(), index_bytes=0)
    assert first.state() == memory.state()
    views = [one.freeze(memory.generation + 1) for one in (first, memory)]  # type: ignore[operator]
    for pair in memory.pairs:
        one, two = (view.parents(pair) for view in views)
        assert [(e.start, e.leg, e.actions, e.end) for e in one] == [
            (e.start, e.leg, e.actions, e.end) for e in two
        ]
    for view in views:
        view.release()
    # The next rows, parents, evictions, and random numbers.
    control = filled(8)
    draws, others = first.draw("ada", 30), second.draw("ada", 30)
    assert_same_rows(first.materialize(draws), second.materialize(others))
    third = copied(memory)
    generation(third)
    draw(third)
    assert same_state(third.capture(), control.capture()) == []


def test_games_are_shared_and_rows_are_read_only(memory: ReplayMemory) -> None:
    state = copied(memory).capture()
    owners: dict[int, set[int]] = {}
    for member in state.members.values():
        for tier in (member.recent, member.historical):
            assert not tier.serials.flags.writeable
            assert not tier.plies.flags.writeable
            for serial, episode in tier.games.items():
                owners.setdefault(serial, set()).add(id(episode))
    assert {len(found) for found in owners.values()} == {1}
    games = state.games()
    starts = {(g.start.generation, g.start.pair, g.start.ordinal): g.start for g in games.values()}
    assert all(
        starts[g.start.generation, g.start.pair, g.start.ordinal] is g.start for g in games.values()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"historical_capacity": 0},
        {"recent_capacity": 10**6},
        {"alpha": 1.0},
        {"alpha": 0.0},
        {"recent_capacity": 7, "historical_capacity": 3},
    ],
)
def test_every_configuration_can_be_copied(changes: dict[str, Any]) -> None:
    for generations in (0, 1, 3):
        one = filled(generations, **changes)
        two = copied(one)
        assert same_state(one.capture(), two.capture()) == []
        generation(one)
        generation(two)
        assert draw(one) == draw(two)
        assert same_state(one.capture(), two.capture()) == []


def test_open_handles_are_not_captured(memory: ReplayMemory) -> None:
    one = copied(memory)
    draws, view = one.draw("ada", 1), one.freeze(100)
    with pytest.raises(StateError, match="2 views or draws"):
        one.capture()
    draws.release()
    view.release()
    one.capture()
    with pytest.raises(StateError, match="only a new memory"):
        one.restore(memory.capture())


def test_streams_count_their_numbers() -> None:
    random = stream(5, "draws", "ada")
    first = random.state
    for count in range(5):
        assert advances(first, random.state) == count
        random.unit()
    assert advances(first, stream(5, "draws", "bob").state) > 2**40


# Damage


def on_column(name: str, edit: Callable[[Any], Any]) -> Callable[[Any, Any], None]:
    def change(_: Any, arrays: dict[str, Any]) -> None:
        found = arrays[name].copy()
        result = edit(found)
        arrays[name] = found if result is None else result

    return change


def on_document(*path: Any, edit: Callable[[Any], Any]) -> Callable[[Any, Any], None]:
    def change(document: Any, _: Any) -> None:
        for key in path[:-1]:
            document = document[key]
        document[path[-1]] = edit(document[path[-1]])

    return change


def put(place: Any, value: Any) -> Callable[[Any], None]:
    def edit(column: Any) -> None:
        column[place] = value(column) if callable(value) else value

    return edit


def swap_agents(document: Any, arrays: dict[str, Any]) -> None:
    members = document["members"]
    members["ada"], members["bob"] = members["bob"], members["ada"]
    for tier in ("recent", "historical"):
        for name in ("serials", "plies"):
            one, two = f"ada/{tier}/{name}", f"bob/{tier}/{name}"
            arrays[one], arrays[two] = arrays[two], arrays[one]


def sort_history(_: Any, arrays: dict[str, Any]) -> None:
    order = np.lexsort((arrays["ada/historical/plies"], arrays["ada/historical/serials"]))
    for name in ("serials", "plies"):
        arrays[f"ada/historical/{name}"] = arrays[f"ada/historical/{name}"][order]


DAMAGE: list[tuple[Callable[[Any, Any], None], str]] = [
    (swap_agents, "did not play"),
    (on_column("ada/recent/plies", put(5, lambda c: c[4])), "no queue"),
    (on_column("ada/recent/serials", put(-1, lambda c: c[0])), "no queue|after the end"),
    (on_column("ada/recent/plies", lambda c: c[1:]), "different lengths"),
    (on_column("ada/historical/plies", put(0, 60_000)), "after the end"),
    (on_column("ada/historical/serials", put(0, 10**6)), "no games"),
    (on_column("game/serial", put(-1, 10**6)), "no games"),
    (on_column("game/serial", put(0, lambda c: c[1])), "do not ascend"),
    (on_column("game/leg", put(0, 2)), "neither 0 nor 1"),
    (on_column("game/actions/ends", put(1, -1)), "negative length"),
    (on_column("game/actions/ends", put(-1, 1)), "do not fit"),
    (on_column("start/pair", put(0, 9)), "no pair 9"),
    (on_column("start/requested", put(0, 200)), "no source 200"),
    (on_column("start/generation", put(0, 10**6)), "later than generation|not come after"),
    (on_column("start/replacement", put(0, 1 << 20)), "no move|without its"),
    (on_column("start/generation", lambda c: c.astype("<i4")), "another type"),
    (lambda _, arrays: arrays.pop("game/reason"), "missing columns"),
    (on_document("serial", edit=lambda n: n - 10**4), "impossible|cannot belong|serial number"),
    (on_document("run", edit=lambda _: "other"), "run is 'other'"),
    (on_document("schema", edit=lambda n: n + 1), "schema is 2"),
    (on_document("streams", edit=lambda n: n + 1), "streams is 2"),
    (on_document("format", edit=lambda n: n + 1), "format is 2"),
    (on_document("actions", edit=lambda names: names[::-1]), "actions is"),
    (on_document("members", "ada", "draws", edit=lambda n: n + 1), "batches do not fit"),
    (on_document("members", "ada", "reservoir", edit=lambda n: n ^ 1), "reservoir do not fit"),
    (on_document("members", "ada", "reservoir", edit=lambda _: 2**64), "no state of a generator"),
    (on_document("members", "ada", "evictions", edit=lambda n: n + 1), "evictions after"),
    (on_document("members", "ada", "discards", edit=lambda n: n + 1), "do not add up"),
    (on_document("members", "ada", "insertions", edit=lambda n: n + 1), "insertions"),
    (on_document("members", "ada", "inserted", edit=lambda rows: rows[1:]), "add up|sources"),
    (on_document("members", "ada", "inserted", edit=lambda rows: rows + rows[:1]), "twice"),
    (on_document("members", "ada", "drawn", edit=lambda rows: rows[1:]), "do not fit"),
    (on_document("members", "ada", edit=lambda one: {**one, "new": 1}), "unknown"),
    (on_document("members", "ada", "drawn", edit=lambda _: [[1, "random", 2]]), "no count"),
]


@pytest.mark.parametrize(("change", "message"), DAMAGE)
def test_damage_is_found_without_any_checksum(
    memory: ReplayMemory, change: Callable[[Any, Any], None], message: str
) -> None:
    document, arrays = pack(memory.capture(), memory.origin)
    document = copy.deepcopy(document)
    change(document, arrays)
    fresh = new()
    before = fresh.state()
    with pytest.raises(StateError, match=message):
        fresh.restore(unpack(document, arrays, fresh.origin))
    assert fresh.state() == before
    fresh.restore(memory.capture())  # Still a new memory.


def test_impossible_games_are_found_by_the_rules(memory: ReplayMemory) -> None:
    for name, value in (("game/actions/bytes", 63), ("game/reward", 1.0), ("start/moves/bytes", 9)):
        document, arrays = pack(memory.capture(), memory.origin)
        arrays[name] = arrays[name].copy()
        arrays[name][3] = value if arrays[name][3] != value else 0
        with pytest.raises(StateError):
            new().restore(unpack(document, arrays, new().origin))
    # A wrong parent that is retained is found by deriving its child again.
    document, arrays = pack(memory.capture(), memory.origin)
    names = {e.id for e in memory.capture().games().values()}
    starts = list(dict.fromkeys(e.start for e in memory.capture().games().values()))
    child = next(n for n, one in enumerate(starts) if one.lineage and one.lineage.parent in names)
    arrays["start/parent_ply"] = arrays["start/parent_ply"].copy()
    arrays["start/parent_ply"][child] += 1
    with pytest.raises(StateError, match="retained game is wrong"):
        new().restore(unpack(document, arrays, new().origin))


def test_a_sorted_history_changes_later_batches(memory: ReplayMemory) -> None:
    """The order of a reservoir is not visible in any count, only in what is drawn later."""
    document, arrays = pack(memory.capture(), memory.origin)
    sort_history(document, arrays)
    wrong = new()
    wrong.restore(unpack(document, arrays, wrong.origin))
    assert same_state(wrong.capture(), memory.capture()) == [
        "ada historical serials",
        "ada historical plies",
    ]
    assert draw(wrong, 200) != draw(copied(memory), 200)


@pytest.mark.parametrize(
    ("old", "new_text"),
    [
        ('"reservoir": member.reservoir', '"reservoir": 0'),
        ("if start.fallback is not None:", "if False:"),
        ("for (is_recent, source), count in state.drawn[agent].items()", "for _ in ()"),
        ("for source, count in member.inserted.items()", "for _ in ()"),
    ],
)
def test_state_that_is_not_written_is_missed(memory: ReplayMemory, old: str, new_text: str) -> None:
    wrong = mutant(storage, old, new_text)
    small = filled(recent_capacity=7, historical_capacity=3)
    generation(small)
    found = []
    for one in (memory, small):
        fresh = ReplayMemory("one", AGENTS, RULES, seed=3, config=one.config)
        document, arrays = wrong.pack(one.capture(), one.origin)
        try:
            fresh.restore(unpack(document, arrays, fresh.origin))
            found.append(bool(same_state(fresh.capture(), one.capture())))
        except StateError:
            found.append(True)
    assert any(found)


# Another name


def local(start: PlannedStart) -> tuple[Any, ...]:
    """Return a start without the name of its run."""
    lineage, own = start.lineage, (start.generation, start.pair, start.ordinal, start.moves)
    if lineage is None:
        return own
    parent = lineage.parent
    return *own, parent.generation, parent.start, parent.leg, lineage.ply, lineage.replacement


def test_a_renamed_memory_derives_games_from_inherited_parents(memory: ReplayMemory) -> None:
    before = memory.capture()
    child = new("two")
    child.restore(renamed(before, "two"))
    twin = copied(memory)
    starts, others = generation(child), generation(twin)
    assert [local(one) for one in starts] == [local(one) for one in others]
    realized = {one.realized for one in starts}
    assert Source.ALTERNATIVE in realized
    assert {one.lineage.parent.run for one in starts if one.lineage} == {"two"}
    assert draw(child) != draw(twin)  # Only the names differ:
    assert same_state(renamed(twin.capture(), "two"), child.capture()) == []
    # The source has not changed, and nothing of it is used.
    assert same_state(memory.capture(), before) == []
    assert {one.start.run for one in before.games().values()} == {"one"}
    old = {id(one) for one in before.games().values()}
    assert not old & {id(one) for one in child.capture().games().values()}


def test_a_renamed_mate_gives_reverse_starts() -> None:
    """Random games of this length have no mate, so the parents are played from a script."""
    source = new()
    starts = [
        replace(one, realized=Source.STANDARD, moves=b"", fallback=None, requested=Source.STANDARD)
        for one in generation(new())
        if one.ordinal == 0
    ]
    source.commit(0, [play(one, mate_in(8), leg=leg) for one in starts for leg in (0, 1)])
    child = new("two")
    child.restore(renamed(source.capture(), "two"))
    planner = Planner("two", RULES, seed=3, config=replace(STARTS, buckets=((1, 4, 1),)))
    view = child.freeze(1)
    found = [one for pair in child.pairs for one in planner.plan(pair, 1, view)]
    view.release()
    derived = [one for one in found if one.realized is Source.REVERSE]
    assert len(derived) == len(child.pairs)
    parents = {one.lineage.parent.run for one in derived if one.lineage}
    assert parents == {one.run for one in derived} == {"two"}
    child.commit(1, Driver(3).play(pair_games(found), RULES))
    copied(child)  # Verifies all games and where they come from.


def test_a_memory_that_was_not_renamed_belongs_to_nobody_else(memory: ReplayMemory) -> None:
    with pytest.raises(StateError, match="another run"):
        new("two").restore(memory.capture())
    state = renamed(memory.capture(), "two")
    serial, episode = next((s, e) for s, e in state.games().items() if e.start.lineage)
    assert episode.start.lineage is not None
    foreign = replace(episode.start.lineage.parent, run="three")
    with pytest.raises(ValueError, match="another run or pair"):
        replace(episode.start, lineage=replace(episode.start.lineage, parent=foreign))
    assert serial in state.games()


def test_the_schema_of_a_state_is_complete(memory: ReplayMemory) -> None:
    """Whoever adds a field has to store it."""
    from dataclasses import fields

    from rinchess_rl.replay import Ending, Episode, Lineage, PlannedStart
    from rinchess_rl.replay.state import Membership

    names = {one: [f.name for f in fields(one)] for one in (MemoryState, Membership, Episode)}
    assert names[MemoryState] == ["generation", "serial", "members", "draws", "drawn"]
    assert names[Membership] == [
        "recent", "historical", "reservoir", "evictions", "insertions", "replacements",
        "discards", "inserted",
    ]  # fmt: skip
    assert names[Episode] == ["start", "leg", "actions", "end"]
    assert [f.name for f in fields(Ending)] == ["reward", "terminated", "truncated", "reason"]
    assert [f.name for f in fields(Lineage)] == ["parent", "ply", "replacement", "distance"]
    assert len(fields(PlannedStart)) == 15
