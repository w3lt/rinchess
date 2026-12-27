"""The state of a replay memory as a small document and packed arrays.

Every retained game is stored once under its serial number, and both legs of a start share it.
Rows keep the exact order of their slots, because a random number chooses a slot. Names that
all games of a memory have in common, such as the run, are stored once in the document.
"""

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rinchess_rl.learning.transitions import ACTION_FIELDS
from rinchess_rl.replay.episodes import (
    TRAINING,
    Ending,
    Episode,
    Lineage,
    PlannedStart,
    from_uci,
    to_uci,
)
from rinchess_rl.replay.identity import (
    SCHEMA_VERSION,
    STREAM_VERSION,
    GameId,
    GameRules,
    Source,
)
from rinchess_rl.replay.starts import StartConfig
from rinchess_rl.replay.state import Membership, MemoryState, Origin
from rinchess_rl.replay.tiers import Tier
from rinchess_rl.strict import OPTIONAL_INT, StateError, items, record, versions

REPLAY_FORMAT = 1
"""The meaning of the document and of all columns."""

type Arrays = Mapping[str, NDArray[Any]]

_SOURCES = tuple(Source)
_NONE = -1
"""What a column contains if there is no such value."""

_START = {
    "generation": "<i8",
    "pair": "<i2",
    "ordinal": "<i8",
    "requested": "|u1",
    "realized": "|u1",
    "fallback": "<i4",
    "attempts": "<i8",
    "low": "<i8",
    "high": "<i8",
    "parent_generation": "<i8",
    "parent_ordinal": "<i8",
    "parent_leg": "|i1",
    "parent_ply": "<i8",
    "replacement": "<i4",
    "distance": "<i8",
}
_GAME = {
    "serial": "<i8",
    "start": "<i8",
    "leg": "|u1",
    "reward": "<f8",
    "terminated": "|u1",
    "truncated": "|u1",
    "reason": "<i8",
}
_TIER = {"serials": "<i8", "plies": "<u2"}
_COUNTS = ("insertions", "evictions", "replacements", "discards")


def _width(table: Mapping[str, str]) -> int:
    return sum(np.dtype(kind).itemsize for kind in table.values())


ROW_BYTES = _width(_TIER)
"""What a slot needs in the arrays."""
GAME_BYTES = _width(_GAME) + 8
"""What a game needs besides its actions."""
START_BYTES = _width(_START) + 8
"""What a start needs besides its moves. Both legs share it."""


def game_bytes_at_most(rules: GameRules, starts: StartConfig) -> int:
    """Return the most that one game with a start of its own adds to the arrays.

    A derived start continues a game whose own start was not derived.
    """
    moves = max(starts.random_depth, starts.capture_depth) + rules.max_plies
    return GAME_BYTES + 5 * rules.max_plies + START_BYTES + 2 * moves


def pack(state: MemoryState, origin: Origin) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Return a document for JSON, and arrays by name."""
    games = state.games()
    starts: dict[PlannedStart, int] = {}
    for episode in games.values():
        starts.setdefault(episode.start, len(starts))
    fallbacks: dict[str, int] = {}
    pairs = list(itertools.combinations(origin.agents, 2))
    columns: dict[str, list[Any]] = {name: [] for name in _START}
    for start in starts:
        for name, value in _start_row(start, origin, pairs, fallbacks).items():
            columns[name].append(value)
    arrays = {f"start/{name}": np.array(columns[name], kind) for name, kind in _START.items()}
    arrays |= _join("start/moves", [start.moves for start in starts])
    rows = [
        (serial, starts[one.start], one.leg, end.reward, end.terminated, end.truncated, end.reason)
        for serial, one in games.items()
        for end in [one.end]
    ]
    for (name, kind), column in zip(
        _GAME.items(), zip(*rows, strict=True) if rows else [()] * len(_GAME), strict=True
    ):
        arrays[f"game/{name}"] = np.array(column, kind)
    arrays |= _join("game/actions", [one.actions for one in games.values()])
    members = {}
    for agent, member in state.members.items():
        for name, tier in (("recent", member.recent), ("historical", member.historical)):
            for column_name, kind in _TIER.items():
                values: NDArray[Any] = getattr(tier, column_name)
                arrays[f"{agent}/{name}/{column_name}"] = values.astype(kind, casting="equiv")
        members[agent] = {
            **{name: getattr(member, name) for name in _COUNTS},
            "reservoir": member.reservoir,
            "draws": state.draws[agent],
            "inserted": [[source.value, count] for source, count in member.inserted.items()],
            "drawn": [
                [is_recent, source.value, count]
                for (is_recent, source), count in state.drawn[agent].items()
            ],
        }
    document = {
        "format": REPLAY_FORMAT,
        "schema": SCHEMA_VERSION,
        "streams": STREAM_VERSION,
        "actions": list(ACTION_FIELDS),
        "sources": [source.value for source in _SOURCES],
        "run": origin.run,
        "agents": list(origin.agents),
        "generation": state.generation,
        "serial": state.serial,
        "fallbacks": list(fallbacks),
        "members": members,
    }
    return document, arrays


def _start_row(
    start: PlannedStart,
    origin: Origin,
    pairs: Sequence[tuple[str, str]],
    fallbacks: dict[str, int],
) -> dict[str, Any]:
    common = (start.run, start.seed, start.rules, start.purpose, start.schema)
    if common != (origin.run, origin.seed, origin.rules, TRAINING, SCHEMA_VERSION):
        raise StateError(f"start {start.ordinal} of {start.pair} does not belong to this memory")
    fallback = _NONE
    if start.fallback is not None:
        fallback = fallbacks.setdefault(start.fallback, len(fallbacks))
    low, high = start.bucket or (_NONE, _NONE)
    found = {
        "generation": start.generation,
        "pair": pairs.index(start.pair),
        "ordinal": start.ordinal,
        "requested": _SOURCES.index(start.requested),
        "realized": _SOURCES.index(start.realized),
        "fallback": fallback,
        "attempts": start.attempts,
        "low": low,
        "high": high,
    }
    lineage = start.lineage
    if lineage is None:
        names = ("generation", "ordinal", "leg", "ply")
        return found | {f"parent_{name}": _NONE for name in names} | _no_change()
    # The run and the pair of a parent are always those of its start.
    parent = lineage.parent
    replacement = _NONE
    if lineage.replacement is not None:
        replacement = int.from_bytes(from_uci(lineage.replacement), "little")
    return found | {
        "parent_generation": parent.generation,
        "parent_ordinal": parent.start,
        "parent_leg": parent.leg,
        "parent_ply": lineage.ply,
        "replacement": replacement,
        "distance": _NONE if lineage.distance is None else lineage.distance,
    }


def _no_change() -> dict[str, int]:
    return {"replacement": _NONE, "distance": _NONE}


def _join(name: str, parts: Sequence[bytes]) -> dict[str, NDArray[Any]]:
    """Return some bytes one after another, and where each of them begins and ends."""
    ends = np.cumsum([0, *map(len, parts)], dtype="<i8")
    return {f"{name}/ends": ends, f"{name}/bytes": np.frombuffer(b"".join(parts), "|u1")}


def _split(arrays: Arrays, name: str, count: int) -> list[bytes]:
    ends = arrays[f"{name}/ends"]
    joined = arrays[f"{name}/bytes"].tobytes()
    if len(ends) != count + 1 or ends[0] != 0 or ends[-1] != len(joined):
        raise StateError(f"{name}: the parts do not fit {len(joined)} bytes")
    if (np.diff(ends) < 0).any():
        raise StateError(f"{name}: a part has a negative length")
    return [joined[a:b] for a, b in itertools.pairwise(ends.tolist())]


def unpack(document: Any, arrays: Arrays, origin: Origin) -> MemoryState:
    """Return the state, with new games and read-only arrays.

    Raises ``StateError`` for everything that ``pack`` cannot have written. Whether the state is
    possible is a question for ``check_state``.
    """
    found = record(
        document,
        "the memory",
        **dict.fromkeys(("format", "schema", "streams", "serial"), int),
        **dict.fromkeys(("actions", "sources", "agents", "fallbacks"), list),
        run=str,
        generation=OPTIONAL_INT,
        members=dict,
    )
    versions(
        found,
        "the memory",
        format=REPLAY_FORMAT,
        schema=SCHEMA_VERSION,
        streams=STREAM_VERSION,
        actions=list(ACTION_FIELDS),
        sources=[source.value for source in _SOURCES],
        run=origin.run,
        agents=list(origin.agents),
    )
    items(found["fallbacks"], "the reasons", str)
    _require_columns(arrays, origin)
    starts = _starts(arrays, found["fallbacks"], origin)
    games = _games(arrays, starts)
    if found["members"].keys() != set(origin.agents):
        raise StateError(f"the memory is not that of {origin.agents}")
    members, draws, drawn = {}, {}, {}
    used: set[int] = set()
    for agent in origin.agents:
        label = f"the memory of {agent}"
        counters = record(
            found["members"][agent],
            label,
            **dict.fromkeys((*_COUNTS, "reservoir", "draws"), int),
            inserted=list,
            drawn=list,
        )
        for name in ("reservoir", "draws"):
            if not 0 <= counters[name] < 2**64:
                raise StateError(f"{label}: {name} is no state of a generator")
        tiers = {name: _tier(arrays, f"{agent}/{name}", games) for name in ("recent", "historical")}
        for tier in tiers.values():
            used |= tier.games.keys()
        members[agent] = Membership(
            recent=tiers["recent"],
            historical=tiers["historical"],
            reservoir=counters["reservoir"],
            inserted=_counts(counters["inserted"], f"{label}: insertions"),
            **{name: counters[name] for name in _COUNTS},
        )
        draws[agent] = counters["draws"]
        drawn[agent] = _drawn(counters["drawn"], f"{label}: draws")
    if unused := games.keys() - used:
        raise StateError(f"no row needs the games {sorted(unused)[:4]}")
    return MemoryState(found["generation"], found["serial"], members, draws, drawn)


def _require_columns(arrays: Arrays, origin: Origin) -> None:
    kinds = {f"start/{name}": kind for name, kind in _START.items()}
    kinds |= {f"game/{name}": kind for name, kind in _GAME.items()}
    for name in ("start/moves", "game/actions"):
        kinds |= {f"{name}/ends": "<i8", f"{name}/bytes": "|u1"}
    for agent, tier in itertools.product(origin.agents, ("recent", "historical")):
        kinds |= {f"{agent}/{tier}/{name}": kind for name, kind in _TIER.items()}
    if arrays.keys() != kinds.keys():
        names = sorted(arrays.keys() ^ kinds.keys())
        raise StateError(f"the memory has unknown or missing columns: {names[:4]}")
    for name, kind in kinds.items():
        if arrays[name].dtype != np.dtype(kind) or arrays[name].ndim != 1:
            raise StateError(f"the column {name} has another type or shape")
    for table in (_START, _GAME):
        prefix = "start" if table is _START else "game"
        if len({len(arrays[f"{prefix}/{name}"]) for name in table}) != 1:
            raise StateError(f"the columns of each {prefix} have different lengths")


def _starts(arrays: Arrays, fallbacks: list[str], origin: Origin) -> list[PlannedStart]:
    pairs = list(itertools.combinations(origin.agents, 2))
    columns = {name: arrays[f"start/{name}"].tolist() for name in _START}
    moves = _split(arrays, "start/moves", len(columns["pair"]))
    found = []
    for number, prefix in enumerate(moves):
        row = {name: column[number] for name, column in columns.items()}
        try:
            found.append(_start(row, prefix, pairs, fallbacks, origin))
        except (ValueError, IndexError) as error:
            raise StateError(f"start {number}: {error}") from None
    if len(set(found)) != len(found):
        raise StateError("a start is stored twice")
    return found


def _index(values: Sequence[Any], place: int, label: str) -> Any:
    if not 0 <= place < len(values):
        raise StateError(f"there is no {label} {place}")
    return values[place]


def _start(
    row: Mapping[str, int],
    moves: bytes,
    pairs: Sequence[tuple[str, str]],
    fallbacks: list[str],
    origin: Origin,
) -> PlannedStart:
    pair = _index(pairs, row["pair"], "pair")
    lineage = None
    if row["parent_generation"] != _NONE:
        parent = GameId(
            origin.run, row["parent_generation"], pair, row["parent_ordinal"], row["parent_leg"]
        )
        if min(parent.generation, parent.start) < 0 or parent.leg not in (0, 1):
            raise StateError(f"{parent} is no name of a game")
        code, distance = row["replacement"], row["distance"]
        if not _NONE <= code < 1 << 16:
            raise StateError(f"{code} is no move")
        lineage = Lineage(
            parent,
            row["parent_ply"],
            replacement=None if code == _NONE else to_uci(code.to_bytes(2, "little")),
            distance=None if distance == _NONE else distance,
        )
    elif any(row[f"parent_{name}"] != _NONE for name in ("ordinal", "leg", "ply")) or any(
        row[name] != _NONE for name in ("replacement", "distance")
    ):
        raise StateError("there are parts of a parent without its generation")
    if (row["low"] == _NONE) != (row["high"] == _NONE):
        raise StateError("a range of distances needs both ends")
    fallback = row["fallback"]
    return PlannedStart(
        run=origin.run,
        seed=origin.seed,
        generation=row["generation"],
        pair=pair,
        ordinal=row["ordinal"],
        rules=origin.rules,
        requested=_index(_SOURCES, row["requested"], "source"),
        realized=_index(_SOURCES, row["realized"], "source"),
        moves=moves,
        fallback=None if fallback == _NONE else _index(fallbacks, fallback, "reason"),
        attempts=row["attempts"],
        lineage=lineage,
        bucket=None if row["low"] == _NONE else (row["low"], row["high"]),
    )


def _games(arrays: Arrays, starts: Sequence[PlannedStart]) -> dict[int, Episode]:
    columns = [arrays[f"game/{name}"].tolist() for name in _GAME]
    serials, places = columns[0], columns[1]
    if serials != sorted(set(serials)):
        raise StateError("the serial numbers of the games do not ascend")
    if list(dict.fromkeys(places)) != list(range(len(starts))):
        raise StateError("the starts are not those of the games")
    if any(flag not in (0, 1) for column in (columns[2], *columns[4:6]) for flag in column):
        raise StateError("a flag of a game is neither 0 nor 1")
    actions = _split(arrays, "game/actions", len(serials))
    return {
        serial: Episode(starts[place], leg, played, Ending(reward, bool(over), bool(cut), reason))
        for (serial, place, leg, reward, over, cut, reason), played in zip(
            zip(*columns, strict=True), actions, strict=True
        )
    }


def _tier(arrays: Arrays, name: str, games: Mapping[int, Episode]) -> Tier:
    serials = arrays[f"{name}/serials"].astype(np.int64)  # Copies, so nothing else can write.
    plies = arrays[f"{name}/plies"].astype(np.uint16)
    if len(serials) != len(plies):
        raise StateError(f"{name}: the columns have different lengths")
    if unknown := set(np.unique(serials).tolist()) - games.keys():
        raise StateError(f"{name}: there are no games {sorted(unknown)[:4]}")
    return Tier(serials, plies, games)


def _source(name: Any, label: str) -> Source:
    if name not in [source.value for source in _SOURCES]:
        raise StateError(f"{label}: unknown source {name!r}")
    return Source(name)


def _counts(rows: list[Any], label: str) -> dict[Source, int]:
    found: dict[Source, int] = {}
    for row in rows:
        if type(row) is not list or len(row) != 2 or type(row[1]) is not int:
            raise StateError(f"{label}: {row!r} is no count"[:200])
        source = _source(row[0], label)
        if source in found:
            raise StateError(f"{label}: {source.value} occurs twice")
        found[source] = row[1]
    return found


def _drawn(rows: list[Any], label: str) -> dict[tuple[bool, Source], int]:
    found: dict[tuple[bool, Source], int] = {}
    for row in rows:
        kinds = [type(one) for one in row] if type(row) is list else []
        if kinds != [bool, str, int]:
            raise StateError(f"{label}: {row!r} is no count"[:200])
        key = row[0], _source(row[1], label)
        if key in found:
            raise StateError(f"{label}: {key} occurs twice")
        found[key] = row[2]
    return found


def same_state(one: MemoryState, two: MemoryState) -> list[str]:
    """Return the names of everything in which two states differ."""
    found = [
        name
        for name in ("generation", "serial", "draws", "drawn")
        if getattr(one, name) != getattr(two, name)
    ]
    games, others = one.games(), two.games()
    if list(games) != list(others):
        found.append("serial numbers")
    for serial in games.keys() & others.keys():
        a, b = games[serial], others[serial]
        if (a.start, a.leg, a.actions, a.end) != (b.start, b.leg, b.actions, b.end):
            found.append(f"game {serial}")
    if one.members.keys() != two.members.keys():
        return [*found, "agents"]
    for agent, member in one.members.items():
        other = two.members[agent]
        found += [
            f"{agent} {name}"
            for name in (*_COUNTS, "reservoir", "inserted")
            if getattr(member, name) != getattr(other, name)
        ]
        found += [
            f"{agent} {tier} {name}"
            for tier, name in itertools.product(("recent", "historical"), _TIER)
            if not np.array_equal(
                getattr(getattr(member, tier), name), getattr(getattr(other, tier), name)
            )
        ]
    return found
