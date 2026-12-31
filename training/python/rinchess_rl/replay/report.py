"""What happened in one generation or in some batches, for people and logs.

Nothing here is kept: the caller decides over which starts, games, or draws to count.
"""

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

from rinchess_rl import _native
from rinchess_rl.env import END_REASONS
from rinchess_rl.replay.episodes import Episode, PlannedStart
from rinchess_rl.replay.identity import Source
from rinchess_rl.replay.memory import Draws, ParentView


@dataclass(frozen=True, slots=True)
class Range:
    """The smallest, the median, and the largest of some numbers."""

    low: int
    median: float
    high: int

    @classmethod
    def of(cls, values: Sequence[int]) -> Self:
        """Describe at least one number."""
        return cls(min(values), statistics.median(values), max(values))


@dataclass(frozen=True, slots=True)
class StartReport:
    """Planned starts, each counted once although it is played twice."""

    requested: Mapping[Source, int]
    realized: Mapping[Source, int]
    fallbacks: Mapping[str, int]
    """Why the standard start was used instead."""
    attempts: int
    """All random games that were tried, and 1 for each other start."""
    parents: Mapping[str, int]
    """The possible parents of each pair."""
    mates: Mapping[str, int]
    """How many of them ended with mate."""
    bucket_hits: Mapping[str, int]
    """The ranges of distances that were drawn for reverse starts and had a game."""
    bucket_misses: Mapping[str, int]
    depth: Range
    """Moves before the start."""
    pieces: Range
    """Pieces on the board at the start."""
    duplicate_boards: int
    """Starts whose position occurred before: pieces, player to move, castling rights, and en
    passant target, but neither clocks nor history."""
    duplicate_histories: int
    """Starts with all the moves of an earlier one."""


def describe_starts(starts: Sequence[PlannedStart], view: ParentView) -> StartReport:
    """Count the starts of one generation, which were planned with this view."""
    fens = [_native.start_fen(start.moves, start.rules.native()) for start in starts]
    buckets: dict[bool, Counter[str]] = {True: Counter(), False: Counter()}
    for start in starts:
        if start.bucket is not None:
            low, high = start.bucket
            buckets[start.fallback is None][f"{low}-{high}"] += 1
    pools = {pair: view.parents(pair) for pair in dict.fromkeys(start.pair for start in starts)}
    return StartReport(
        requested=dict(Counter(start.requested for start in starts)),
        realized=dict(Counter(start.realized for start in starts)),
        fallbacks=dict(Counter(start.fallback for start in starts if start.fallback is not None)),
        attempts=sum(start.attempts for start in starts),
        parents={"+".join(pair): len(pool) for pair, pool in pools.items()},
        mates={"+".join(pair): sum(one.is_mate for one in pool) for pair, pool in pools.items()},
        bucket_hits=dict(buckets[True]),
        bucket_misses=dict(buckets[False]),
        depth=Range.of([len(start.moves) // 2 for start in starts]),
        pieces=Range.of([sum(map(str.isalpha, fen.split()[0])) for fen in fens]),
        duplicate_boards=len(fens) - len({tuple(fen.split()[:4]) for fen in fens}),
        duplicate_histories=len(starts) - len({start.moves for start in starts}),
    )


@dataclass(frozen=True, slots=True)
class GameReport:
    """Complete games."""

    games: int
    plies: int
    endings: Mapping[str, int]
    """By the names in ``END_REASONS``. ``max-plies`` is a cutoff and no draw."""
    plies_by_source: Mapping[Source, int]
    """By the realized source of the start."""
    length: Range


def describe_games(episodes: Sequence[Episode]) -> GameReport:
    """Count some games."""
    plies: Counter[Source] = Counter()
    for episode in episodes:
        plies[episode.start.realized] += episode.plies
    return GameReport(
        games=len(episodes),
        plies=sum(plies.values()),
        endings=dict(Counter(END_REASONS[episode.end.reason] for episode in episodes)),
        plies_by_source=dict(plies),
        length=Range.of([episode.plies for episode in episodes]),
    )


@dataclass(frozen=True, slots=True)
class DrawReport:
    """Rows that were drawn."""

    rows: int
    recent: int
    historical: int
    sources: Mapping[Source, int]
    """By the realized source of the start."""
    unique: int
    """Different transitions."""
    most_reused: int
    """How often the most frequent one was drawn."""


class DrawLog:
    """Counts the rows of some batches, which need not be kept.

    A game is told by the identity of its object. So no commit may happen in between, because it
    could remove a game whose rows were counted.
    """

    def __init__(self) -> None:
        self._reuse: Counter[tuple[int, int]] = Counter()
        self._sources: Counter[Source] = Counter()
        self._recent = 0

    def add(self, draws: Draws) -> None:
        """Count the rows of a batch that was not released yet."""
        self._reuse.update((id(episode), ply) for episode, ply in draws.rows)
        self._sources.update(episode.start.realized for episode, _ in draws.rows)
        self._recent += int(draws.is_recent.sum())

    def report(self) -> DrawReport:
        """Describe everything that was counted."""
        rows = sum(self._reuse.values())
        return DrawReport(
            rows=rows,
            recent=self._recent,
            historical=rows - self._recent,
            sources=dict(self._sources),
            unique=len(self._reuse),
            most_reused=max(self._reuse.values(), default=0),
        )


def describe_draws(draws: Sequence[Draws]) -> DrawReport:
    """Count the rows of some batches that were not released yet."""
    found = DrawLog()
    for one in draws:
        found.add(one)
    return found.report()
