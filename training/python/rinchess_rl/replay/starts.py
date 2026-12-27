"""Planned starts: from the beginning, from random games, and from games of this pair.

The planner produces positions and never says which action is good. It uses no network and no
result, except that reverse starts need a game that ended with mate.
"""

import bisect
import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from rinchess_rl import _native
from rinchess_rl._native import playout
from rinchess_rl.replay.episodes import Episode, Lineage, PlannedGame, PlannedStart, to_uci
from rinchess_rl.replay.identity import GameRules, Pair, Source, stream
from rinchess_rl.replay.memory import ParentView

NO_PLAYOUT = "no random game reached its depth"
NO_PARENT = "no possible parent"
NO_DECISION = "no parent has another move"
NO_MATE = "no mate that is long enough"

QUOTAS: Mapping[Source, int] = {
    Source.STANDARD: 8,
    Source.RANDOM: 5,
    Source.CAPTURES: 3,
    Source.ALTERNATIVE: 2,
    Source.REVERSE: 2,
}
"""The requested starts of a pair in each generation."""


@dataclass(frozen=True, slots=True, kw_only=True)
class StartConfig:
    """Which starts a pair gets, and how they are made. The defaults are those of the pilot."""

    quotas: Mapping[Source, int] = field(default_factory=lambda: dict(QUOTAS))
    random_depth: int = 80
    """Random games have from 1 to this many moves, all equally likely."""
    capture_depth: int = 160
    """The same for capture-biased games."""
    capture_weight: int = 4
    """How much more likely a capture is than another move, in capture-biased games."""
    attempts: int = 64
    """How many random games are tried before the standard start is used instead."""
    buckets: tuple[tuple[int, int, int], ...] = (
        (1, 4, 40),
        (5, 8, 25),
        (9, 16, 15),
        (17, 32, 10),
        (33, 64, 10),
    )
    """The smallest and largest number of plies before a mate, and the weight of the range."""

    def __post_init__(self) -> None:
        """Reject what is out of range."""
        if min(self.quotas.values(), default=0) < 0 or not sum(self.quotas.values()):
            raise ValueError(f"quotas must not be negative, and not all 0: {self.quotas}")
        for name in ("random_depth", "capture_depth", "capture_weight", "attempts"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive, not {getattr(self, name)}")
        if not self.buckets or any(
            not (1 <= low <= high and weight >= 1) for low, high, weight in self.buckets
        ):
            raise ValueError(f"buckets need 1 <= low <= high and a weight: {self.buckets}")


def requested_sources(
    seed: int, pair: Pair, generation: int, quotas: Mapping[Source, int]
) -> tuple[Source, ...]:
    """Return what is requested for each start of a pair, by its ordinal.

    It depends on nothing else, so the request of any retained game can be checked later.
    """
    tickets = [source for source in Source for _ in range(quotas.get(source, 0))]
    random = stream(seed, "tickets", generation, *pair)
    for last in range(len(tickets) - 1, 0, -1):
        other = random.below(last + 1)
        tickets[last], tickets[other] = tickets[other], tickets[last]
    return tuple(tickets)


class Planner:
    """Plans the starts of a run.

    Every ticket has random numbers of its own, so neither the order of the pairs nor failed
    attempts of another ticket matter. The same arguments always give the same starts.
    """

    def __init__(
        self, run: str, rules: GameRules, *, seed: int, config: StartConfig | None = None
    ) -> None:
        """Plan for a memory with the same name, rules, and seed."""
        self.run = run
        self.rules = rules
        self.seed = seed
        self.config = config or StartConfig()

    def plan(
        self,
        pair: Pair,
        generation: int,
        view: ParentView,
        *,
        quotas: Mapping[Source, int] | None = None,
    ) -> tuple[PlannedStart, ...]:
        """Return the starts of one pair. They own their moves and do not need the view.

        ``quotas`` are those of this pair in this generation, if not all pairs have the same.
        """
        if view.generation != generation:
            raise ValueError(f"this view is for generation {view.generation}, not {generation}")
        if view.origin not in (None, (self.run, self.seed, self.rules)):
            raise ValueError("this view has other rules, another run, or another seed")
        parents = view.parents(pair)
        requested = requested_sources(
            self.seed, pair, generation, self.config.quotas if quotas is None else quotas
        )
        return tuple(
            _Ticket(self, pair, generation, ordinal, source).realize(parents)
            for ordinal, source in enumerate(requested)
        )


@dataclass(frozen=True, slots=True)
class _Ticket:
    """One start that was requested."""

    planner: Planner
    pair: Pair
    generation: int
    ordinal: int
    requested: Source

    def realize(self, parents: tuple[Episode, ...]) -> PlannedStart:
        """Return a start of the requested source, or the standard one and the reason."""
        config = self.planner.config
        match self.requested:
            case Source.STANDARD:
                return self._start(moves=b"")
            case Source.RANDOM:
                return self._playout(config.random_depth, 1)
            case Source.CAPTURES:
                return self._playout(config.capture_depth, config.capture_weight)
            case Source.ALTERNATIVE:
                return self._alternative(parents)
            case Source.REVERSE:
                return self._reverse(parents)

    def _random(self, attempt: int = 0) -> _native.Rng:
        key = (self.generation, *self.pair, self.ordinal, self.requested.value, attempt)
        return stream(self.planner.seed, "start", *key)

    def _start(self, **values: Any) -> PlannedStart:
        planner = self.planner
        start = PlannedStart(
            run=planner.run,
            seed=planner.seed,
            generation=self.generation,
            pair=self.pair,
            ordinal=self.ordinal,
            rules=planner.rules,
            requested=self.requested,
            realized=Source.STANDARD if "fallback" in values else self.requested,
            **values,
        )
        _native.start_fen(start.moves, planner.rules.native())  # Fails if nobody can play there.
        return start

    def _playout(self, deepest: int, capture_weight: int) -> PlannedStart:
        limit, rules = self.planner.config.attempts, self.planner.rules.native()
        for attempt in range(limit):
            random = self._random(attempt)
            depth = 1 + random.below(deepest)
            moves = playout(random, depth, capture_weight, rules)
            if moves is not None:
                return self._start(moves=moves, attempts=attempt + 1)
        return self._start(moves=b"", attempts=limit, fallback=NO_PLAYOUT)

    def _alternative(self, parents: tuple[Episode, ...]) -> PlannedStart:
        """Choose a game with a decision, then a decision, then another move, all uniformly."""
        random, rules = self._random(), self.planner.rules.native()
        waiting = list(parents)
        while waiting:
            # Drawing again without the games that have no decision is uniform over the others.
            parent = waiting.pop(random.below(len(waiting)))
            decisions = _native.decisions(parent.packed(), rules)
            if not decisions:
                continue
            ply = decisions[random.below(len(decisions))]
            others = _native.replacements(parent.packed(), ply, rules)
            other = others[random.below(len(others))]
            return self._start(
                moves=_native.continuation(parent.packed(), ply, rules) + other,
                lineage=Lineage(parent.id, ply, replacement=to_uci(other)),
            )
        return self._start(moves=b"", fallback=NO_DECISION if parents else NO_PARENT)

    def _reverse(self, parents: tuple[Episode, ...]) -> PlannedStart:
        """Choose a range of distances, then a mate that is long enough, then a distance."""
        random, buckets = self._random(), self.planner.config.buckets
        ends = list(itertools.accumulate(weight for _, _, weight in buckets))
        low, high, _ = buckets[bisect.bisect_right(ends, random.below(ends[-1]))]
        possible = [parent for parent in parents if parent.is_mate and parent.plies >= low]
        if not possible:
            return self._start(moves=b"", fallback=NO_MATE, bucket=(low, high))
        parent = possible[random.below(len(possible))]
        distance = low + random.below(min(high, parent.plies) - low + 1)
        ply = parent.plies - distance
        return self._start(
            moves=_native.continuation(parent.packed(), ply, self.planner.rules.native()),
            lineage=Lineage(parent.id, ply, distance=distance),
            bucket=(low, high),
        )


def pair_games(starts: Iterable[PlannedStart]) -> list[PlannedGame]:
    """Return both games of each start: the same history, and exchanged colors."""
    return [PlannedGame(start, leg) for start in starts for leg in (0, 1)]
