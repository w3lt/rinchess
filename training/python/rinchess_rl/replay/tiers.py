"""Retained transitions of one agent: a queue of recent ones, and a sample of what left it.

Tiers never change. A commit builds new ones and puts them in place of the old ones at once.
So a failure cannot leave half of a change, and whoever still looks at an old tier sees what
was there. Copying 250,000 rows of ten bytes takes less than a millisecond.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from rinchess_rl.replay.episodes import Episode


class RandomSource(Protocol):
    """What needs random numbers, usually from ``stream``."""

    def below(self, bound: int) -> int:
        """Return a uniform index below ``bound``."""

    def unit(self) -> float:
        """Return a uniform number in ``[0, 1)``."""


class Tier:
    """Rows, each a ply of a game, and the games that they need.

    Games have serial numbers in the order in which they were committed. A memory never uses
    a number again, so it means the same game in all tiers.
    """

    def __init__(
        self,
        serials: NDArray[np.int64],
        plies: NDArray[np.uint16],
        games: Mapping[int, Episode],
    ) -> None:
        """Keep these rows, and of these games only those that they need."""
        self.serials = serials
        """``[N]``: the game of each row."""
        self.plies = plies
        """``[N]``: the ply of each row."""
        needed, counts = np.unique(serials, return_counts=True)
        self.games = {serial: games[serial] for serial in needed.tolist()}
        """In ascending order of their numbers."""
        self.counts: NDArray[np.int64] = counts
        """How many rows each game has, in the same order."""
        serials.flags.writeable = plies.flags.writeable = False
        self._cumulative: tuple[float, NDArray[np.float64]] | None = None

    @classmethod
    def empty(cls) -> Self:
        """Return a tier without rows."""
        return cls(np.zeros(0, np.int64), np.zeros(0, np.uint16), {})

    def __len__(self) -> int:
        return len(self.serials)

    def nbytes(self) -> int:
        """Return the memory of all arrays. The games are not a part of it."""
        arrays: list[NDArray[Any]] = [self.serials, self.plies, self.counts]
        if "_grouped" in self.__dict__:
            arrays += self._grouped
        if self._cumulative is not None:
            arrays.append(self._cumulative[1])
        return sum(array.nbytes for array in arrays)

    def take(self, rows: slice | NDArray[np.integer]) -> "Tier":
        """Return some of the rows."""
        return Tier(self.serials[rows].copy(), self.plies[rows].copy(), self.games)

    def appended(
        self, games: Sequence[tuple[int, Episode]], capacity: int
    ) -> tuple["Tier", "Tier"]:
        """Append all plies of some games to a queue.

        Returns the latest ``capacity`` rows and, oldest first, those that had to leave. This
        is the same as evicting the oldest row before each row that finds the queue full, also
        for games that are longer than the queue.
        """
        lengths = [episode.plies for _, episode in games]
        numbers = np.repeat(np.array([serial for serial, _ in games], np.int64), lengths)
        plies = [np.arange(length, dtype=np.uint16) for length in lengths]
        whole = Tier(
            np.concatenate([self.serials, numbers]),
            np.concatenate([self.plies, *plies]),
            self.games | dict(games),
        )
        excess = max(0, len(whole) - capacity)
        return whole.take(slice(excess, None)), whole.take(slice(excess))

    def choose(self, random: RandomSource, alpha: float) -> int:
        """Return a random row.

        A game with ``n`` rows in this tier is chosen with a probability proportional to
        ``n ** alpha``, and then one of its rows uniformly. For ``alpha = 1`` this is uniform
        over all rows and needs no look at the games.
        """
        if alpha == 1:
            return random.below(len(self))
        rows, first = self._grouped
        if alpha == 0:
            game = random.below(len(self.counts))
        else:
            sums = self._sums(alpha)
            place = np.searchsorted(sums, random.unit() * sums[-1], side="right")
            game = min(int(place), len(sums) - 1)  # A product can be rounded up to the end.
        return int(rows[first[game] + random.below(int(self.counts[game]))])

    @cached_property
    def _grouped(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """All rows ordered by their game, and where each game begins."""
        ends = np.cumsum(self.counts)
        return np.argsort(self.serials, kind="stable"), ends - self.counts

    def _sums(self, alpha: float) -> NDArray[np.float64]:
        """Return the running sum of the weights of all games."""
        if self._cumulative is None or self._cumulative[0] != alpha:
            # The square root is rounded in the same way everywhere, a power may not be.
            weights = np.sqrt(self.counts) if alpha == 0.5 else self.counts.astype(float) ** alpha
            self._cumulative = alpha, np.cumsum(weights)
        return self._cumulative[1]


@dataclass(frozen=True, slots=True, eq=False)
class Offered:
    """A reservoir after some more rows were offered to it."""

    tier: Tier
    seen: int
    """The number of all rows that were ever offered."""
    replaced: int
    discarded: int


def offer(kept: Tier, evicted: Tier, seen: int, capacity: int, random: RandomSource) -> Offered:
    """Offer rows to a reservoir, one after another.

    Afterwards each of the ``seen`` rows that were ever offered is retained with the same
    probability, ``min(1, capacity / seen)``. Without a capacity, no random numbers are used.
    """
    count = len(evicted)
    if capacity == 0:
        return Offered(kept, seen + count, replaced=0, discarded=count)
    slots = [
        number - 1 if number <= capacity else random.below(number)
        for number in range(seen + 1, seen + count + 1)
    ]
    chosen = np.array(slots, np.int64)
    accepted = np.flatnonzero(chosen < capacity)
    appended = max(0, min(capacity, seen + count) - len(kept))
    serials = np.concatenate([kept.serials, np.zeros(appended, np.int64)])
    plies = np.concatenate([kept.plies, np.zeros(appended, np.uint16)])
    for index in accepted.tolist():  # In this order: a later row can replace an earlier one.
        serials[chosen[index]] = evicted.serials[index]
        plies[chosen[index]] = evicted.plies[index]
    return Offered(
        tier=Tier(serials, plies, kept.games | evicted.games),
        seen=seen + count,
        replaced=len(accepted) - appended,
        discarded=count - len(accepted),
    )
