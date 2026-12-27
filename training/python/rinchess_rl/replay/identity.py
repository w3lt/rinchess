"""Names of games and their moves, and the random numbers that belong to a name."""

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from rinchess_rl import _native
from rinchess_rl.env import DrawPolicy, Perspective, VectorChessEnv

SCHEMA_VERSION = 1
"""The meaning of all fields of a start and an episode."""
STREAM_VERSION = 1
"""The meaning of the keys of all random numbers."""
MAX_PLIES = (1 << 16) - 1
"""The numbers of plies are stored in 16 bits."""


@dataclass(frozen=True, slots=True)
class GameRules:
    """The rules of all games of a run, and what their players see. Nothing is a default."""

    draw_policy: DrawPolicy
    max_plies: int
    """How many new plies an episode has at most. Moves before the start do not count."""
    perspective: Perspective
    history: Literal[1, 4, 8]
    """The number of positions in an observation."""

    def __post_init__(self) -> None:
        """Reject what no environment accepts."""
        if self.draw_policy not in ("auto", "explicit"):
            raise ValueError(f"unknown draw_policy {self.draw_policy!r}")
        if not 1 <= self.max_plies <= MAX_PLIES:
            raise ValueError(f"max_plies must be from 1 to {MAX_PLIES}, not {self.max_plies}")
        if self.perspective not in ("actor", "absolute"):
            raise ValueError(f"unknown perspective {self.perspective!r}")
        if self.history not in (1, 4, 8):
            raise ValueError(f"history must be 1, 4, or 8, not {self.history}")

    def environment(self, slots: int, workers: int | None = None) -> VectorChessEnv:
        """Return an environment with these rules."""
        return VectorChessEnv(
            slots,
            draw_policy=self.draw_policy,
            max_plies=self.max_plies,
            perspective=self.perspective,
            history=self.history,
            workers=workers,
        )

    def native(self) -> tuple[str, int, str]:
        """Return what the native functions need."""
        return self.draw_policy, self.max_plies, self.perspective


PILOT_RULES = GameRules(draw_policy="explicit", max_plies=400, perspective="actor", history=8)
"""The choice for the pilot. It has to be passed explicitly."""


class Source(StrEnum):
    """Where a start comes from."""

    STANDARD = "standard"
    RANDOM = "random"
    CAPTURES = "capture-biased"
    ALTERNATIVE = "alternative"
    REVERSE = "reverse"

    @property
    def is_derived(self) -> bool:
        """Whether starts of this kind continue an earlier game."""
        return self in (Source.ALTERNATIVE, Source.REVERSE)


type Pair = tuple[str, str]
"""Two agents in ascending order."""


def canonical_pair(one: str, two: str) -> Pair:
    """Return two different agents in the order of their code points."""
    if one == two or not one or not two:
        raise ValueError(f"a pair needs two different agents with names, not {one!r} and {two!r}")
    return (one, two) if one < two else (two, one)


@dataclass(frozen=True, slots=True, order=True)
class GameId:
    """One physical game. Games are ordered by these fields."""

    run: str
    generation: int
    pair: Pair
    start: int
    """The number of the start among those of the pair in this generation."""
    leg: int
    """0 if the first agent of the pair has White, 1 for the same start with exchanged colors."""

    @property
    def white(self) -> str:
        """The agent with the white pieces."""
        return self.pair[self.leg]

    @property
    def black(self) -> str:
        """The agent with the black pieces."""
        return self.pair[1 - self.leg]

    def __str__(self) -> str:
        return f"{self.run}/{self.generation}/{self.pair[0]}+{self.pair[1]}/{self.start}/{self.leg}"


@dataclass(frozen=True, slots=True, order=True)
class TransitionId:
    """One played action. Moves before the start of a game have none."""

    game: GameId
    ply: int
    """The number of the action, from 0."""


def stream_key(purpose: str, *key: str | int) -> str:
    """Return the name of a stream: compact ASCII JSON, so different keys never look alike."""
    return json.dumps(["rinchess-replay", STREAM_VERSION, purpose, *key], separators=(",", ":"))


def stream(seed: int, purpose: str, *key: str | int) -> _native.Rng:
    """Return the random numbers for one purpose, independent of all others.

    The generator is the one of the project: SplitMix64, started from the seed and FNV-1a of
    ``stream_key``. The name of the run is not a part of any key, so a run can be repeated
    under another name.
    """
    return _native.Rng(seed, stream_key(purpose, *key))


def advances(first: int, last: int) -> int:
    """Return how many random numbers a generator produced between two of its states.

    SplitMix64 adds the same odd number each time, so all of its states are on one circle of
    length 2 ** 64. States of different streams are therefore usually very far from each other.
    """
    random = _native.Rng.from_state(0)
    random.unit()
    return (last - first) * pow(random.state, -1, 2**64) % 2**64
