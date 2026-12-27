"""Starts and complete games as small immutable records."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from rinchess_rl import _native
from rinchess_rl.env import END_REASONS, Observation, Start, default_workers
from rinchess_rl.learning.transitions import ACTION_FIELDS, ChessTransitions
from rinchess_rl.replay.identity import (
    SCHEMA_VERSION,
    GameId,
    GameRules,
    Pair,
    Source,
    canonical_pair,
)

TRAINING = "training"
"""The only purpose of games that a replay memory accepts."""

_PROMOTIONS = " nbrq"
_ACTION_BYTES = len(ACTION_FIELDS)


class EpisodeError(ValueError):
    """A game is not what it claims to be. Nothing has changed."""


def from_uci(moves: str) -> bytes:
    """Pack moves in UCI notation, two bytes for each. Nothing checks that they are legal.

    Bits 0-5 are the origin, 6-11 the destination, both from a1 = 0 to h8 = 63, and 12-14 the
    promotion: 0 none, 1 knight, 2 bishop, 3 rook, 4 queen. The lower byte is first.
    """

    def square(name: str) -> int:
        return "abcdefgh".index(name[0]) + 8 * "12345678".index(name[1])

    codes = [
        square(move[:2])
        | square(move[2:4]) << 6
        | (_PROMOTIONS.index(move[4]) << 12 if move[4:] else 0)
        for move in moves.split()
    ]
    return np.array(codes, dtype="<u2").tobytes()


def to_uci(moves: bytes) -> str:
    """Return packed moves in UCI notation, separated by spaces."""

    def square(index: int) -> str:
        return "abcdefgh"[index & 7] + str((index >> 3) + 1)

    return " ".join(
        square(code & 63) + square(code >> 6 & 63) + _PROMOTIONS[code >> 12].strip()
        for code in np.frombuffer(moves, "<u2").tolist()
    )


@dataclass(frozen=True, slots=True)
class Lineage:
    """Which game a start was derived from. Only an audit needs it.

    The start owns all of its moves, so the other game does not have to exist any more.
    """

    parent: GameId
    ply: int
    """How many of the moves that were played in the parent come before the start, without the
    replacement."""
    replacement: str | None = None
    """What was played instead of action ``ply``, for an alternative."""
    distance: int | None = None
    """How many plies before the mate the start is, for a reverse start."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedStart:
    """A start that both agents of a pair play once with each color, and how it was made.

    None of this is visible to a network.
    """

    run: str
    seed: int
    """The seed of the run. Together with the other names it determines all random numbers."""
    generation: int
    pair: Pair
    ordinal: int
    """The number of the start among those of the pair in this generation."""
    rules: GameRules
    requested: Source
    realized: Source
    moves: bytes
    """All moves from the initial position to the start, see ``from_uci``."""
    fallback: str | None = None
    """Why the standard start was used instead of what was requested."""
    attempts: int = 1
    """How many random games were tried."""
    lineage: Lineage | None = None
    bucket: tuple[int, int] | None = None
    """The distances that were drawn for a reverse start, also if there was no such game."""
    purpose: str = TRAINING
    schema: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        """Reject contradictions."""
        problem = self._problem()
        if problem is not None:
            raise ValueError(f"impossible start: {problem}")

    def _problem(self) -> str | None:
        if self.pair[0] == self.pair[1] or canonical_pair(*self.pair) != self.pair:
            return f"{self.pair} is no pair in ascending order"
        if self.generation < 0 or self.ordinal < 0:
            return "generations and starts are counted from 0"
        if (self.fallback is None) != (self.requested == self.realized):
            return "a reason is needed exactly for a source that was not requested"
        if self.fallback is not None and self.realized != Source.STANDARD:
            return "only the standard start replaces others"
        if self.bucket is not None and self.requested != Source.REVERSE:
            return "only reverse starts have distances"
        if (self.realized == Source.STANDARD) and self.moves:
            return "the standard start has no moves"
        if self.realized.is_derived != (self.lineage is not None):
            return "exactly derived starts have a parent"
        if self.lineage is None:
            return None
        parent = self.lineage.parent
        if (parent.run, parent.pair) != (self.run, self.pair):
            return "the parent is a game of another run or pair"
        if parent.generation >= self.generation:
            return "the parent is not from an earlier generation"
        is_alternative = self.realized == Source.ALTERNATIVE
        if (self.lineage.replacement is not None) != is_alternative:
            return "exactly alternatives replace a move"
        if (self.lineage.distance is not None) == is_alternative:
            return "exactly reverse starts have a distance"
        if self.lineage.distance is not None:
            low, high = self.bucket or (0, 0)
            if not 1 <= low <= self.lineage.distance <= high:
                return "the distance is not in the range that was drawn"
        return None


@dataclass(frozen=True, slots=True)
class PlannedGame:
    """One of the two games from a start."""

    start: PlannedStart
    leg: int

    def __post_init__(self) -> None:
        """Reject other legs."""
        if self.leg not in (0, 1):
            raise ValueError(f"the leg must be 0 or 1, not {self.leg}")

    @property
    def id(self) -> GameId:
        """The identity of the game."""
        start = self.start
        return GameId(start.run, start.generation, start.pair, start.ordinal, self.leg)

    @property
    def env_start(self) -> Start:
        """The start for ``VectorChessEnv.reset``."""
        return Start(moves=to_uci(self.start.moves))


@dataclass(frozen=True, slots=True)
class Ending:
    """What the environment reported for the last action."""

    reward: float
    """That of the player who acted last."""
    terminated: bool
    truncated: bool
    reason: int
    """See ``END_REASONS``."""


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Episode:
    """One complete game. Everything else about it follows by playing it again."""

    start: PlannedStart
    leg: int
    actions: bytes
    """What was played: ``ACTION_FIELDS`` of each action, as the player who acted saw it."""
    end: Ending

    @property
    def id(self) -> GameId:
        """The identity of the game."""
        return PlannedGame(self.start, self.leg).id

    @property
    def plies(self) -> int:
        """The number of actions that were played, which is the number of transitions."""
        return len(self.actions) // _ACTION_BYTES

    @property
    def is_mate(self) -> bool:
        """Whether the last action was checkmate."""
        return END_REASONS.get(self.end.reason) == "checkmate"

    def packed(self) -> tuple[bytes, bytes]:
        """Return what the native functions need."""
        return self.start.moves, self.actions


def verify(episodes: Sequence[Episode], workers: int | None = None) -> None:
    """Play games again by the rules and compare how they ended.

    Raises ``EpisodeError`` if a start or an action is impossible, if the end is missing or
    another one, or if anything follows it.
    """
    by_rules: dict[GameRules, list[Episode]] = {}
    for episode in episodes:
        if len(episode.start.moves) % 2 or len(episode.actions) % _ACTION_BYTES:
            raise EpisodeError(f"{episode.id}: moves need two and actions five bytes")
        by_rules.setdefault(episode.start.rules, []).append(episode)
    for rules, group in by_rules.items():
        records = [episode.packed() for episode in group]
        threads = default_workers() if workers is None else workers
        found = _native.check_records(records, rules.native(), threads)
        for episode, (end, problem) in zip(group, found, strict=True):
            if end is None:
                raise EpisodeError(f"{episode.id}: {problem}")
            if Ending(*end) != episode.end:
                raise EpisodeError(f"{episode.id} ended with {Ending(*end)}, not {episode.end}")


def verify_lineage(start: PlannedStart, parent: Episode) -> None:
    """Derive a start from its parent again and compare all of its moves.

    The parent must be a verified game with the same rules. Whether starts may be derived from
    it is not decided here. Raises ``EpisodeError``.
    """
    lineage, native = start.lineage, start.rules.native()
    if lineage is None:
        raise EpisodeError("the start was not derived from a game")
    if lineage.replacement is not None:
        is_ply = 0 <= lineage.ply < parent.plies
        others = _native.replacements(parent.packed(), lineage.ply, native) if is_ply else []
        last = next((move for move in others if to_uci(move) == lineage.replacement), None)
        if last is None:
            raise EpisodeError(
                f"{lineage.replacement} is no replacement for action {lineage.ply} of {parent.id}"
            )
    else:
        if not parent.is_mate:
            raise EpisodeError(f"{parent.id} did not end with mate")
        if lineage.ply < 0 or lineage.ply + (lineage.distance or 0) != parent.plies:
            raise EpisodeError(
                f"action {lineage.ply} of {parent.id} does not have the distance {lineage.distance}"
            )
        last = b""
    if start.moves != _native.continuation(parent.packed(), lineage.ply, native) + last:
        raise EpisodeError(f"the moves of the start do not follow from {parent.id}")


def rebuild(rows: Sequence[tuple[Episode, int]], workers: int | None = None) -> ChessTransitions:
    """Return the transitions at some plies of some games, exactly as they were played.

    The order is kept, and duplicates are allowed. Each game is replayed once from the initial
    position. The arrays are new and belong to the caller.
    """
    if not rows:
        raise ValueError("there are no rows to rebuild")
    rules = rows[0][0].start.rules
    if any(episode.start.rules != rules for episode, _ in rows):
        raise ValueError("one batch cannot have games with different rules")
    places: dict[int, int] = {}
    games: list[Episode] = []
    for episode, _ in rows:
        if places.setdefault(id(episode), len(games)) == len(games):
            games.append(episode)
    before, action, codes, step, after = _native.record_rows(
        [episode.packed() for episode in games],
        [(places[id(episode)], ply) for episode, ply in rows],
        rules.native(),
        rules.history,
        default_workers() if workers is None else workers,
    )
    return ChessTransitions(
        before=Observation(**before),
        action=action,
        codes=codes,
        reward=step["reward"],
        terminated=step["terminated"],
        truncated=step["truncated"],
        reason=step["reason"],
        after=Observation(**after),
        perspective=rules.perspective,
    )
