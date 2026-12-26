"""Planned games and comparisons for the tests of the replay memory."""

from collections.abc import Iterable, Sequence
from dataclasses import fields, replace
from typing import Any

import numpy as np
from replay_games import Driver
from rinchess_rl import Observation
from rinchess_rl.learning import ChessTransitions
from rinchess_rl.replay import (
    Episode,
    GameRules,
    PlannedGame,
    PlannedStart,
    Source,
    from_uci,
)

KNIGHTS = "g1f3 g8f6 f3g1 f6g8"
RULES = GameRules(draw_policy="explicit", max_plies=40, perspective="actor", history=8)
PAIR = ("anna", "ben")


def planned(moves: str = "", ordinal: int = 0, **changes: Any) -> PlannedStart:
    """Return a start of a random game with these moves, or a standard one without any."""
    source = Source.RANDOM if moves else Source.STANDARD
    values: dict[str, Any] = {
        "run": "test",
        "seed": 0,
        "generation": 1,
        "pair": PAIR,
        "ordinal": ordinal,
        "rules": RULES,
        "requested": source,
        "realized": source,
        "moves": from_uci(moves),
    }
    return PlannedStart(**(values | changes))


def play(start: PlannedStart, script: str = "", leg: int = 0, seed: int = 0) -> Episode:
    """Play a game with these actions, and random ones afterwards if it is not over."""
    game = PlannedGame(start, leg)
    (episode,) = Driver(seed, {game.id: script.split()}).play([game], start.rules)
    return episode


def cut(start: PlannedStart, plies: int, seed: int = 0, leg: int = 0) -> Episode:
    """Play a random game that is cut off after exactly this number of plies."""
    rules = replace(start.rules, max_plies=plies)
    return play(replace(start, rules=rules), seed=seed, leg=leg)


def every_row(episodes: Iterable[Episode]) -> list[tuple[Episode, int]]:
    """Return all plies of some games."""
    return [(episode, ply) for episode in episodes for ply in range(episode.plies)]


def assert_same_observations(found: Observation, expected: Observation, label: str = "") -> None:
    """Compare every field, its type, and its shape."""
    for field in fields(Observation):
        one, two = getattr(found, field.name), getattr(expected, field.name)
        assert (one.dtype, one.shape) == (two.dtype, two.shape), (label, field.name)
        assert np.array_equal(one, two), (label, field.name)


def assert_same_rows(found: ChessTransitions, expected: ChessTransitions, label: str = "") -> None:
    """Compare everything that a learner could see, and the diagnostics."""
    assert_same_observations(found.before, expected.before, f"{label} before")
    assert_same_observations(found.after, expected.after, f"{label} after")
    for name in ("action", "codes", "reward", "terminated", "truncated", "reason"):
        one, two = getattr(found, name), getattr(expected, name)
        assert (one.dtype, one.shape) == (two.dtype, two.shape), (label, name)
        assert np.array_equal(one, two), (label, name)
    assert found.perspective == expected.perspective


def names(episodes: Sequence[Episode]) -> list[str]:
    """Return the identities as text."""
    return [str(episode.id) for episode in episodes]


WAITING = [
    ("a2a3", "a7a6"), ("a3a4", "a6a5"), ("b2b3", "b7b6"), ("c2c3", "c7c6"),
    ("b1a3", "b8a6"), ("a3b1", "a6b8"), ("b1a3", "b8a6"), ("a3b1", "a6b8"),
]  # fmt: skip


def mate_in(plies: int) -> str:
    """Return a game from the initial position that ends with mate after 4 to 21 plies."""
    waiting = WAITING[: (plies - 4) // 2]
    if plies % 2 == 0:
        moves = [*waiting, ("f2f3", "e7e5"), ("g2g4", "d8h4")]
    else:
        moves = [*waiting, ("e2e4", "f7f6"), ("d2d3", "g7g5"), ("d1h5", "")]
    line = " ".join(" ".join(pair) for pair in moves).split()
    assert len(line) == plies
    return " ".join(line)


def game(
    plies: int, pair: tuple[str, str] = PAIR, generation: int = 1, ordinal: int = 0, leg: int = 0
) -> Episode:
    """Return a complete game of exactly this length."""
    start = planned(pair=pair, generation=generation, ordinal=ordinal)
    return play(start, mate_in(plies), leg=leg)


class Script:
    """Returns given numbers instead of random ones, and checks every bound."""

    def __init__(self, expected: Iterable[tuple[int, int]]) -> None:
        """Expect these exclusive upper bounds and return the numbers next to them."""
        self.expected = list(expected)

    def below(self, bound: int) -> int:
        """Return the next number."""
        wanted, value = self.expected.pop(0)
        assert bound == wanted
        assert value < bound
        return value

    def unit(self) -> float:
        """Fail, because no script contains fractions."""
        raise AssertionError("a fraction was not expected")
