"""What was played in one pair of games, as plain data that can be checked by playing it again.

A result contains nothing that depends on the time or the load of a machine. Everything that a
report says is computed from results, so a report can be lost and made again.
"""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from rinchess_rl import _native
from rinchess_rl.env import END_REASONS, default_workers
from rinchess_rl.evaluation.definition import PROTOCOL_VERSION, EvaluationDefinition
from rinchess_rl.evaluation.schedule import Pairing
from rinchess_rl.strict import NUMBER, StateError, dumps, items, record, versions

RESULT_FORMAT = "rinchess-evaluation-pair"
type Outcome = Literal["1-0", "0-1", "1/2-1/2", "*"]
"""As in a PGN. A game that was cut off has ``*``, because nobody knows who would have won."""
CUTOFF: Outcome = "*"

_PROMOTIONS = {"n": 1, "b": 2, "r": 3, "q": 4}


@dataclass(frozen=True, slots=True)
class DrawnPly:
    """What was known when one of the first plies was chosen."""

    legal: int
    """The number of legal moves."""
    probability: float | None
    """That of the chosen move, or ``None`` if it was not drawn."""
    entropy: float | None
    """Of the distribution, in nats."""

    def to_record(self) -> list[Any]:
        """Return plain data."""
        return [self.legal, self.probability, self.entropy]


@dataclass(frozen=True, slots=True)
class PlayedGame:
    """One game from the initial position to its end."""

    leg: int
    moves: tuple[str, ...]
    """In UCI notation."""
    outcome: Outcome
    reason: str
    """One of ``END_REASONS``."""
    opening: tuple[DrawnPly, ...]
    """For each of the first plies that a pair with random openings draws."""

    @property
    def fingerprint(self) -> str:
        """The same for two games exactly if they have the same moves and end."""
        return hashlib.sha256(dumps([list(self.moves), self.outcome, self.reason])).hexdigest()

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return {
            "leg": self.leg,
            "moves": " ".join(self.moves),
            "plies": len(self.moves),
            "outcome": self.outcome,
            "reason": self.reason,
            "opening": [one.to_record() for one in self.opening],
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_record(cls, value: Any) -> "PlayedGame":
        """Read the result of ``to_record``. Raises ``StateError``."""
        label = "a game of an evaluation"
        found = record(
            value,
            label,
            **dict.fromkeys(("moves", "outcome", "reason", "fingerprint"), str),
            **dict.fromkeys(("leg", "plies"), int),
            opening=list,
        )
        opening = []
        for row in items(found["opening"], label, list):
            if len(row) != 3 or type(row[0]) is not int:
                raise StateError(f"{label}: impossible opening")
            if any(type(one) not in (*NUMBER, type(None)) for one in row[1:]):
                raise StateError(f"{label}: impossible opening")
            opening.append(DrawnPly(*row))
        game = cls(
            found["leg"],
            tuple(found["moves"].split()),
            found["outcome"],
            found["reason"],
            tuple(opening),
        )
        if game.to_record() != value:
            raise StateError(f"{label} contradicts itself")
        return game


@dataclass(frozen=True, slots=True)
class Side:
    """Exactly which weights a contestant had."""

    agent: str
    completed: int
    run: str
    """The run that exported them, which can be a parent."""
    export: str
    export_sha256: str
    """Of the manifest of the whole set."""
    weights_sha256: str
    """Of the numbers of this agent. Files with equal numbers can differ."""
    variant: str
    updates: int


@dataclass(frozen=True, slots=True)
class PairResult:
    """Both games of a pairing, with everything that they depend on."""

    pairing: Pairing
    definition: str
    """The name of the definition."""
    configuration: str
    """The hash of the configuration of the training."""
    snapshot: str
    """The boundary to which the work belonged."""
    sides: tuple[Side, Side]
    games: tuple[PlayedGame, PlayedGame]

    def to_document(self) -> dict[str, Any]:
        """Return plain data for ``from_document``."""
        return {
            "format": RESULT_FORMAT,
            "version": PROTOCOL_VERSION,
            "fixture": self.pairing.name,
            "definition": self.definition,
            "configuration": self.configuration,
            "snapshot": self.snapshot,
            "sides": [asdict(one) for one in self.sides],
            "games": [one.to_record() for one in self.games],
        }

    @classmethod
    def from_document(cls, value: Any) -> "PairResult":
        """Read the result of ``to_document``. Raises ``StateError``.

        ``check_games`` compares the games with the rules of chess.
        """
        label = "the result of an evaluation"
        names = ("format", "fixture", "definition", "configuration", "snapshot")
        found = record(
            value,
            label,
            **dict.fromkeys(names, str),
            version=int,
            **dict.fromkeys(("sides", "games"), list),
        )
        versions(found, label, format=RESULT_FORMAT, version=PROTOCOL_VERSION)
        pairing = Pairing.from_name(found["fixture"])
        sides = [
            Side(
                **record(
                    row,
                    label,
                    **dict.fromkeys(
                        ("agent", "run", "export", "export_sha256", "weights_sha256", "variant"),
                        str,
                    ),
                    **dict.fromkeys(("completed", "updates"), int),
                )
            )
            for row in items(found["sides"], label, dict)
        ]
        games = [PlayedGame.from_record(one) for one in items(found["games"], label, dict)]
        if [(one.agent, one.completed) for one in sides] != [
            (one.agent, one.completed) for one in pairing.contestants
        ]:
            raise StateError(f"{label}: {pairing.name} was played by others")
        if [one.leg for one in games] != [0, 1]:
            raise StateError(f"{label}: {pairing.name} does not have both games")
        return cls(
            pairing,
            found["definition"],
            found["configuration"],
            found["snapshot"],
            (sides[0], sides[1]),
            (games[0], games[1]),
        )


def outcome_of(plies: int, reward: float, is_terminated: bool) -> Outcome:
    """Return the outcome from the reward of the player who moved last. White moves first."""
    if not is_terminated:
        return CUTOFF
    if reward == 0:
        return "1/2-1/2"
    return "1-0" if (reward > 0) == (plies % 2 == 1) else "0-1"


def _actions(moves: Sequence[str]) -> bytes:
    """Return ``ACTION_FIELDS`` of each move as its player saw it: Black sees reflected ranks."""
    found = bytearray()
    for ply, move in enumerate(moves):
        try:
            one, two = (
                ("abcdefgh".index(move[n]) + 8 * "12345678".index(move[n + 1])) ^ 56 * (ply % 2)
                for n in (0, 2)
            )
            found += bytes((1, 0, one, two, _PROMOTIONS[move[4:]] if move[4:] else 0))
        except (IndexError, KeyError, ValueError):
            raise StateError(f"{move!r} is no move") from None
    return bytes(found)


def check_games(
    results: Sequence[PairResult], definition: EvaluationDefinition, workers: int | None = None
) -> None:
    """Play all games again by the rules, and compare how they ended. Raises ``StateError``."""
    games = [(one, game) for one in results for game in one.games]
    records = [(b"", _actions(game.moves)) for _, game in games]
    threads = default_workers() if workers is None else workers
    found = _native.check_records(records, definition.rules.native(), threads)
    for (result, game), (end, problem) in zip(games, found, strict=True):
        label = f"{result.pairing.name}, leg {game.leg}"
        if end is None:
            raise StateError(f"{label}: {problem}")
        reward, is_terminated, _, reason = end
        expected = (outcome_of(len(game.moves), reward, is_terminated), END_REASONS[reason])
        if expected != (game.outcome, game.reason):
            raise StateError(f"{label} ended with {expected}, not {(game.outcome, game.reason)}")
        planned = min(definition.sampled_plies, len(game.moves))
        is_drawn = result.pairing.mode == "sampled"
        if len(game.opening) != planned or any(
            (one.probability is None) == is_drawn or (one.entropy is None) == is_drawn
            for one in game.opening
        ):
            raise StateError(f"{label} does not say how its opening was chosen")
        if not all(map(_is_possible, game.opening)):
            raise StateError(f"{label} has impossible numbers about its opening")


def _is_possible(one: DrawnPly) -> bool:
    """Allow much more than rounding, because a game must never be refused for that."""
    rounding = 1e-6
    if one.legal < 1:
        return False
    if one.probability is None or one.entropy is None:
        return True
    most = math.log(one.legal)
    return 0 < one.probability <= 1 + rounding and -rounding <= one.entropy <= most + rounding
