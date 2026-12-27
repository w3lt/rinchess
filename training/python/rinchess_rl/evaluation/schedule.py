"""Which pairs of games a boundary has, as a pure function of its number and the definition.

The unit of all work is a pair: two games between the same contestants with exchanged colors, both
from the initial position. Its name says everything about it apart from the snapshot, which a
``Fixture`` adds.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from rinchess_rl import _native
from rinchess_rl.evaluation.definition import PROTOCOL_VERSION, EvaluationDefinition
from rinchess_rl.replay.identity import stream
from rinchess_rl.strict import StateError

type Kind = Literal["league", "history", "exhibition"]
type Mode = Literal["greedy", "sampled"]

MODES: tuple[Mode, ...] = ("greedy", "sampled")

_NAME = re.compile(
    r"C(?P<completed>0|[1-9]\d*)/(?P<kind>league|history|exhibition)/(?P<first>[a-z]+\d*)\+"
    r"(?P<second>[a-z]+\d*|C(?:0|[1-9]\d*))/(?P<mode>greedy|sampled)/(?P<number>0|[1-9]\d*)"
)


@dataclass(frozen=True, slots=True, order=True)
class Contestant:
    """An agent at one boundary. The same agent at another one is another contestant."""

    agent: str
    completed: int

    def __str__(self) -> str:
        return f"{self.agent}@G{self.completed}"

    @property
    def title(self) -> str:
        """The name for people, such as ``Gamma 2 @ G100``."""
        name = self.agent.rstrip("0123456789")
        return f"{f'{name.title()} {self.agent[len(name) :]}'.strip()} @ G{self.completed}"


@dataclass(frozen=True, slots=True)
class Pairing:
    """Two games. In leg 0 the first contestant has White, and in leg 1 the second one."""

    kind: Kind
    completed: int
    first: Contestant
    """In a history, the current agent, and otherwise the one with the lower name."""
    second: Contestant
    mode: Mode
    number: int
    """That of the pair among all pairs of these contestants. The greedy ones come first."""

    def __post_init__(self) -> None:
        """Reject contestants that must not meet."""
        one, two = self.first, self.second
        if self.kind == "history":
            is_right = one.agent == two.agent and two.completed < one.completed == self.completed
        else:
            is_right = one.agent < two.agent and one.completed == two.completed == self.completed
        if not is_right or self.number < 0 or self.completed < 0:
            raise ValueError(f"{one} against {two} is no pairing of kind {self.kind}")

    @property
    def name(self) -> str:
        """The name of the work, which ``from_name`` reads."""
        two = self.second
        other = f"C{two.completed}" if self.kind == "history" else two.agent
        return f"C{self.completed}/{self.kind}/{self.first.agent}+{other}/{self.mode}/{self.number}"

    @classmethod
    def from_name(cls, name: str) -> "Pairing":
        """Read a name. Raises ``StateError`` for anything that ``name`` never returns."""
        found = _NAME.fullmatch(name)
        if found is None:
            raise StateError(f"{name!r} is no fixture of an evaluation"[:300])
        completed, other = int(found["completed"]), found["second"]
        first = Contestant(found["first"], completed)
        if other.startswith("C"):
            second = Contestant(first.agent, int(other[1:]))
        else:
            second = Contestant(other, completed)
        try:
            made = cls(
                found["kind"],  # type: ignore[arg-type]
                completed,
                first,
                second,
                found["mode"],  # type: ignore[arg-type]
                int(found["number"]),
            )
        except ValueError as error:
            raise StateError(str(error)) from None
        if made.name != name:
            raise StateError(f"{name!r} is no fixture of an evaluation")
        return made

    @property
    def contestants(self) -> tuple[Contestant, Contestant]:
        """Both of them, the first one first."""
        return self.first, self.second

    def white(self, leg: int) -> Contestant:
        """Return who has White."""
        return self.contestants[leg]

    def black(self, leg: int) -> Contestant:
        """Return who has Black."""
        return self.contestants[1 - leg]

    def draw(self, seed: int, leg: int, ply: int) -> _native.Rng:
        """Return the random numbers for one drawn ply, of which exactly one is used.

        The key contains neither the present C nor a snapshot. So the same matchup gets the same
        numbers in every round, although not the same positions.
        """
        other = self.second.completed if self.kind == "history" else self.second.agent
        key = (self.kind, self.first.agent, other, self.number, leg, ply)
        return stream(seed, "evaluation-opening", PROTOCOL_VERSION, *key)


def _matchup(
    kind: Kind, completed: int, one: Contestant, two: Contestant, definition: EvaluationDefinition
) -> list[Pairing]:
    return [
        Pairing(
            kind, completed, one, two, "greedy" if number < definition.greedy else "sampled", number
        )
        for number in range(definition.pairs)
    ]


def _everybody(
    kind: Kind, completed: int, agents: Sequence[str], definition: EvaluationDefinition
) -> list[Pairing]:
    return [
        pairing
        for one, two in combinations([Contestant(name, completed) for name in sorted(agents)], 2)
        for pairing in _matchup(kind, completed, one, two, definition)
    ]


def plan_round(
    completed: int, agents: Sequence[str], definition: EvaluationDefinition
) -> tuple[Pairing, ...]:
    """Return all pairs of games of a boundary: the league, then the history by its anchors.

    The order of ``agents`` does not matter. Without any games, the result is empty.
    """
    cadence, names = definition.cadence, sorted(set(agents))
    if len(names) != len(agents) or completed < 0:
        raise ValueError(f"impossible round: C = {completed}, {list(agents)}")
    found: list[Pairing] = []
    if cadence.has_league(completed):
        found += _everybody("league", completed, names, definition)
    for anchor in cadence.anchors(completed):
        for name in names:
            now, before = Contestant(name, completed), Contestant(name, anchor)
            found += _matchup("history", completed, now, before, definition)
    if len({one.name for one in found}) != len(found):
        raise AssertionError("a fixture was planned twice")
    return tuple(found)


def plan_exhibition(
    completed: int, agents: Sequence[str], definition: EvaluationDefinition
) -> tuple[Pairing, ...]:
    """Return games between current agents that belong to no round and to no table of one."""
    if len(set(agents)) != len(agents) or len(agents) < 2:
        raise ValueError(f"an exhibition needs at least two different agents, not {list(agents)}")
    return tuple(_everybody("exhibition", completed, agents, definition))
