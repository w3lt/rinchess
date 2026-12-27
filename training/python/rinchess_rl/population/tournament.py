"""Who plays whom in the population of eight, and which starts each pair gets.

There are four families with two instances each. A family says with which variant an instance
begins, and never changes. The variant that an instance uses now is a choice of the
configuration: a fork or the control without variants can have another one, and the tournament
stays the same.

Every pair plays in every generation. It gets 10 starts, by one of two quotas that take turns,
so that two consecutive generations have the same shares as the 20 starts of the four agents.
Which one it is follows from the families, the replicas, and the number of the generation, and
from no random number. Nothing here reads the text of a name.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from rinchess_rl.population.variants import (
    EXPLORATORY,
    FREE,
    PILOT_VARIANTS,
    RELATIONAL,
    SPATIAL,
    Variant,
)
from rinchess_rl.replay.identity import Pair, Source
from rinchess_rl.strict import StateError, record, table, versions

ROSTER_VERSION = 1
"""The meaning of ``EIGHT``."""
QUOTA_VERSION = 1
"""The rule of ``Tournament.has_first``."""

TEMPLATES: Mapping[str, Variant] = MappingProxyType(
    {"alpha": FREE, "beta": RELATIONAL, "gamma": SPATIAL, "delta": EXPLORATORY}
)
"""The variant with which the instances of each family begin."""
_FIRST_FAMILIES = frozenset({"alpha", "gamma"})
"""Families whose two instances play each other by the first quotas in even generations."""


@dataclass(frozen=True, slots=True)
class Member:
    """The permanent place of an instance."""

    family: str
    replica: int

    def to_dict(self) -> dict[str, Any]:
        """Return plain data, with the name of the variant with which the instance began."""
        return {
            "family": self.family,
            "replica": self.replica,
            "template": TEMPLATES[self.family].name,
        }


EIGHT: Mapping[str, Member] = MappingProxyType(
    {
        "alpha1": Member("alpha", 1),
        "alpha2": Member("alpha", 2),
        "beta1": Member("beta", 1),
        "beta2": Member("beta", 2),
        "delta1": Member("delta", 1),
        "delta2": Member("delta", 2),
        "gamma1": Member("gamma", 1),
        "gamma2": Member("gamma", 2),
    }
)
"""The only roster of version 1, in the order of a replay memory."""

FIRST_QUOTAS: Mapping[Source, int] = MappingProxyType(
    {
        Source.STANDARD: 4,
        Source.RANDOM: 3,
        Source.CAPTURES: 1,
        Source.ALTERNATIVE: 1,
        Source.REVERSE: 1,
    }
)
"""A: the starts of one half of the pairs."""
SECOND_QUOTAS: Mapping[Source, int] = MappingProxyType(
    {
        Source.STANDARD: 4,
        Source.RANDOM: 2,
        Source.CAPTURES: 2,
        Source.ALTERNATIVE: 1,
        Source.REVERSE: 1,
    }
)
"""B: the starts of the other half."""


def _frozen(quotas: Mapping[Source, int]) -> Mapping[Source, int]:
    """Return an immutable copy in the order of the sources, without those that get nothing."""
    if unknown := [name for name in quotas if not isinstance(name, Source)]:
        raise ValueError(f"unknown sources {unknown}")
    if any(type(count) is not int or count < 0 for count in quotas.values()):
        raise ValueError(f"quotas must be integers from 0 on, not {dict(quotas)}")
    return MappingProxyType({one: quotas[one] for one in Source if quotas.get(one)})


@dataclass(frozen=True, slots=True)
class Tournament:
    """The permanent layout of all games of a run with eight instances."""

    first: Mapping[Source, int] = field(default_factory=lambda: FIRST_QUOTAS)
    """A: the starts of a pair in the generations in which ``has_first`` holds."""
    second: Mapping[Source, int] = field(default_factory=lambda: SECOND_QUOTAS)
    """B: its starts in all others."""
    roster: Mapping[str, Member] = field(default_factory=lambda: EIGHT)

    def __post_init__(self) -> None:
        """Copy everything and reject other rosters and quotas of different sizes."""
        if dict(self.roster) != dict(EIGHT):
            wrong = sorted(
                name
                for name in self.roster.keys() | EIGHT.keys()
                if self.roster.get(name) != EIGHT.get(name)
            )
            raise ValueError(f"the roster of version {ROSTER_VERSION} is another one: {wrong}")
        object.__setattr__(self, "roster", EIGHT)
        for name in ("first", "second"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        one, two = sum(self.first.values()), sum(self.second.values())
        if one != two or not one:
            raise ValueError(f"both quotas need equally many starts, not {one} and {two}")

    @property
    def starts(self) -> int:
        """The number of starts of each pair in each generation."""
        return sum(self.first.values())

    @property
    def both(self) -> dict[Source, int]:
        """The starts of each pair in two consecutive generations."""
        found = Counter(self.first) + Counter(self.second)
        return {source: found[source] for source in Source if found[source]}

    def has_first(self, pair: Pair, generation: int) -> bool:
        """Return whether a pair plays by the first quotas in a generation of the run.

        Among the pairs of any two different families, two of four do, and in the next
        generation the other two.
        """
        if generation < 0:
            raise ValueError(f"there is no generation {generation}")
        one, two = (self.roster[name] for name in pair)
        if one == two:
            raise ValueError(f"{pair} is no pair of different instances")
        if one.family == two.family:
            is_first = one.family in _FIRST_FAMILIES
        else:
            is_first = one.replica == two.replica
        return is_first == (generation % 2 == 0)

    def quotas(self, pair: Pair, generation: int) -> Mapping[Source, int]:
        """Return the requested starts of a pair in a generation."""
        return self.first if self.has_first(pair, generation) else self.second

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return {
            "roster_version": ROSTER_VERSION,
            "quota_version": QUOTA_VERSION,
            "roster": {name: one.to_dict() for name, one in self.roster.items()},
            "first": {source.value: count for source, count in self.first.items()},
            "second": {source.value: count for source, count in self.second.items()},
        }

    @classmethod
    def from_record(cls, value: Any) -> "Tournament":
        """Read the result of ``to_record``. Raises ``StateError`` for anything else."""
        label = "the tournament"
        found = record(
            value,
            label,
            roster_version=int,
            quota_version=int,
            **dict.fromkeys(("roster", "first", "second"), dict),
        )
        versions(found, label, roster_version=ROSTER_VERSION, quota_version=QUOTA_VERSION)
        for name, one in table(found["roster"], label, dict).items():
            record(one, f"{label}: {name}", family=str, replica=int, template=str)
            if name not in EIGHT or one != EIGHT[name].to_dict():
                raise StateError(f"{label}: {name} cannot be {one}"[:300])
        quotas = [table(found[name], f"{label}: {name}", int) for name in ("first", "second")]
        try:
            first, second = ({Source(name): n for name, n in one.items()} for one in quotas)
            roster = {name: EIGHT[name] for name in found["roster"]}
            return cls(first, second, roster)
        except ValueError as error:
            raise StateError(f"{label} is impossible: {error}") from None


EIGHT_VARIANTS: Mapping[str, Variant] = MappingProxyType(
    {name: TEMPLATES[one.family] for name, one in EIGHT.items()}
)
"""The variants with which all instances begin."""
EIGHT_FREE: Mapping[str, Variant] = MappingProxyType(dict.fromkeys(EIGHT, FREE))
"""The control: eight learners that differ only in their initialization and random numbers."""

assert dict(TEMPLATES) == dict(PILOT_VARIANTS)  # Families are named after the four agents.
