"""Everything that decides which games an evaluation has and how they are played.

A definition is written once, when a run is created, and never changes. Its hash is a part of the
name of every result. How far a run goes is stored next to it and not in it, because that changes
no game.
"""

import hashlib
from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Any

from rinchess_rl.population.config import POPULATION_RULES
from rinchess_rl.population.policy import SAMPLER_VERSION, Exploration
from rinchess_rl.replay.identity import STREAM_VERSION, GameRules
from rinchess_rl.strict import NUMBER, StateError, dumps, record, versions

PROTOCOL_VERSION = 1
"""The meaning of a definition, of the names and random numbers of its games, and of a result."""
GREEDY_RULE = "the legal action with the largest value, and of equal ones the first"

_VERSIONS = {
    "version": PROTOCOL_VERSION,
    "sampler": SAMPLER_VERSION,
    "streams": STREAM_VERSION,
    "greedy_rule": GREEDY_RULE,
}


@dataclass(frozen=True, slots=True)
class Cadence:
    """When something happens, by the number C of completed generations and nothing else."""

    league: int = 10
    """All pairs of current agents play at positive multiples of this."""
    history: int = 25
    """Every agent plays its own export from this many generations ago, at multiples of it."""
    major: int = 100
    """At multiples of this, it plays the last three such exports and the initial one."""

    def __post_init__(self) -> None:
        """Reject a cadence whose opponents could be the same or missing."""
        if any(type(one) is not int or one < 1 for one in asdict(self).values()):
            raise ValueError(f"a cadence needs positive integers, not {self}")
        if self.major % self.history or self.major < 4 * self.history:
            raise ValueError("the major rounds must be multiples of at least 4 historical ones")

    def has_league(self, completed: int) -> bool:
        """Return whether all pairs of current agents play."""
        return completed > 0 and completed % self.league == 0

    def anchors(self, completed: int) -> tuple[int, ...]:
        """Return the boundaries whose exports the current agents play, in ascending order."""
        if completed <= 0 or completed % self.history:
            return ()
        if completed % self.major:
            return (completed - self.history,)
        return (0, *(completed - n * self.history for n in (3, 2, 1)))

    def is_major(self, completed: int) -> bool:
        """Return whether every agent plays its initial self and three later ones."""
        return completed > 0 and completed % self.major == 0

    def has_round(self, completed: int) -> bool:
        """Return whether there are any games."""
        return self.has_league(completed) or bool(self.anchors(completed))

    def is_exported(self, completed: int) -> bool:
        """Return whether all agents are exported at a boundary, also at the initial one."""
        return completed % self.league == 0 or completed % self.history == 0

    def kept(self, completed: int) -> tuple[int, ...]:
        """Return the exports up to a boundary that later rounds can need, in ascending order.

        These are the initial one and the latest four multiples of ``history``: one more than a
        major round uses, because the boundary itself can be one of them.
        """
        last = completed - completed % self.history
        latest = (last - n * self.history for n in range(4))
        return tuple(sorted({0, *(one for one in latest if one > 0)}))


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationDefinition:
    """The protocol of all games of a run that are no training."""

    label: str
    seed: int
    """Of the random openings only. It has nothing to do with the seed of the training."""
    device: str
    """The type of the device on which all games are played, such as ``mps``."""
    cadence: Cadence = field(default_factory=Cadence)
    greedy: int = 1
    """Pairs of games without any random number, for each two contestants."""
    sampled: int = 4
    """Pairs of games whose first plies are drawn."""
    sampled_plies: int = 6
    """How many plies are drawn in these, counted from the initial position."""
    temperature: float = 0.10
    """That of the softmax over legal values for drawn plies. The same for all contestants."""
    rules: GameRules = POPULATION_RULES
    slots: int = 240
    """The largest number of games at the same time."""
    inference_batch: int = 128
    """The largest number of positions in one evaluation."""

    def __post_init__(self) -> None:
        """Reject what no evaluation can do."""
        if not self.label or self.device not in ("cpu", "mps", "cuda"):
            raise ValueError(f"impossible label or device: {self.label!r}, {self.device!r}")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError(f"the seed must be an integer of 64 bits, not {self.seed!r}")
        for name in ("greedy", "sampled", "sampled_plies"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be an integer from 0 on")
        if type(self.slots) is not int or self.slots < 2:
            raise ValueError("both games of a pair need a slot")
        if type(self.inference_batch) is not int or self.inference_batch < 1:
            raise ValueError("inference_batch must be a positive integer")
        if not self.pairs:
            raise ValueError("two contestants need at least one pair of games")
        if not (isfinite(self.temperature) and self.temperature > 0):
            raise ValueError(f"the temperature must be positive, not {self.temperature!r}")
        if self.rules.draw_policy != "auto":
            raise ValueError(
                "evaluations need automatic claims of draws; a run in which claims are actions "
                "cannot be evaluated by this protocol"
            )
        if self.rules.perspective != "actor":
            raise ValueError("the networks need the perspective 'actor'")

    @property
    def pairs(self) -> int:
        """The number of pairs of games between two contestants."""
        return self.greedy + self.sampled

    @property
    def exploration(self) -> Exploration:
        """How a drawn ply is chosen: never uniformly, and the same for every contestant."""
        return Exploration(0.0, self.temperature)

    @property
    def name(self) -> str:
        """The name of the definition in every fixture, which contains its hash."""
        digest = hashlib.sha256(dumps(self.to_record())).hexdigest()
        return f"evaluation-{PROTOCOL_VERSION}-{digest[:32]}"

    @property
    def short(self) -> str:
        """The beginning of the hash, for the names of directories."""
        return self.name.rpartition("-")[2][:8]

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return asdict(self) | {"temperature": float(self.temperature)} | _VERSIONS

    @classmethod
    def from_record(cls, value: Any) -> "EvaluationDefinition":
        """Read the result of ``to_record``. Raises ``StateError`` for anything else."""
        label = "the evaluation"
        numbers = ("seed", "greedy", "sampled", "sampled_plies", "slots", "inference_batch")
        found = dict(
            record(
                value,
                label,
                **dict.fromkeys((*numbers, "version", "sampler", "streams"), int),
                **dict.fromkeys(("label", "device", "greedy_rule"), str),
                temperature=NUMBER,
                cadence=dict,
                rules=dict,
            )
        )
        versions(found, label, **_VERSIONS)
        cadence = record(found["cadence"], label, league=int, history=int, major=int)
        rules = record(
            found["rules"], label, draw_policy=str, max_plies=int, perspective=str, history=int
        )
        kept: dict[str, Any] = {n: one for n, one in found.items() if n not in _VERSIONS}
        try:
            kept |= {"cadence": Cadence(**cadence), "rules": GameRules(**rules)}
            made = cls(**kept)
        except (TypeError, ValueError) as error:
            raise StateError(f"{label} is impossible: {error}") from None
        if dumps(made.to_record()) != dumps(value):
            raise StateError(f"{label} is not written in the usual way")
        return made


@dataclass(frozen=True, slots=True)
class RunEvaluation:
    """What ``run.json`` says about the evaluation of a run."""

    definition: EvaluationDefinition
    limit: int = 1_000
    """The number of completed generations at which the run is complete."""

    def __post_init__(self) -> None:
        """Reject a run that could not begin."""
        if type(self.limit) is not int or self.limit < 1:
            raise ValueError(f"the limit must be a positive integer, not {self.limit!r}")

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return {
            "definition": self.definition.to_record(),
            "name": self.definition.name,
            "limit": self.limit,
        }

    @classmethod
    def from_record(cls, value: Any) -> "RunEvaluation":
        """Read the result of ``to_record``. Raises ``StateError``."""
        found = record(value, "the evaluation", definition=dict, name=str, limit=int)
        definition = EvaluationDefinition.from_record(found["definition"])
        if found["name"] != definition.name:
            raise StateError("the evaluation has another name than its content")
        try:
            return cls(definition, found["limit"])
        except ValueError as error:
            raise StateError(str(error)) from None


def pilot_evaluation(*, seed: int, device: str, **changes: Any) -> EvaluationDefinition:
    """Return the protocol for ``pilot8``: ten games for each two contestants."""
    return EvaluationDefinition(**{"label": "pilot8", "seed": seed, "device": device, **changes})


def smoke_evaluation(*, seed: int = 0, device: str = "cpu", **changes: Any) -> EvaluationDefinition:
    """Return a tiny protocol that has every kind of round within 20 generations.

    The cadence is that of the pilot divided by five. Games end after ten plies.
    """
    values: dict[str, Any] = {
        "label": "smoke",
        "cadence": Cadence(2, 5, 20),
        "sampled": 1,
        "rules": GameRules(draw_policy="auto", max_plies=10, perspective="actor", history=8),
        "slots": 32,
    }
    return EvaluationDefinition(seed=seed, device=device, **(values | changes))
