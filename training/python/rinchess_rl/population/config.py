"""Everything that defines a run of a population, in one immutable object."""

import hashlib
import itertools
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from math import isfinite
from types import MappingProxyType
from typing import Any

import numpy as np

from rinchess_rl.learning.learner import LearnerConfig
from rinchess_rl.model.config import ModelConfig, preset
from rinchess_rl.population.budget import Budget
from rinchess_rl.population.policy import SAMPLER_VERSION
from rinchess_rl.population.tournament import EIGHT_VARIANTS, Tournament
from rinchess_rl.population.variants import AGENTS, PILOT_VARIANTS, Variant
from rinchess_rl.replay.config import ReplayConfig
from rinchess_rl.replay.identity import STREAM_VERSION, GameRules, Pair, Source, stream
from rinchess_rl.replay.starts import StartConfig
from rinchess_rl.strict import NUMBER, StateError, dumps, items, record, table, versions

POPULATION_VERSION = 1
"""The meaning of a configuration, of the seeds of all networks, and of the reports.

It is a part of the seeds, so it must not change for something that only some runs have, such as
a tournament. That has versions of its own.
"""

POPULATION_RULES = GameRules(draw_policy="auto", max_plies=400, perspective="actor", history=8)
"""A game ends as soon as a draw can be claimed. ``PILOT_RULES`` of the replay memory differ."""
EXPLICIT_RULES = GameRules(draw_policy="explicit", max_plies=400, perspective="actor", history=8)
"""A separate experiment in which claims are actions. Never mixed with the other rules."""

_VERSIONS: Mapping[str, int] = MappingProxyType(
    {"version": POPULATION_VERSION, "sampler": SAMPLER_VERSION, "streams": STREAM_VERSION}
)
_PLAIN_FIELDS = (
    "run",
    "seed",
    "label",
    "warmup",
    "batch_size",
    "slots",
    "inference_batch",
    "mateless_limit",
)
"""The fields of a configuration that are plain data already."""
_START_NUMBERS = ("random_depth", "capture_depth", "capture_weight", "attempts")


@dataclass(frozen=True, slots=True, kw_only=True)
class PopulationConfig:
    """All choices of a run. The defaults are those of the pilot."""

    run: str
    seed: int
    label: str = "pilot"
    """What the run is for. Reports carry it, so that a smoke test cannot pass for a pilot."""
    variants: Mapping[str, Variant] = field(default_factory=lambda: PILOT_VARIANTS)
    model: ModelConfig = field(default_factory=lambda: preset("tiny"))
    """The common network, without the change of any variant."""
    rules: GameRules = POPULATION_RULES
    starts: StartConfig = field(default_factory=StartConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    warmup: int = 100_000
    """Insertions that *every* agent needs, over all generations, before anybody learns."""
    batch_size: int = 64
    replay_ratio: Fraction = Fraction(1)
    """Drawn rows for each inserted row, over all agents. Exact, so no float."""
    slots: int = 240
    """The largest number of games at the same time."""
    inference_batch: int = 128
    """The largest number of positions in one evaluation. Independent of ``batch_size``."""
    mateless_limit: int = 3
    """Warn after this many generations in a row without a mate. Only a message."""
    tournament: Tournament | None = None
    """The layout of the games of eight instances, or ``None`` for the four agents.

    With one, ``starts.quotas`` are those of a pair in two consecutive generations. Use
    ``quotas`` for those of one.
    """

    def __post_init__(self) -> None:
        """Copy the variants and reject contradictions."""
        variants = MappingProxyType(dict(sorted(self.variants.items())))
        object.__setattr__(self, "variants", variants)
        agents = AGENTS if self.tournament is None else tuple(self.tournament.roster)
        if tuple(variants) != agents:
            raise ValueError(f"the agents must be {agents}, not {tuple(variants)}")
        if self.tournament is not None and _positive(self.starts.quotas) != self.tournament.both:
            raise ValueError(
                f"the starts of two generations are {self.tournament.both}, "
                f"not {_positive(self.starts.quotas)}"
            )
        if not self.run or not self.label:
            raise ValueError("a run needs a name and a label")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError(f"the seed must be an integer of 64 bits, not {self.seed!r}")
        if type(self.warmup) is not int or self.warmup < 0:
            raise ValueError(f"warmup must not be negative, not {self.warmup!r}")
        for name in ("slots", "inference_batch", "mateless_limit"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, not {value!r}")
        if self.rules.perspective != "actor":
            raise ValueError("the networks need the perspective 'actor'")
        if self.rules.history != self.model.history:
            raise ValueError(
                f"the rules show {self.rules.history} positions, "
                f"but the network needs {self.model.history}"
            )
        _ = self.budget, self.models()  # Both check their parts.
        self.initial_seeds()

    @property
    def budget(self) -> Budget:
        """How insertions become updates."""
        return Budget(self.replay_ratio, self.batch_size, len(self.variants))

    @property
    def record_version(self) -> int:
        """The version of a file about a whole run: 1 for four agents, and 2 for a tournament.

        Programs from before there were tournaments only read 1 and say so.
        """
        return 1 if self.tournament is None else 2

    @property
    def pairs(self) -> tuple[Pair, ...]:
        """All pairs of agents, each once, in the order of their games."""
        return tuple(itertools.combinations(self.variants, 2))

    @property
    def starts_per_pair(self) -> int:
        """The number of starts of each pair in each generation, which never changes."""
        if self.tournament is not None:
            return self.tournament.starts
        return sum(self.starts.quotas.values())

    def quotas(self, pair: Pair, generation: int) -> dict[Source, int]:
        """Return the requested starts of a pair in a generation, without sources that get none.

        This is the only place that decides it: plans, games, and restored states are compared
        with it. ``generation`` is counted from the beginning of the run, also after a fork.
        """
        if self.tournament is not None:
            return dict(self.tournament.quotas(pair, generation))
        return _positive(self.starts.quotas)

    def models(self) -> dict[str, ModelConfig]:
        """Return the configuration of the network of each agent."""
        return {name: one.configure(self.model) for name, one in self.variants.items()}

    def initial_seeds(self) -> dict[str, int]:
        """Return the seed of the network of each agent. It depends on the name only.

        PyTorch only uses the lowest 32 bits of a seed on the CPU, so the seeds have no others
        and must differ in these.
        """
        seeds = {
            name: stream(self.seed, "population-init", POPULATION_VERSION, name).below(2**32)
            for name in self.variants
        }
        if len(set(seeds.values())) != len(seeds):
            raise ValueError(f"two agents would start with the same network: {seeds}")
        return seeds

    def to_dict(self) -> dict[str, Any]:
        """Return all choices as plain data for JSON."""
        found = {one.name: plain(getattr(self, one.name)) for one in fields(self)}
        found["variants"] = {name: one.to_dict() for name, one in self.variants.items()}
        found["model"] = self.model.resolved()
        del found["tournament"]
        if self.tournament is not None:  # Records of four agents stay as they always were.
            found["tournament"] = self.tournament.to_record()
        found["sampler"] = SAMPLER_VERSION
        return {"version": POPULATION_VERSION, **found}

    def to_record(self) -> dict[str, Any]:
        """Return all choices as plain data from which ``from_record`` makes an equal object.

        ``to_dict`` is for people: it leaves out what has no effect and writes fractions as text.
        """
        found = {name: getattr(self, name) for name in _PLAIN_FIELDS}
        if self.tournament is not None:
            found["tournament"] = self.tournament.to_record()
        return found | {
            **_VERSIONS,
            "variants": {name: one.to_dict() for name, one in self.variants.items()},
            "model": self.model.to_dict(),
            "rules": asdict(self.rules),
            "starts": {
                **{name: getattr(self.starts, name) for name in _START_NUMBERS},
                "quotas": {source.value: count for source, count in self.starts.quotas.items()},
                "buckets": [list(one) for one in self.starts.buckets],
            },
            "replay": asdict(self.replay),
            "learner": asdict(self.learner) | {"betas": list(self.learner.betas)},
            "replay_ratio": {
                "numerator": self.replay_ratio.numerator,
                "denominator": self.replay_ratio.denominator,
            },
        }

    @classmethod
    def from_record(cls, value: Any) -> "PopulationConfig":
        """Read the result of ``to_record``. Raises ``StateError`` for anything else."""
        label = "the configuration"
        kinds: dict[str, type] = {name: int for name in (*_PLAIN_FIELDS, *_VERSIONS)}
        kinds |= {"run": str, "label": str}
        parts = ["variants", "model", "rules", "starts", "replay", "learner", "replay_ratio"]
        has_tournament = type(value) is dict and "tournament" in value
        parts += ["tournament"] * has_tournament
        found = record(value, label, **kinds, **dict.fromkeys(parts, dict))
        versions(found, label, **_VERSIONS)
        table(found["variants"], f"{label}: variants", dict)
        ratio = record(found["replay_ratio"], "replay_ratio", numerator=int, denominator=int)
        try:
            config = cls(
                **{name: found[name] for name in _PLAIN_FIELDS},
                variants={name: Variant.from_dict(one) for name, one in found["variants"].items()},
                model=ModelConfig.from_dict(_typed(ModelConfig(), found["model"], "model")),
                rules=GameRules(**_typed(POPULATION_RULES, found["rules"], "rules")),
                starts=_read_starts(found["starts"]),
                replay=ReplayConfig(**_typed(ReplayConfig(), found["replay"], "replay")),
                learner=_read_learner(found["learner"]),
                replay_ratio=Fraction(ratio["numerator"], ratio["denominator"]),
                tournament=Tournament.from_record(found["tournament"]) if has_tournament else None,
            )
        except StateError:
            raise
        except (TypeError, ValueError, ArithmeticError) as error:
            raise StateError(f"{label} is impossible: {error}") from None
        if dumps(config.to_record()) != dumps(value):
            raise StateError(f"{label} is not written in the usual way")
        return config

    def identity(self) -> str:
        """Return the hash of ``to_record``, which names exactly these choices."""
        return hashlib.sha256(dumps(self.to_record())).hexdigest()

    def digest(self) -> str:
        """Return a short name for exactly these choices, for people."""
        return hashlib.sha256(to_json(self.to_dict()).encode()).hexdigest()[:16]


def _positive(quotas: Mapping[Source, int]) -> dict[Source, int]:
    return {source: count for source, count in quotas.items() if count}


def _typed(usual: Any, value: Any, label: str) -> dict[str, Any]:
    """Return a record whose values have the types of those of an object with the usual ones.

    Fields that are missing or unknown are a question for the constructor.
    """
    table(value, label, (int, float, str, bool, list, type(None)))
    for one in fields(usual):
        expected, found = getattr(usual, one.name), value.get(one.name)
        kinds: tuple[type, ...] = (type(expected),)
        if isinstance(expected, float):
            kinds = NUMBER
        elif isinstance(expected, str):  # Also an enumeration, which a file contains as text.
            kinds = (str,)
        elif isinstance(expected, tuple):
            kinds = (list,)
        elif expected is None:
            kinds = (int, type(None))
        if one.name in value and type(found) not in kinds:
            raise StateError(f"{label}: {one.name} cannot be {found!r}"[:300])
    return dict(value)


def _read_starts(value: Any) -> StartConfig:
    numbers = dict.fromkeys(_START_NUMBERS, int)
    found = record(value, "starts", **numbers, quotas=dict, buckets=list)
    quotas = table(found["quotas"], "quotas", int)
    buckets = items(found["buckets"], "buckets", list)
    if any(len(items(one, "a bucket", int)) != 3 for one in buckets):
        raise StateError("a bucket needs three numbers")
    return StartConfig(
        **{name: found[name] for name in numbers},
        quotas={Source(name): count for name, count in quotas.items()},
        buckets=tuple((low, high, weight) for low, high, weight in buckets),
    )


def _read_learner(value: Any) -> LearnerConfig:
    found = _typed(LearnerConfig(), value, "learner")
    one, two = items(found.pop("betas", None), "betas", NUMBER)
    return LearnerConfig(**found, betas=(one, two))


def plain(value: Any) -> Any:
    """Return numbers, strings, lists, and dictionaries. Undefined numbers become ``None``."""
    if is_dataclass(value) and not isinstance(value, type):
        return {one.name: plain(getattr(value, one.name)) for one in fields(value)}
    if isinstance(value, Enum):
        return plain(value.value)
    if isinstance(value, Mapping):
        return {str(plain(key)): plain(one) for key, one in value.items()}
    if isinstance(value, list | tuple):
        return [plain(one) for one in value]
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float):
        return value if isfinite(value) else None
    if value is None or isinstance(value, str | int):
        return value
    raise TypeError(f"{type(value).__name__} is no plain data")


def to_json(value: Any, indent: int | None = None) -> str:
    """Return strict JSON, in which every number is finite."""
    return json.dumps(plain(value), indent=indent, sort_keys=indent is None, allow_nan=False)


def smoke_config(*, seed: int = 0, run: str = "smoke", **changes: Any) -> PopulationConfig:
    """Return a tiny run that reaches every part within three generations.

    Two games of four plies for each pair, so each agent inserts 24 rows in a generation. The
    second one pays for one update of each agent. Its networks are for nothing else.
    """
    values: dict[str, Any] = {
        "label": "smoke",
        "rules": GameRules(draw_policy="auto", max_plies=4, perspective="actor", history=8),
        "starts": StartConfig(quotas={Source.STANDARD: 1}),
        "replay": ReplayConfig(recent_capacity=1_000, historical_capacity=100),
        "warmup": 40,
        "batch_size": 8,
        "replay_ratio": Fraction(1, 3),
    }
    return PopulationConfig(run=run, seed=seed, **(values | changes))


def pilot8_config(*, seed: int, run: str = "pilot8", **changes: Any) -> PopulationConfig:
    """Return the experiment with eight instances: two of each family, all other choices equal.

    Every pair plays 20 games in each generation, which are 560 for all and 140 for each.
    """
    values: dict[str, Any] = {
        "label": "pilot8",
        "variants": EIGHT_VARIANTS,
        "tournament": Tournament(),
    }
    return PopulationConfig(run=run, seed=seed, **(values | changes))


def smoke8_config(*, seed: int = 0, run: str = "smoke8", **changes: Any) -> PopulationConfig:
    """Return a tiny run of eight instances that reaches every part within four generations.

    Two games of four plies for each pair, so each instance inserts 56 rows in a generation.
    From the second one on, they pay for (1, 128), (1, 256), and (2, 64) updates of each and
    units of the carry. Both quotas are one standard start. Its networks are for nothing else.
    """
    one = {Source.STANDARD: 1}
    values: dict[str, Any] = {
        "label": "smoke8",
        "variants": EIGHT_VARIANTS,
        "tournament": Tournament(one, one),
        "rules": GameRules(draw_policy="auto", max_plies=4, perspective="actor", history=8),
        "starts": StartConfig(quotas={Source.STANDARD: 2}),
        "replay": ReplayConfig(recent_capacity=1_000, historical_capacity=100),
        "warmup": 80,
        "batch_size": 8,
        "replay_ratio": Fraction(1, 5),
        "slots": 16,
    }
    return PopulationConfig(run=run, seed=seed, **(values | changes))
