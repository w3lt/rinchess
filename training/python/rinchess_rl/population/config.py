"""Everything that defines a run of a population, in one immutable object."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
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
from rinchess_rl.population.variants import AGENTS, PILOT_VARIANTS, Variant
from rinchess_rl.replay.identity import GameRules, Source, stream
from rinchess_rl.replay.memory import ReplayConfig
from rinchess_rl.replay.starts import StartConfig

POPULATION_VERSION = 1
"""The meaning of a configuration, of the seeds of all networks, and of the reports."""

POPULATION_RULES = GameRules(draw_policy="auto", max_plies=400, perspective="actor", history=8)
"""A game ends as soon as a draw can be claimed. ``PILOT_RULES`` of the replay memory differ."""
EXPLICIT_RULES = GameRules(draw_policy="explicit", max_plies=400, perspective="actor", history=8)
"""A separate experiment in which claims are actions. Never mixed with the other rules."""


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

    def __post_init__(self) -> None:
        """Copy the variants and reject contradictions."""
        variants = MappingProxyType(dict(sorted(self.variants.items())))
        object.__setattr__(self, "variants", variants)
        if tuple(variants) != AGENTS:
            raise ValueError(f"the agents must be {AGENTS}, not {tuple(variants)}")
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
        found["sampler"] = SAMPLER_VERSION
        return {"version": POPULATION_VERSION, **found}

    def digest(self) -> str:
        """Return a short name for exactly these choices."""
        return hashlib.sha256(to_json(self.to_dict()).encode()).hexdigest()[:16]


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
