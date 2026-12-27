"""Small runs of eight instances for the tests."""

from fractions import Fraction
from typing import Any

from checkpoint_child import SMALL
from rinchess_rl.population import Population, PopulationConfig, pilot8_config, smoke8_config
from rinchess_rl.replay import GameRules, ReplayConfig

IDS = ("alpha1", "alpha2", "beta1", "beta2", "delta1", "delta2", "gamma1", "gamma2")

REAL: dict[str, Any] = {
    "label": "test",
    "model": SMALL,
    "rules": GameRules(draw_policy="auto", max_plies=4, perspective="actor", history=8),
    "replay": ReplayConfig(
        recent_capacity=700, historical_capacity=60, recent_probability=0.6, alpha=0.5
    ),
    "warmup": 1000,
    "batch_size": 8,
    "replay_ratio": Fraction(1, 30),
}
"""The real 560 games with at most four plies. The second generation learns, evicts rows, replaces
historical ones, and derives starts."""


def small8(**changes: Any) -> PopulationConfig:
    """Return the smoke run with a very small network."""
    return smoke8_config(**{"model": SMALL, **changes})


def real8(**changes: Any) -> PopulationConfig:
    """Return a run with the real schedule, short games, and small tiers."""
    return pilot8_config(**{"seed": 0, "run": "real8", **REAL, **changes})


def population8(config: PopulationConfig) -> Population:
    """Return a new population without diagnostics."""
    return Population(config, probes=False, workers=1)
