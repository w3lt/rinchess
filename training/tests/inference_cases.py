"""Small agents of all designs for the tests of exported files."""

from typing import Any

from rinchess_rl.inference import About
from rinchess_rl.learning.agent import Agent
from rinchess_rl.model import ModelConfig, build_model, preset

SMALL: dict[str, Any] = {
    "width": 16,
    "square_width": 8,
    "edge_width": 8,
    "edge_read_width": 8,
    "expansion": 2,
    "blocks": 1,
}
DESIGNS: dict[str, dict[str, Any]] = {
    "free": {},
    "relational": {"gated_sum": "plain"},
    "spatial": {"inspection": "entmax15"},
}
"""The networks of the variants. ``exploratory`` has the one of ``free``."""


def small(**changes: Any) -> ModelConfig:
    """Return a configuration that is exported as quickly as possible."""
    return preset("tiny", **(SMALL | changes))


def agent(design: str = "free", *, seed: int = 0, **changes: Any) -> Agent:
    """Return an agent with random weights."""
    config = small(**(DESIGNS[design] | changes))
    return Agent(build_model(config, seed=seed)).eval().requires_grad_(False)


def about(design: str = "free", **changes: Any) -> About:
    """Describe an agent that does not exist."""
    values: dict[str, Any] = {
        "agent": "tiny",
        "design": design,
        "run": "none",
        "completed": 0,
        "updates": 0,
    }
    return About(**(values | changes))
