"""One agent of a population in a file, to play or to be examined.

A ``state_dict`` cannot tell the variants apart, because all have the same parameters. So the
file names the variant with everything that defines it, and reading compares that with the
configuration of the network. ``load_agent`` and ``load_model`` refuse these files, because they
would lose the schedule. There is no optimizer, target network, or memory in them, so training
cannot be resumed from one.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rinchess_rl.learning.agent import Agent, InputPolicy
from rinchess_rl.model.storage import from_state, to_state
from rinchess_rl.model.validity import require_valid
from rinchess_rl.population.policy import SAMPLER_VERSION
from rinchess_rl.population.variants import VARIANTS, Variant

EXPORT_FORMAT = "rinchess-population-agent"
EXPORT_VERSION = 1

_FIELDS = {
    "format",
    "version",
    "agent",
    "variant",
    "sampler",
    "input_policy",
    "network",
    "generation",
    "updates",
}


@dataclass(frozen=True, slots=True, eq=False)
class ExportedAgent:
    """An agent of a completed generation."""

    name: str
    variant: Variant
    agent: Agent
    generation: int | None
    """The last completed generation, or ``None`` before the first one."""
    updates: int
    """Successful updates. ``variant.schedule`` turns them into an exploration."""


def export_state(exported: ExportedAgent) -> dict[str, Any]:
    """Return plain data and copies of all tensors, so later updates do not change it."""
    agent = exported.agent
    require_valid(agent)
    network = to_state(agent.network)
    network["parameters"] = {n: t.detach().clone() for n, t in network["parameters"].items()}
    state = {
        "format": EXPORT_FORMAT,
        "version": EXPORT_VERSION,
        "agent": exported.name,
        "variant": exported.variant.to_dict(),
        "sampler": SAMPLER_VERSION,
        "input_policy": agent.policy.to_dict(),
        "network": network,
        "generation": exported.generation,
        "updates": exported.updates,
    }
    import_state(state)  # Nothing is written that could not be read.
    return state


def import_state(state: Mapping[str, Any]) -> ExportedAgent:
    """Check the result of ``export_state`` and create the agent on the CPU.

    Raises ``ValueError`` for anything unknown, missing, or contradictory.
    """
    if not isinstance(state, Mapping) or state.get("format") != EXPORT_FORMAT:
        raise ValueError("this is no exported agent of a population")
    if state.get("version") != EXPORT_VERSION:
        raise ValueError(f"the version is {state.get('version')!r}, not {EXPORT_VERSION}")
    if set(state) != _FIELDS:
        raise ValueError(f"unknown or missing fields: {sorted(_FIELDS ^ set(state))}")
    if state["sampler"] != SAMPLER_VERSION:
        raise ValueError(f"the sampler is {state['sampler']!r}, not {SAMPLER_VERSION}")
    variants = [one for one in VARIANTS.values() if one.to_dict() == state["variant"]]
    if not variants:
        raise ValueError(f"unknown or changed variant: {state['variant']}")
    (variant,) = variants
    name, generation, updates = (state[key] for key in ("agent", "generation", "updates"))
    if not isinstance(name, str) or not name:
        raise ValueError(f"the agent needs a name, not {name!r}")
    if type(updates) is not int or updates < 0:
        raise ValueError(f"there cannot be {updates!r} updates")
    if generation is None:
        if updates:
            raise ValueError(f"there are {updates} updates but no completed generation")
    elif type(generation) is not int or generation < 0:
        raise ValueError(f"there cannot be a generation {generation!r}")
    policy = InputPolicy.from_dict(state["input_policy"])
    if policy != InputPolicy():
        raise ValueError("agents of a population do not see the absolute color")
    network = from_state(state["network"])
    found = (network.config.gated_sum, network.config.inspection)
    if found != (variant.gated_sum, variant.inspection):
        raise ValueError(f"the network computes {found}, which is not the variant {variant.name!r}")
    if not all(_is_usable(tensor) for tensor in network.state_dict().values()):
        raise ValueError("a parameter is not finite")
    for key, tensor in network.state_dict().items():
        if state["network"]["parameters"][key].dtype != tensor.dtype:
            raise ValueError(f"{key} has another type")
    return ExportedAgent(name, variant, Agent(network, policy), generation, updates)


def _is_usable(tensor: Tensor) -> bool:
    return bool(tensor.isfinite().all())


def save_exported(exported: ExportedAgent, path: str | PathLike[str]) -> None:
    """Write a file. An interruption leaves the earlier file or none, but never half of one."""
    path = Path(path)
    partial = path.with_name(f"{path.name}.partial")
    try:
        torch.save(export_state(exported), partial)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def load_exported(path: str | PathLike[str]) -> ExportedAgent:
    """Read a file of ``save_exported``. The file cannot run code."""
    return import_state(torch.load(path, map_location="cpu", weights_only=True))
