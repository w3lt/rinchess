"""All agents of one boundary for inference, as one set that is complete or absent.

Each file is one of ``save_exported``, so ``load_exported`` reads it. ``set.json`` adds what the
files cannot say: the run, its ancestors, and how a fork differs from its parent.
"""

import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from rinchess_rl.checkpoint.bundle import Draft, read_bundle
from rinchess_rl.checkpoint.records import Reference
from rinchess_rl.learning.state import tensor_bytes
from rinchess_rl.population.runner import Population
from rinchess_rl.population.state import Ancestor
from rinchess_rl.population.storage import export_state, import_state
from rinchess_rl.strict import StateError, dumps, loads

EXPORT_SET_FORMAT = "rinchess-population-export-set"


def draft_export(
    name: str,
    population: Population,
    snapshot: str,
    branch: str,
    ancestry: Sequence[Ancestor],
    overrides: Mapping[str, Any],
) -> Draft:
    """Return the agents of a population at a boundary as bytes."""
    config, boundary = population.config, population.boundary
    files, updates = {}, boundary.updates
    states = {agent: export_state(population.exported(agent)) for agent in config.variants}
    for agent, state in states.items():
        buffer = io.BytesIO()
        torch.save(state, buffer)
        files[f"{agent}.pt"] = [buffer.getvalue()]
    tournament = config.tournament
    layout = {} if tournament is None else {"tournament": tournament.to_record()}
    files["set.json"] = [
        dumps(
            {
                **layout,
                "run": config.run,
                "branch": branch,
                "label": config.label,
                "snapshot": snapshot,
                "completed": boundary.completed,
                "generation": boundary.generation,
                "updates": updates,
                "configuration": config.identity(),
                "agents": {agent: one.to_dict() for agent, one in config.variants.items()},
                "ancestry": [
                    {"run": one.run, "configuration": one.configuration, "until": one.until}
                    for one in ancestry
                ],
                "overrides": dict(overrides),
            }
        )
    ]
    head = {
        "format": EXPORT_SET_FORMAT,
        "version": config.record_version,
        "id": name,
        "run": config.run,
        "completed": boundary.completed,
    }

    def check(directory: Path, reference: Reference) -> None:
        _, found = read_bundle(directory, reference)
        for agent, state in states.items():
            again = torch.load(
                io.BytesIO(found[f"{agent}.pt"]), map_location="cpu", weights_only=True
            )
            import_state(again)
            if not _is_same(state, again):
                raise StateError(f"the exported {agent} is not what was written")
        loads(found["set.json"], "set.json")

    return Draft(name, head, files, check)


def _is_same(one: Any, two: Any) -> bool:
    if isinstance(one, torch.Tensor) and isinstance(two, torch.Tensor):
        return (one.dtype, one.shape) == (two.dtype, two.shape) and tensor_bytes(
            one.cpu()
        ) == tensor_bytes(two)
    if isinstance(one, Mapping) and isinstance(two, Mapping):
        return one.keys() == two.keys() and all(_is_same(one[key], two[key]) for key in one)
    return bool(one == two)
