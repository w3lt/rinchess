"""A complete population in a bundle of files, and back.

| File | Content |
|---|---|
| ``configuration.json`` | every choice of the run, exactly |
| ``boundary.json`` | counters, the last report, classes of networks, ancestors, environment |
| ``replay.json``, ``replay.bin`` | games, slots of all tiers, counters, and random numbers |
| ``learner-<agent>.json``, ``.bin`` | both networks, moments, steps, options, and names |
| ``random.json``, ``random.bin`` | the global random numbers of the process |

Reading rebuilds everything on the CPU and checks it. It uses no global random numbers and never
runs anything from a file.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from numpy.typing import NDArray
from torch import Tensor

from rinchess_rl.checkpoint.arrays import chunks, contents, parse
from rinchess_rl.checkpoint.bundle import Draft, read_bundle
from rinchess_rl.checkpoint.environment import VERSIONS, check_record
from rinchess_rl.checkpoint.randomness import RandomState
from rinchess_rl.checkpoint.records import Reference
from rinchess_rl.learning.state import LearnerState, NetworkState, OptimizerState, differences
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.state import (
    Ancestor,
    Boundary,
    GenerationReport,
    PopulationState,
    check_population,
    origin_of,
)
from rinchess_rl.replay.storage import pack, same_state, unpack
from rinchess_rl.strict import (
    OPTIONAL_INT,
    OPTIONAL_TEXT,
    StateError,
    dumps,
    items,
    loads,
    record,
    table,
    versions,
)

SNAPSHOT_FORMAT = "rinchess-population-snapshot"
SNAPSHOT_VERSIONS = (1, 2)
"""See ``PopulationConfig.record_version``."""

_PLAIN = (torch.float16, torch.float32, torch.float64, torch.int64, torch.int32, torch.uint8)
_KINDS = {str(torch.zeros(0, dtype=one).numpy().dtype.str): one for one in (*_PLAIN, torch.bool)}
"""The types of tensors that a file can contain, by the names of NumPy."""


@dataclass(frozen=True, slots=True, eq=False)
class Snapshot:
    """What a bundle contains."""

    state: PopulationState
    randomness: RandomState
    environment: dict[str, Any]
    """With what the numbers were computed."""


def draft_snapshot(name: str, snapshot: Snapshot, parent: Mapping[str, str] | None) -> Draft:
    """Return a snapshot as bytes. ``parent`` names the commit and the snapshot before it."""
    state = snapshot.state
    boundary = state.boundary
    files: dict[str, list[bytes]] = {
        "configuration.json": [dumps(state.config.to_record())],
        "boundary.json": [dumps(_boundary_record(snapshot))],
    }

    def add(stem: str, document: Any, arrays: Mapping[str, NDArray[Any]]) -> None:
        files[f"{stem}.json"] = [dumps({"document": document, "arrays": contents(arrays)})]
        files[f"{stem}.bin"] = list(chunks(arrays))

    add("replay", *pack(state.memory, origin_of(state.config)))
    for agent, learner in state.learners.items():
        add(f"learner-{agent}", *_pack_learner(agent, learner))
    add("random", *snapshot.randomness.to_parts())
    head = {
        "format": SNAPSHOT_FORMAT,
        "version": state.config.record_version,
        "versions": VERSIONS,
        "id": name,
        "run": state.config.run,
        "label": state.config.label,
        "completed": boundary.completed,
        "generation": boundary.generation,
        "parent": None if parent is None else dict(parent),
        "configuration": state.config.identity(),
        "counts": _counts(state),
    }
    return Draft(name, head, files)


def _counts(state: PopulationState) -> dict[str, Any]:
    """Return a few numbers for people, which are compared when the snapshot is read."""
    games = state.memory.games()
    return {
        "updates": state.boundary.updates,
        "games_played": state.memory.serial,
        "games_retained": len(games),
        "game_bytes": sum(len(one.actions) for one in games.values()),
        "recent_rows": {name: len(one.recent) for name, one in state.memory.members.items()},
        "historical_rows": {
            name: len(one.historical) for name, one in state.memory.members.items()
        },
    }


def _boundary_record(snapshot: Snapshot) -> dict[str, Any]:
    state = snapshot.state
    boundary, report = state.boundary, state.boundary.report
    found = {one.name: getattr(boundary, one.name) for one in fields(Boundary)}
    found["report"] = report and {
        one.name: getattr(report, one.name) for one in fields(GenerationReport)
    }
    return {
        "boundary": found,
        "networks": {name: dict(one) for name, one in state.networks.items()},
        "ancestry": [
            {"run": one.run, "configuration": one.configuration, "until": one.until}
            for one in state.ancestry
        ],
        "environment": snapshot.environment,
    }


def _hash(arrays: Mapping[str, NDArray[Any]]) -> str:
    digest = hashlib.sha256()
    for part in chunks(arrays):
        digest.update(part)
    return digest.hexdigest()


def _pack_learner(
    agent: str, state: LearnerState
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Return a document and arrays, which name each other.

    The tensors of all agents have equal names and shapes, so nothing else could tell whether two
    files were exchanged.
    """
    arrays = {name: tensor.numpy() for name, tensor in state.tensors()}
    document = {
        "agent": agent,
        "tensors_sha256": _hash(arrays),
        "updates": state.updates,
        **{
            kind: {
                "ties": dict(network.ties),
                "evaluating": list(network.evaluating),
                "derived": dict(network.derived),
            }
            for kind, network in (("online", state.online), ("target", state.target))
        },
        "optimizer": {
            "names": list(state.optimizer.names),
            "options": dict(state.optimizer.options),
        },
    }
    return document, arrays


def _unpack_learner(agent: str, document: Any, arrays: Mapping[str, NDArray[Any]]) -> LearnerState:
    label = "a learner"
    found = record(
        document,
        label,
        agent=str,
        tensors_sha256=str,
        updates=int,
        online=dict,
        target=dict,
        optimizer=dict,
    )
    if found["agent"] != agent:
        raise StateError(f"this is the learner of {found['agent']!r}")
    if found["tensors_sha256"] != _hash(arrays):
        raise StateError("these are the tensors of another learner")
    parts: dict[str, dict[str, Tensor]] = {
        name: {} for name in ("online", "target", "step", "exp_avg", "exp_avg_sq")
    }
    for path, array in arrays.items():
        part, _, name = path.partition("/")
        if part not in parts or not name or array.dtype.str not in _KINDS:
            raise StateError(f"{label} has the unknown tensor {path}")
        parts[part][name] = torch.from_numpy(array.copy())
    networks = {}
    for kind in ("online", "target"):
        more = record(found[kind], label, ties=dict, evaluating=list, derived=dict)
        networks[kind] = NetworkState(
            tensors=parts[kind],
            ties=table(more["ties"], f"{label}: ties", str),
            evaluating=tuple(items(more["evaluating"], f"{label}: modes", str)),
            derived=table(more["derived"], f"{label}: derived buffers", str),
        )
    optimizer = record(found["optimizer"], label, names=list, options=dict)
    return LearnerState(
        updates=found["updates"],
        **networks,
        optimizer=OptimizerState(
            names=tuple(items(optimizer["names"], f"{label}: names", str)),
            options=optimizer["options"],
            steps=parts["step"],
            first=parts["exp_avg"],
            second=parts["exp_avg_sq"],
        ),
    )


def read_snapshot(directory: Path, reference: Reference) -> Snapshot:
    """Read a snapshot, and check its files, its parts, and how they fit together.

    Games are not played again and no network is built: ``Population.restored`` does both.
    Raises ``StateError``.
    """
    manifest, files = read_bundle(directory, reference)
    check_manifest(manifest)
    config = PopulationConfig.from_record(_json(files, "configuration.json"))
    versions(manifest, "the manifest", version=config.record_version)
    expected = {"configuration.json", "boundary.json"} | {
        f"{stem}.{kind}"
        for stem in ("replay", "random", *(f"learner-{agent}" for agent in config.variants))
        for kind in ("json", "bin")
    }
    if files.keys() != expected:
        raise StateError(f"other files than expected: {sorted(files.keys() ^ expected)[:4]}")
    memory = unpack(*_parts(files, "replay"), origin_of(config))
    learners = {}
    for agent in config.variants:
        try:
            learners[agent] = _unpack_learner(agent, *_parts(files, f"learner-{agent}"))
        except StateError as error:
            raise StateError(f"{agent}: {error}") from None
    rest = record(
        _json(files, "boundary.json"),
        "the boundary",
        boundary=dict,
        networks=dict,
        ancestry=list,
        environment=dict,
    )
    state = PopulationState(
        config=config,
        boundary=_boundary(rest["boundary"]),
        memory=memory,
        learners=learners,
        networks=table(rest["networks"], "the networks", dict),
        ancestry=tuple(
            Ancestor(**record(one, "an ancestor", run=str, configuration=str, until=int))
            for one in rest["ancestry"]
        ),
    )
    check_population(state)
    shown = {
        "run": config.run,
        "label": config.label,
        "configuration": config.identity(),
        "completed": state.boundary.completed,
        "generation": state.boundary.generation,
        "counts": _counts(state),
    }
    if wrong := [name for name, value in shown.items() if manifest[name] != value]:
        raise StateError(f"the manifest of {reference.id} contradicts its files: {wrong}")
    randomness = RandomState.from_parts(*_parts(files, "random"))
    return Snapshot(state, randomness, check_record(rest["environment"]))


def check_manifest(manifest: dict[str, Any]) -> None:
    """Raise ``StateError`` unless this version can read the snapshot."""
    label = "the manifest"
    if manifest.get("format") != SNAPSHOT_FORMAT:
        raise StateError(
            "this is no complete snapshot of a population, so nothing can go on from it"
        )
    if manifest.get("version") not in SNAPSHOT_VERSIONS:
        raise StateError(f"{label}: this program does not read version {manifest.get('version')}")
    versions(manifest, label, versions=VERSIONS)
    record(
        manifest,
        label,
        **dict.fromkeys(("format", "id", "run", "label", "configuration"), str),
        **dict.fromkeys(("version", "completed"), int),
        **dict.fromkeys(("versions", "counts"), dict),
        generation=OPTIONAL_INT,
        parent=(dict, type(None)),
        files=list,
    )


def _json(files: Mapping[str, bytes], name: str) -> Any:
    return loads(files[name], name)


def _parts(files: Mapping[str, bytes], stem: str) -> tuple[Any, dict[str, NDArray[Any]]]:
    found = record(_json(files, f"{stem}.json"), stem, document=dict, arrays=list)
    return found["document"], parse(found["arrays"], files[f"{stem}.bin"], stem)


def _boundary(value: Any) -> Boundary:
    found = record(
        value,
        "the boundary",
        **dict.fromkeys(("carry", "updates", "eligible_insertions", "mateless"), int),
        **dict.fromkeys(("generation", "first_eligible"), OPTIONAL_INT),
        first_mate=OPTIONAL_TEXT,
        report=(dict, type(None)),
    )
    if found["report"] is not None:
        report = record(
            found["report"],
            "the last report",
            **dict.fromkeys(("generation", "insertions", "steps", "carry"), int),
            is_eligible=bool,
            document=str,
        )
        found["report"] = GenerationReport(**report)
    return Boundary(**found)


def snapshot_differences(one: Snapshot, two: Snapshot) -> list[str]:
    """Return the names of everything in which two snapshots differ in any bit."""
    first, second = one.state, two.state
    found = [
        name
        for name in ("config", "boundary", "networks", "ancestry")
        if getattr(first, name) != getattr(second, name)
    ]
    found += [f"memory: {name}" for name in same_state(first.memory, second.memory)]
    if first.learners.keys() != second.learners.keys():
        return [*found, "agents"]
    for name, learner in first.learners.items():
        found += [f"{name}: {part}" for part in differences(learner, second.learners[name])]
    found += [f"random: {part}" for part in one.randomness.differences(two.randomness)]
    return found + ["environment"] * (one.environment != two.environment)


def component_bytes(draft: Draft) -> dict[str, int]:
    """Return the size of each file of a draft."""
    return {name: sum(map(len, parts)) for name, parts in draft.files.items()}


def digest_of(value: Any) -> str:
    """Return the hash of some plain data."""
    return hashlib.sha256(dumps(value)).hexdigest()


def as_json(value: Any) -> Any:
    """Return plain data as it is after a file, with lists instead of tuples."""
    return json.loads(dumps(value))
