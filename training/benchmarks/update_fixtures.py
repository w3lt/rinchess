"""The work that every measurement of an update repeats: batches, and a learner to start from.

The batches are drawn by the replay memory from random games that were played for this purpose
only. No run is read. The learner has made some steps with random gradients, so its optimizer
has moments, and its two networks differ. It is thrown away after each measurement.
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from replay_bench import AGENTS, QUICK, RUN
from rinchess_rl import Observation
from rinchess_rl.learning import Agent, ChessTransitions, Learner, LearnerState
from rinchess_rl.learning.state import (
    check_network,
    restore_network,
    restore_optimizer,
    tensor_hash,
)
from rinchess_rl.model import ModelConfig, ModelInputs
from rinchess_rl.population import PopulationConfig, pilot8_config
from rinchess_rl.replay import Planner, ReplayMemory, pair_games

# `replay_bench` has added the examples to the path.
from model_check import example_model  # isort: skip
from replay_games import Driver  # isort: skip

NETWORKS = ("free", "relational", "spatial")
"""The variants of the pilot whose networks differ. ``exploratory`` has that of ``free``."""
BATCH = 64
STEPS = 3
"""Steps of the optimizer before a measurement. The first one would create the moments."""


@cache
def population() -> PopulationConfig:
    """Return the resolved choices of the pilot, for its networks and its learner."""
    return pilot8_config(run=RUN, seed=0, label="benchmark")


def network_config(network: str) -> ModelConfig:
    """Return the network of a variant as the population resolves it."""
    config = population()
    models = config.models()
    for agent, variant in config.variants.items():
        if network in NETWORKS and variant.name == network:
            return models[agent]
    raise ValueError(f"there is no network {network!r}, only {NETWORKS}")


# Batches


def make_batches(count: int, rows: int = BATCH, seed: int = 0) -> list[ChessTransitions]:
    """Play random games, and draw batches from them as training does."""
    rules = population().rules
    memory = ReplayMemory(RUN, AGENTS, rules, seed=seed, config=QUICK)
    planner, driver = Planner(RUN, rules, seed=seed), Driver(seed)
    generation = 0
    while min(memory.tiers(agent).insertions for agent in AGENTS) < QUICK.recent_capacity:
        view = memory.freeze(generation)
        starts = [one for pair in memory.pairs for one in planner.plan(pair, generation, view)]
        view.release()
        memory.commit(generation, driver.play(pair_games(starts), rules, slots=240))
        generation += 1
    return [memory.materialize(memory.draw(AGENTS[0], rows)) for _ in range(count)]


def arrays(batch: ChessTransitions) -> dict[str, np.ndarray]:
    """Return all arrays of a batch by name."""
    found: dict[str, np.ndarray] = {}
    for field in fields(batch):
        value = getattr(batch, field.name)
        if isinstance(value, Observation):
            found |= {f"{field.name}.{one.name}": getattr(value, one.name) for one in fields(value)}
        else:
            found[field.name] = np.asarray(value)
    return found


def digest(batches: Sequence[ChessTransitions]) -> str:
    """Return a hash of the names, types, shapes, and numbers of all arrays, in order."""
    found = hashlib.sha256()
    for batch in batches:
        for name, array in arrays(batch).items():
            found.update(f"{name} {array.dtype} {array.shape} ".encode())
            found.update(np.ascontiguousarray(array).tobytes())
    return found.hexdigest()


def save(batches: Sequence[ChessTransitions], path: Path) -> None:
    """Write batches for another process."""
    named = {f"{n}/{k}": array for n, one in enumerate(batches) for k, array in arrays(one).items()}
    np.savez(path, allow_pickle=False, **named)


def load(path: Path) -> list[ChessTransitions]:
    """Read the result of ``save``."""
    with np.load(path, allow_pickle=False) as file:
        stored = {name: file[name] for name in file.files}
    batches = []
    for number in range(len({name.partition("/")[0] for name in stored})):
        own = {
            name.partition("/")[2]: array
            for name, array in stored.items()
            if name.partition("/")[0] == str(number)
        }
        before, after = (
            Observation(**{one.name: own[f"{side}.{one.name}"] for one in fields(Observation)})
            for side in ("before", "after")
        )
        plain = {name: array for name, array in own.items() if "." not in name}
        perspective = str(plain.pop("perspective"))
        batches.append(
            ChessTransitions(before=before, after=after, perspective=perspective, **plain)
        )
    return batches


# Learners


def agent_of(learner: Learner[ModelInputs]) -> Agent:
    """Return the online network of a learner with its type."""
    online = learner.online
    assert isinstance(online, Agent)
    return online


def start_state(network: str) -> LearnerState:
    """Return a learner after some steps with random gradients.

    The norm of the gradients is below the limit, so the result does not depend on the order in
    which threads add numbers.
    """
    learner: Learner[ModelInputs] = Learner(
        Agent(example_model(network_config(network))), population().learner
    )
    with torch.no_grad():
        for parameter in learner.target.parameters():
            parameter.mul_(0.9)
    generator = torch.Generator().manual_seed(0)
    for _ in range(STEPS):
        step = learner.apply_gradients(
            {
                name: 1e-3 * torch.randn(parameter.shape, generator=generator)
                for name, parameter in learner.online.named_parameters()
            }
        )
        assert step.gradient_norm < population().learner.gradient_limit
    return learner.capture()


def fresh_learner(state: LearnerState, network: str, device: torch.device) -> Learner[ModelInputs]:
    """Return a new learner in this state."""
    agent = Agent(example_model(network_config(network))).to(device)
    learner: Learner[ModelInputs] = Learner(agent, population().learner)
    learner.restore(state)
    return learner


def reset(learner: Learner[ModelInputs], state: LearnerState) -> None:
    """Put a learner that was used back into this state."""
    learner._discard()
    for network, saved in ((learner.online, state.online), (learner.target, state.target)):
        restore_network(network, check_network(network, saved, "a network"), saved)
    restore_optimizer(learner.optimizer, state.optimizer)
    learner.updates = state.updates


PROJECTIONS = 32
"""Numbers of a sketch for each part, one for each bit of a random integer."""


def state_sketch(state: LearnerState) -> dict[str, list[float]]:
    """Return a few numbers that change little if the state changes little, unlike a hash.

    Processors round random normal numbers and square roots differently in the last bit, so the
    same recipe has another ``state_digest`` elsewhere. Each part, such as all weights of the
    online network, is multiplied by 32 vectors of random signs. The root of the mean square of
    these products is about the norm of the part, and that of the differences between two sketches
    is about the norm of the difference between two states.
    """
    found: dict[str, Any] = {}
    for name, tensor in state.tensors():
        values = tensor.detach().cpu().double().flatten().numpy()
        seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
        # `random_raw` is the same everywhere. Its upper half is not needed.
        bits = np.random.PCG64(seed).random_raw(len(values))
        part = found.setdefault(name.partition("/")[0], np.zeros(PROJECTIONS))
        whole = values.sum()
        for number in range(PROJECTIONS):
            part[number] += (
                2 * values[(bits >> np.uint64(number)) & np.uint64(1) == 1].sum() - whole
            )
    return {name: part.tolist() for name, part in found.items()}


def sketch_difference(
    one: Mapping[str, Sequence[float]], two: Mapping[str, Sequence[float]]
) -> float:
    """Return the largest estimated difference of a part, relative to its norm."""
    if one.keys() != two.keys():
        return math.inf
    worst = 0.0
    for name, part in one.items():
        if len(part) != len(two[name]):
            return math.inf
        size = math.hypot(*part)
        distance = math.dist(part, two[name])
        if distance:
            worst = max(worst, distance / size if size else math.inf)
    return worst


def state_digest(state: LearnerState) -> str:
    """Return a hash of everything that later updates depend on."""
    found = hashlib.sha256()
    plain = [state.updates, dict(state.optimizer.options), state.optimizer.names]
    plain += [dict(state.online.derived), dict(state.target.derived)]
    found.update(json.dumps(plain, sort_keys=True).encode())
    for name, tensor in state.tensors():
        found.update(f"{name} {tensor_hash(tensor)}".encode())
    return found.hexdigest()
