"""Playing all games of one generation with frozen agents.

Nothing here learns or changes a memory. Which agent chooses follows from the colors of the
game and the player who is to move now, which the environment reports: a start can end with
Black to move, so the number of new plies does not tell. The agents themselves never see it.
"""

import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from rinchess_rl import _native
from rinchess_rl._native import NO_ACTION
from rinchess_rl.env import CONTEXT_FIELDS, Observation
from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.transitions import take_rows
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.policy import (
    SAMPLER_VERSION,
    Exploration,
    action_probabilities,
    choose,
)
from rinchess_rl.replay.episodes import Episode, PlannedGame, PlannedStart
from rinchess_rl.replay.identity import GameId, GameRules, stream
from rinchess_rl.replay.recorder import Recorder
from rinchess_rl.replay.starts import requested_sources

_SIDE = CONTEXT_FIELDS.index("side_to_move")


class CollectionError(ValueError):
    """What was planned and what was played do not fit together."""


class Actor(Protocol):
    """Whoever values actions. Tests use scripted ones."""

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Return ``[B, M]`` values. Padding may contain anything."""


class NetworkActor:
    """A frozen agent. It must not be shared with a learner."""

    def __init__(self, agent: Agent, perspective: str) -> None:
        self.agent = agent
        self.perspective = perspective

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Evaluate the agent through its input policy, and return the values to the CPU."""
        with torch.inference_mode():
            inputs = self.agent.prepare(observation, perspective=self.perspective)
            found: NDArray[np.floating[Any]] = self.agent(inputs).cpu().numpy()
        return found


def play_stream(seed: int, game: GameId, agent: str) -> _native.Rng:
    """Return the random numbers of one player in one game. Each decision uses exactly one.

    Neither the name of the run nor a slot is a part of the key.
    """
    key = (game.generation, *game.pair, game.start, game.leg, agent)
    return stream(seed, "population-play", SAMPLER_VERSION, *key)


class Clock:
    """Adds up the seconds of named phases, which must not overlap."""

    def __init__(self, synchronize: Callable[[], None] = lambda: None) -> None:
        """``synchronize`` waits until the device has finished."""
        self.seconds: dict[str, float] = {}
        self._synchronize = synchronize

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Measure what happens inside, until the device has finished it."""
        begin = time.perf_counter()
        try:
            yield
            self._synchronize()
        finally:
            spent = time.perf_counter() - begin
            self.seconds[name] = self.seconds.get(name, 0.0) + spent


@dataclass(slots=True, eq=False)
class Decisions:
    """What one agent saw and chose in a generation. Only numbers, no graphs or tensors."""

    colors: Counter[int] = field(default_factory=Counter)
    """Decisions with White (0) and with Black (1)."""
    entropy: list[NDArray[np.float64]] = field(default_factory=list)
    """Of the distributions that were sampled, in nats."""
    actions: list[NDArray[np.int64]] = field(default_factory=list)
    """The number of legal actions."""
    distance: list[NDArray[np.float64]] = field(default_factory=list)
    """The total variation distance from the uniform choice, from 0 to 1."""
    legal: list[NDArray[np.float32]] = field(default_factory=list)
    """The values of all legal actions."""
    means: list[NDArray[np.float64]] = field(default_factory=list)
    """The mean legal value of each position, which is V of the dueling head."""
    sides: list[NDArray[np.int32]] = field(default_factory=list)

    def add(
        self,
        q: NDArray[np.floating[Any]],
        observation: Observation,
        probabilities: NDArray[np.float64],
    ) -> None:
        """Count the decisions for one evaluated batch."""
        legal, count = observation.legal_mask, observation.action_count
        side = observation.context[:, _SIDE].copy()
        self.colors.update(side.tolist())
        logs = np.log(probabilities, out=np.zeros_like(probabilities), where=probabilities > 0)
        self.entropy.append(-(probabilities * logs).sum(axis=1))
        uniform = legal / count[:, None]
        self.distance.append(abs(probabilities - uniform).sum(axis=1) / 2)
        self.actions.append(count.astype(np.int64))
        self.legal.append(q[legal].astype(np.float32))
        self.means.append(np.where(legal, q, 0).sum(axis=1, dtype=np.float64) / count)
        self.sides.append(side)


@dataclass(slots=True, eq=False)
class Collection:
    """All games of a generation, not verified against the plan yet, and what it took."""

    episodes: list[Episode]
    decisions: Mapping[str, Decisions]
    batches: Counter[int]
    """How many evaluations had this many rows."""
    padded_actions: int
    """Places for actions in evaluated batches that no row needed."""
    environment_steps: int
    seconds: dict[str, float] = field(default_factory=dict)
    """How long the evaluations of each agent took."""


def collect(
    games: Sequence[PlannedGame],
    actors: Mapping[str, Actor],
    explorations: Mapping[str, Exploration],
    rules: GameRules,
    *,
    seed: int,
    slots: int,
    inference_batch: int,
    workers: int | None = None,
    clock: Clock | None = None,
) -> Collection:
    """Play all games to their end, each move with one evaluation and one random number.

    ``slots`` and ``inference_batch`` only bound the memory. For values that do not depend on
    the batch, neither they nor the order of ``games`` change any choice.
    """
    clock = clock or Clock()
    waiting = list(games)[::-1]
    slots = min(slots, len(waiting))
    recorder = Recorder(rules.environment(slots, workers=workers), rules)
    playing: dict[int, PlannedGame] = {}
    randoms: dict[tuple[int, str], _native.Rng] = {}
    found = Collection([], {name: Decisions() for name in sorted(actors)}, Counter(), 0, 0)
    found.seconds |= dict.fromkeys(actors, 0.0)
    free = list(range(slots))
    while waiting or playing:
        with clock.phase("environment"):
            begun = {slot: waiting.pop() for slot in free[: len(waiting)]}
            if begun:
                observation = recorder.begin(begun)
                playing |= begun
                for slot, game in begun.items():
                    for agent in game.id.pair:
                        randoms[slot, agent] = play_stream(seed, game.id, agent)
        actions = np.full(slots, NO_ACTION)
        for agent, rows in acting_slots(playing, observation).items():
            for part in np.split(rows, range(inference_batch, len(rows), inference_batch)):
                begin = clock.seconds.get("inference", 0.0)
                with clock.phase("inference"):
                    seen = take_rows(observation, part)
                    q = actors[agent].values(seen)
                found.seconds[agent] += clock.seconds["inference"] - begin
                with clock.phase("sampling"):
                    chances = action_probabilities(
                        q, seen.legal_mask, [explorations[agent]] * len(part)
                    )
                    for slot, chance in zip(part.tolist(), chances, strict=True):
                        actions[slot] = choose(chance, randoms[slot, agent].unit())
                    found.decisions[agent].add(q, seen, chances)
                    found.batches[len(part)] += 1
                    found.padded_actions += int((~seen.legal_mask).sum())
        with clock.phase("environment"):
            result = recorder.step(actions, observation.generation)
            found.environment_steps += 1
            free = np.flatnonzero(result.done & result.stepped).tolist()
            for slot in free:
                found.episodes.append(recorder.finish(slot))
                game = playing.pop(slot)
                for agent in game.id.pair:
                    del randoms[slot, agent]
            observation = result.observation
    return found


def acting_slots(
    playing: Mapping[int, PlannedGame], observation: Observation
) -> dict[str, NDArray[np.int64]]:
    """Return the slots in which each agent has to choose now, all in ascending order."""
    found: dict[str, list[int]] = {}
    for slot in sorted(playing):
        game = playing[slot].id
        agent = game.black if observation.context[slot, _SIDE] else game.white
        found.setdefault(agent, []).append(slot)
    return {agent: np.array(found[agent], np.int64) for agent in sorted(found)}


def expected_games(games: Sequence[PlannedGame]) -> dict[GameId, PlannedGame]:
    """Return the plan by identity. Raises ``CollectionError`` if an identity occurs twice."""
    found: dict[GameId, PlannedGame] = {}
    for game in games:
        if game.id in found:
            raise CollectionError(f"{game.id} was planned twice")
        found[game.id] = game
    return found


def require_schedule(
    config: PopulationConfig, generation: int, games: Iterable[tuple[GameId, PlannedStart]]
) -> None:
    """Raise ``CollectionError`` unless these are all games that a generation needs.

    What is needed follows from the configuration only and not from the games or a plan: every
    pair, every ordinal, both legs with the same start, and what is requested for each ordinal.
    So quotas of two pairs that were exchanged are found, although all sums are right. The legs
    also decide the colors, so every agent has White as often as Black against every other one.
    """
    found: dict[GameId, PlannedStart] = {}
    for name, start in games:
        if name in found:
            raise CollectionError(f"{name} occurs twice")
        found[name] = start
    pairs, ordinals = config.pairs, range(config.starts_per_pair)
    for pair in pairs:
        quotas = config.quotas(pair, generation)
        legs = [
            [found.pop(GameId(config.run, generation, pair, n, leg), None) for n in ordinals]
            for leg in (0, 1)
        ]
        requested = tuple(start and start.requested for start in legs[0])
        if requested != requested_sources(config.seed, pair, generation, quotas):
            raise CollectionError(
                f"the plan for {pair} in generation {generation} does not have the starts {quotas}"
            )
        if legs[0] != legs[1]:
            raise CollectionError(f"{pair} does not play both games of every start")
    if found:
        names = [str(name) for name in sorted(found)[:4]]
        raise CollectionError(f"games do not belong to generation {generation}: {names}")


def require_complete(expected: Mapping[GameId, PlannedGame], episodes: Sequence[Episode]) -> None:
    """Raise ``CollectionError`` unless exactly the planned games were played.

    A replay memory accepts any legal part of a generation, so this is the only place where a
    missing game, or a missing pair of games, is noticed. The complete start is compared, with
    its moves, rules, seed, and origin, and not only the name.
    """
    counts = Counter(episode.id for episode in episodes)
    if twice := [str(name) for name, count in counts.items() if count > 1]:
        raise CollectionError(f"games occur more than once: {sorted(twice)[:4]}")
    if foreign := counts.keys() - expected.keys():
        raise CollectionError(f"games were not planned: {[str(n) for n in sorted(foreign)[:4]]}")
    if missing := expected.keys() - counts.keys():
        raise CollectionError(
            f"{len(missing)} of {len(expected)} games are missing: "
            f"{[str(name) for name in sorted(missing)[:4]]}"
        )
    for episode in episodes:
        if episode.start != expected[episode.id].start:
            raise CollectionError(f"{episode.id} did not begin with its planned start")
