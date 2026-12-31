"""Scripted players and small runs for the tests of the population."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rinchess_rl import Observation, Start, VectorChessEnv
from rinchess_rl.learning.state import differences
from rinchess_rl.model import preset
from rinchess_rl.population import AGENTS, EIGHT, Exploration, Population, smoke_config
from rinchess_rl.population.collect import Collection, collect
from rinchess_rl.population.state import GenerationReport, PopulationState
from rinchess_rl.replay import (
    Episode,
    GameRules,
    PlannedGame,
    PlannedStart,
    ReplayConfig,
    StartConfig,
    from_uci,
    to_uci,
)
from rinchess_rl.replay.identity import Source
from rinchess_rl.replay.storage import same_state

RULES = GameRules(draw_policy="auto", max_plies=30, perspective="actor", history=8)
EXPLICIT = GameRules(draw_policy="explicit", max_plies=30, perspective="actor", history=8)
SHARP = Exploration(0.1, 0.3)
GREEDY = Exploration(0.0, 0.05)


EVERYTHING: dict[str, Any] = {
    "model": preset("tiny", blocks=1),
    "rules": GameRules(draw_policy="auto", max_plies=12, perspective="actor", history=8),
    "starts": StartConfig(quotas={Source.STANDARD: 1, Source.ALTERNATIVE: 1}),
    "replay": ReplayConfig(
        recent_capacity=150, historical_capacity=40, recent_probability=0.6, alpha=0.5
    ),
    "warmup": 100,
    "replay_ratio": Fraction(1, 7),
}
"""A run whose third generation has full tiers, derived starts, and a carry. Each agent inserts
144 rows in a generation, and games are drawn by the root of their rows."""


def without_times(report: GenerationReport) -> dict[str, Any]:
    """Return a report without what depends on the clock and the machine."""
    found = report.to_dict()
    for name in ("seconds", "plies_per_second_of_collection", "memory"):
        del found[name]
    for agent in found["agents"].values():
        agent.pop("seconds", None)  # Only a tournament has them.
    found.pop("learners", None)  # The times of processes, if there were any.
    return found


def different(one: PopulationState, two: PopulationState) -> list[str]:
    """Return everything in which two states differ, apart from times in the last report."""
    found = [
        name
        for name in ("config", "networks", "ancestry")
        if getattr(one, name) != getattr(two, name)
    ]
    found += [f"memory: {name}" for name in same_state(one.memory, two.memory)]
    for name in one.learners.keys() | two.learners.keys():
        found += [f"{name}: {part}" for part in differences(one.learners[name], two.learners[name])]
    boundaries = [
        (replace(b, report=None), b.report and json.dumps(without_times(b.report), sort_keys=True))
        for b in (one.boundary, two.boundary)
    ]
    return found + ["boundary"] * (boundaries[0] != boundaries[1])


class Scripted:
    """Values that depend on the position and the action only, and differ between agents."""

    def __init__(self, name: str) -> None:
        self.weight = 1.0 + (*AGENTS, *EIGHT).index(name)
        self.rows = 0

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Return the same numbers for a position in every batch. Padding is not a number."""
        self.rows += len(observation.pieces)
        board = (observation.pieces * np.arange(1, 65)).sum(axis=1)[:, None]
        action = observation.from_square * 3.0 + observation.to_square * 7.0
        action = action + observation.promotion * 11.0 + observation.action_kind
        q = np.sin(self.weight * action + board)
        return np.where(observation.legal_mask, q, np.nan)


def scripted() -> dict[str, Scripted]:
    """Return one scripted player for each agent."""
    return {name: Scripted(name) for name in AGENTS}


def play(
    games: Sequence[PlannedGame],
    actors: Mapping[str, Any] | None = None,
    slots: int = 64,
    inference_batch: int = 64,
    function: Any = collect,
    exploration: Exploration = SHARP,
    **changes: Any,
) -> Collection:
    """Play planned games of one kind of rules."""
    found: Collection = function(
        games,
        actors or scripted(),
        dict.fromkeys(AGENTS, exploration),
        games[0].start.rules,
        seed=0,
        slots=slots,
        inference_batch=inference_batch,
        **changes,
    )
    return found


def start(
    moves: str = "",
    ordinal: int = 0,
    rules: GameRules = RULES,
    pair: tuple[str, str] = ("alpha", "beta"),
) -> PlannedStart:
    """Return a start of a random game with these moves, or the standard one."""
    source = Source.RANDOM if moves else Source.STANDARD
    return PlannedStart(
        run="test",
        seed=0,
        generation=0,
        pair=pair,
        ordinal=ordinal,
        rules=rules,
        requested=source,
        realized=source,
        moves=from_uci(moves),
    )


def colors_of(episodes: Sequence[Episode]) -> dict[str, Counter[int]]:
    """Count who had to move, by playing the prefix in an environment and then by turns."""
    names = {name for episode in episodes for name in episode.id.pair}
    agents = AGENTS if names <= {*AGENTS} else tuple(EIGHT)
    found: dict[str, Counter[int]] = {name: Counter() for name in agents}
    for episode in episodes:
        env = VectorChessEnv(1)
        side = int(env.reset(Start(moves=to_uci(episode.start.moves))).context[0, 0])
        assert side == (len(episode.start.moves) // 2) % 2
        for ply in range(episode.plies):
            color = (side + ply) % 2
            found[(episode.id.white, episode.id.black)[color]][color] += 1
    return found


def smoke(device: str = "cpu", **changes: Any) -> Population:
    """Return a new smoke run without the diagnostics of the architectures."""
    return Population(smoke_config(**changes), device, probes=False)
