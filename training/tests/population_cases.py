"""Scripted players and small runs for the tests of the population."""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from rinchess_rl import Observation, Start, VectorChessEnv
from rinchess_rl.population import AGENTS, Exploration, Population, smoke_config
from rinchess_rl.population.collect import Collection, collect
from rinchess_rl.replay import (
    Episode,
    GameRules,
    PlannedGame,
    PlannedStart,
    from_uci,
    to_uci,
)
from rinchess_rl.replay.identity import Source

RULES = GameRules(draw_policy="auto", max_plies=30, perspective="actor", history=8)
EXPLICIT = GameRules(draw_policy="explicit", max_plies=30, perspective="actor", history=8)
SHARP = Exploration(0.1, 0.3)
GREEDY = Exploration(0.0, 0.05)


class Scripted:
    """Values that depend on the position and the action only, and differ between agents."""

    def __init__(self, name: str) -> None:
        self.weight = 1.0 + AGENTS.index(name)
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
    found: dict[str, Counter[int]] = {name: Counter() for name in AGENTS}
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
