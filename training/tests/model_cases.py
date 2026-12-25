"""Observations for the tests of the networks."""

from dataclasses import fields
from typing import Any

import numpy as np
from rinchess_rl import Observation, Start, VectorChessEnv

NO_EDGES: dict[str, Any] = {
    "dynamic_edges": False,
    "edge_nodes": False,
    "edge_composition": False,
    "edge_feedback": False,
}
"""Options of a network without states of pairs."""

SQUARE: dict[str, Any] = {
    "backbone": "square",
    "decoder": "direct",
    "gated_influence": False,
    **NO_EDGES,
}
"""Options of the baseline without pieces."""

KNIGHTS = "g1f3 g8f6 f3g1 f6g8"
CASTLING = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
EN_PASSANT = "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"
PROMOTION = "7k/P7/8/8/8/8/8/K7 w - - 0 1"
ENDGAME = "8/8/4k3/8/8/3QK3/8/8 b - - 0 1"
MANY_MOVES = "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 99 90"
"""A position with 218 moves, almost all of which can be declared to claim a draw."""


def ordinary(history: int = 8, moves: int = 9) -> tuple[VectorChessEnv, Observation]:
    """Return eight different boards after some random moves.

    Both players are to move somewhere. Claims are actions, and slot 7 can claim and also
    declare moves that allow a claim.
    """
    env = VectorChessEnv(8, draw_policy="explicit", history=history)  # type: ignore[arg-type]
    observation = env.reset(
        [
            Start(),
            Start(moves="e2e4"),
            Start(CASTLING),
            Start(EN_PASSANT),
            Start(PROMOTION),
            Start(ENDGAME),
            Start(),
            Start(moves=f"{KNIGHTS} {KNIGHTS}"),
        ]
    )
    for _ in range(moves):
        actions = np.full(8, -1)
        actions[6] = env.random_actions(3)[6]
        observation = env.step(actions, observation.generation).observation
    return env, observation


def with_empty_rows(history: int = 8) -> Observation:
    """Return an ordinary board, a mate, and an inactive slot."""
    env = VectorChessEnv(3, history=history)  # type: ignore[arg-type]
    mate = Start(moves="f2f3 e7e5 g2g4 d8h4")
    env.reset([Start(moves="d2d4"), mate], [0, 1], allow_terminal=True)
    return env.observe()


def change(observation: Observation, **arrays: np.ndarray) -> Observation:
    """Return a copy with some other arrays."""
    values = {field.name: getattr(observation, field.name).copy() for field in fields(observation)}
    return Observation(**(values | arrays))


def rows(observation: Observation, index: slice | list[int]) -> Observation:
    """Return some boards without their unnecessary padding of actions."""
    values = {field.name: getattr(observation, field.name)[index] for field in fields(observation)}
    width = max(1, int(values["action_count"].max()))
    for name, array in values.items():
        if array.ndim == 2 and array.shape[1] == observation.legal_mask.shape[1]:
            values[name] = array[:, :width]
    return Observation(**values)
