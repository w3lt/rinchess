"""Make the agent and the games that the Rust crate ``rinchess-inference`` is tested with.

    python tests/inference_fixture.py

This has to be repeated after every change that is meant to change the values of networks or the
format of the files. ``test_inference_fixture.py`` fails until then.
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from inference_cases import agent
from rinchess_rl import Start, VectorChessEnv
from rinchess_rl.inference import About, TemplateCache, write_agent
from rinchess_rl.learning import legal_argmax
from rinchess_rl.learning.agent import Agent

DATA = Path(__file__).parents[2] / "crates/rinchess-inference/tests/data"
ABOUT = About(agent="tiny", design="free", run="fixture", completed=50, updates=7)
LINES = (
    # En passant, and both players castle.
    (None, "e2e4 a7a6 e4e5 d7d5 e5d6 e7d6 g1f3 b8c6 f1e2 c8g4 e1g1 d8d7 h2h3 e8c8 f1e1"),
    # Nobody may castle after a while, and the position occurs again.
    (None, "g1f3 g8f6 h1g1 h8g8 g1h1 g8h8 f3g1 f6g8 g1f3 g8f6"),
    ("n6k/1P6/8/8/8/8/6p1/K6N b - - 3 60", "g2h1n b7a8r h8g7"),
    ("8/8/4k3/8/8/3QK3/8/8 b - - 97 90", "e6f6 d3d4"),
)
RANDOM_GAMES = 6
PLIES = 90
EVERY = 7


def player() -> Agent:
    """Return the agent, whose weights are always the same."""
    return agent(seed=2026)


def positions() -> list[tuple[str | None, str]]:
    """Return the positions of all lines and some of random games, as a FEN and moves."""
    found: list[tuple[str | None, str]] = []
    for fen, line in LINES:
        moves = line.split()
        found += [(fen, " ".join(moves[:count])) for count in range(len(moves) + 1)]
    env = VectorChessEnv(RANDOM_GAMES, history=1)
    observation = env.reset()
    games: list[list[str]] = [[] for _ in range(RANDOM_GAMES)]
    for ply in range(PLIES):
        actions = env.random_actions(ply)
        for slot, action in enumerate(actions.tolist()):
            if action >= 0:
                games[slot].append(env.action_names(slot)[action])
        result = env.step(actions, observation.generation)
        observation = result.observation
        if ply % EVERY == 0:
            live = np.flatnonzero(observation.legal_mask.any(axis=1)).tolist()
            found += [(None, " ".join(games[slot])) for slot in live]
    return found


def expected(one: Agent) -> list[dict[str, Any]]:
    """Return what PyTorch says about every position."""
    where = positions()
    env = VectorChessEnv(len(where), history=8)
    observation = env.reset([Start(fen, moves) for fen, moves in where])
    inputs = one.prepare(observation, perspective="actor")
    with torch.inference_mode():
        q = one(inputs)
    best = legal_argmax(q, inputs.legal_mask).tolist()
    rows = []
    for slot, (fen, moves) in enumerate(where):
        names = env.action_names(slot)
        values = [float(f"{value:.7g}") for value in q[slot, : len(names)].tolist()]
        rows.append(
            {
                "fen": fen,
                "moves": moves,
                "actions": " ".join(names),
                "values": values,
                "best": names[best[slot]],
            }
        )
    return rows


def main() -> None:
    """Write both files."""
    one = player()
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        write_agent(one, ABOUT, DATA / "tiny.onnx", TemplateCache(Path(directory)))
    rows = ",\n".join(json.dumps(row) for row in expected(one))
    (DATA / "tiny.json").write_text(f"[\n{rows}\n]\n")


if __name__ == "__main__":
    main()
