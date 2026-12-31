"""The program ``rinchess-agent`` plays whole games like PyTorch, with networks of the real size.

It needs the program, so it only runs if the variable ``RINCHESS_AGENT`` contains its path:

    cargo build --release -p rinchess-inference --features runtime
    cd training
    RINCHESS_AGENT=../target/release/rinchess-agent uv run --locked --group onnx pytest \
        tests/test_inference_engine.py
"""

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
for package in ("onnx", "onnxscript", "onnxruntime"):
    pytest.importorskip(package, reason="needs the packages of the group onnx")
PROGRAM = os.environ.get("RINCHESS_AGENT")
if PROGRAM is None:
    pytest.skip("RINCHESS_AGENT does not name the program", allow_module_level=True)

from rinchess_rl import Start, VectorChessEnv  # noqa: E402
from rinchess_rl.inference import (  # noqa: E402
    MOVE_LIMIT,
    VALUE_LIMIT,
    About,
    TemplateCache,
    write_agent,
)
from rinchess_rl.learning.agent import Agent  # noqa: E402
from rinchess_rl.model import build_model  # noqa: E402
from rinchess_rl.population import pilot8_config  # noqa: E402

GAMES = 6
PLIES = 120
# Short lines that random games rarely contain.
LINES = (
    (None, "e2e4 a7a6 e4e5 d7d5 e5d6 e7d6 g1f3 b8c6 f1e2 c8g4 e1g1 d8d7 h2h3 e8c8"),
    (None, "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1"),
    ("n6k/1P6/8/8/8/8/6p1/K6N b - - 3 60", "g2h1n b7a8r h8g7"),
)


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> TemplateCache:
    return TemplateCache(tmp_path_factory.mktemp("templates"))


def games() -> Iterator[tuple[str | None, list[str]]]:
    """Return every position of some games, as a FEN and moves."""
    for fen, line in LINES:
        moves = line.split()
        yield from ((fen, moves[:count]) for count in range(len(moves) + 1))
    for seed in range(GAMES):
        env = VectorChessEnv(1, history=1, max_plies=PLIES)
        observation, played = env.reset(), list[str]()
        while observation.legal_mask.any():
            yield None, list(played)
            actions = env.random_actions(seed)
            played.append(env.action_names(0)[actions[0]])
            result = env.step(actions, observation.generation)
            if result.done[0]:
                break
            observation = result.observation


@pytest.mark.parametrize("name", ["alpha1", "beta1", "gamma1"])
def test_whole_games(name: str, cache: TemplateCache, tmp_path: Path) -> None:
    assert PROGRAM is not None
    config = pilot8_config(seed=0)
    variant, path = config.variants[name], tmp_path / "a.onnx"
    player = Agent(build_model(variant.configure(config.model), seed=8)).eval()
    write_agent(player, About(name, variant.name, "test", 0, 0), path, cache)
    where = list(games())
    commands = []
    for fen, moves in where:
        start = "startpos" if fen is None else f"fen {fen}"
        commands += [f"position {start} moves {' '.join(moves)}", "go"]
    text = "\n".join([*commands, "quit", ""])
    done = subprocess.run(
        [PROGRAM, path], input=text, capture_output=True, text=True, timeout=600, check=True
    )
    assert not done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 2 * len(where) > 400
    env = VectorChessEnv(1, history=8)
    for (fen, moves), said, answer in zip(where, lines[::2], lines[1::2], strict=True):
        observation = env.reset(Start(fen, " ".join(moves)))
        inputs = player.prepare(observation, perspective="actor")
        with torch.inference_mode():
            q = player(inputs)[0]
        names = env.action_names(0)
        chosen = names.index(answer.removeprefix("bestmove "))
        value = float(said.removeprefix("info string value "))
        assert abs(value - q[chosen].item()) <= VALUE_LIMIT, moves
        assert q[: len(names)].max().item() - q[chosen].item() <= MOVE_LIMIT, moves
