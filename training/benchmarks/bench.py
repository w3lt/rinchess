"""Measure everything between the native environment and a device.

Prints Markdown tables. Each number is the median of repeated measurements after a
warm-up, with the quartiles in brackets. The native parts alone are measured by
``cargo bench -p rinchess-rl``.
"""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from functools import partial

import numpy as np
from rinchess_rl import (
    Ablation,
    Dataset,
    Observation,
    PairFeatures,
    VectorChessEnv,
    _native,
    pair_features,
)

SIZES = (1, 16, 64, 128, 256, 512, 1024)
MEMORY_SIZES = (1, 64, 256, 1024)
RULES = ("threefold-repetition", "fifty-move-rule")


def measure(function: Callable[[], object], seconds: float) -> list[float]:
    """Return times in microseconds from about ``seconds`` seconds, after a warm-up."""
    deadline = time.perf_counter() + seconds / 4
    while time.perf_counter() < deadline:
        function()
    times: list[float] = []
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline or len(times) < 10:
        begin = time.perf_counter()
        function()
        times.append((time.perf_counter() - begin) * 1e6)
    return times


def show(times: list[float]) -> str:
    """Format the median and the quartiles."""
    low, middle, high = statistics.quantiles(times, n=4)
    digits = 1 if middle < 100 else 0
    return f"{middle:,.{digits}f} [{low:,.{digits}f}, {high:,.{digits}f}]"


def table(title: str, header: list[str], rows: list[list[str]]) -> None:
    """Print a table."""
    print(f"\n### {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---:|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def mixed(slots: int, workers: int, history: int = 8) -> tuple[VectorChessEnv, Observation]:
    """Return an environment whose slots are at different points of random games."""
    env = VectorChessEnv(slots, max_plies=200, history=history, workers=workers)  # type: ignore[arg-type]
    observation = env.reset()
    for step in range(100):
        restarted = [slot for slot in range(slots) if slot % 100 == step]
        if restarted:
            observation = env.reset(slots=restarted)
        observation = advance(env, observation)[0]
    return env, observation


def advance(env: VectorChessEnv, observation: Observation) -> tuple[Observation, float]:
    """Play a random action everywhere and return the time of the step in microseconds."""
    actions = env.random_actions(1)
    begin = time.perf_counter()
    result = env.step(actions, observation.generation)
    elapsed = (time.perf_counter() - begin) * 1e6
    done = np.flatnonzero(result.done)
    return (env.reset(slots=done) if len(done) else result.observation), elapsed


def stepping(seconds: float) -> None:
    """Measure steps, observations, and features at the boundary to Python."""
    rows = []
    for slots in SIZES:
        cells = [str(slots)]
        for workers in (1, 4):
            env, observation = mixed(slots, workers)
            times: list[float] = []
            deadline = time.perf_counter() + seconds
            while time.perf_counter() < deadline or len(times) < 20:
                observation, elapsed = advance(env, observation)
                times.append(elapsed)
            times = times[len(times) // 5 :]
            cells += [show(times), f"{slots / statistics.median(times) * 1e6:,.0f}"]
        cells.append(show(measure(env.observe, seconds)))
        rows.append(cells)
    table(
        "`VectorChessEnv.step` with the observation of all slots, H = 8, in µs",
        ["B", "1 thread", "per second", "4 threads", "per second", "`observe` alone, 4 threads"],
        rows,
    )


def scalar(seconds: float) -> None:
    """Compare one game at a time, called from Python, with a batch."""
    env, observation = mixed(256, 1, history=1)
    games = [_native.Game() for _ in range(256)]

    def one_by_one() -> None:
        # What a loop needs at least: the legal moves, a move, and the rules.
        for index, game in enumerate(games):
            moves = game.legal_moves()
            game.play(moves[len(moves) // 2])
            if game.is_over() or any(map(game.can_claim, RULES)):
                games[index] = _native.Game()

    loop = measure(one_by_one, seconds)
    batch = []
    for _ in range(len(loop)):
        observation, elapsed = advance(env, observation)
        batch.append(elapsed)
    table(
        "256 games, one thread, in µs",
        ["one call per game, without arrays", "one call per batch, with arrays"],
        [[show(loop), show(batch)]],
    )


def features(seconds: float) -> None:
    """Measure the features of pairs for all ablations."""
    rows = []
    for slots in SIZES:
        _, observation = mixed(slots, 4)
        pieces = observation.pieces
        cells = [str(slots)]
        for ablation in Ablation:
            cells.append(
                show(measure(partial(pair_features, pieces, ablation, workers=4), seconds))
            )
        cells.append(show(measure(partial(pair_features, pieces, workers=1), seconds)))
        cells.append(f"{pair_features(pieces).nbytes() / 2**20:.2f}")
        rows.append(cells)
    names = [ablation.value for ablation in Ablation]
    table(
        "`pair_features`, 4 threads, in µs",
        ["B", *names, "full, 1 thread", "full, MiB"],
        rows,
    )


def transfers(seconds: float) -> None:
    """Measure the way to PyTorch and to every device."""
    import torch
    from rinchess_rl.tensors import model_inputs, pair_channels, share

    devices = ["cpu"]
    devices += ["mps"] if torch.backends.mps.is_available() else []
    devices += ["cuda"] if torch.cuda.is_available() else []

    def finish(device: str) -> None:
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()

    def share_all(observation: Observation) -> None:
        for array in observation.model_inputs().values():
            share(array)

    def inputs(observation: Observation, device: str) -> None:
        model_inputs(observation, device)
        finish(device)

    def channels(observation: Observation, pairs: PairFeatures, device: str) -> None:
        pair_channels(pairs, observation.pieces, device)
        finish(device)

    rows = []
    for slots in SIZES:
        _, observation = mixed(slots, 4)
        pairs = pair_features(observation.pieces)
        cells = [str(slots), show(measure(partial(share_all, observation), seconds))]
        for device in devices:
            cells.append(show(measure(partial(inputs, observation, device), seconds)))
            # 18 float channels of 1,024 boards need 288 MiB.
            cells.append(
                show(measure(partial(channels, observation, pairs, device), seconds))
                if slots <= 256
                else "not measured"
            )
        rows.append(cells)
    header = ["B", "`from_numpy` for 10 arrays"]
    for device in devices:
        header += [f"`model_inputs`, {device}", f"`pair_channels`, {device}"]
    table("To PyTorch, synchronized, in µs", header, rows)
    for device in {"mps", "cuda"} - set(devices):
        print(f"\nNot measured: {device}, which is not available.")


def sampling(directory: str, seconds: float) -> None:
    """Measure sampling from a dataset and starting episodes from it."""
    begin = time.perf_counter()
    dataset = Dataset(directory)
    opened = time.perf_counter() - begin
    rows = []
    for slots in SIZES:
        env = VectorChessEnv(slots, workers=4)
        indices = dataset.sample(slots, seed=0)
        rows.append(
            [
                str(slots),
                show(measure(partial(dataset.sample, slots, seed=0), seconds)),
                show(measure(partial(env.reset_from, dataset, indices), seconds)),
            ]
        )
    table(
        "Starts from a dataset, 4 threads, in µs",
        ["B", "`sample`", "`reset_from` with replay and observation"],
        rows,
    )
    size = sum(shard["bytes"] for shard in dataset.manifest["shards"])
    print(
        f"\n{len(dataset)} starts: {size:,} bytes in shards ({size / len(dataset):.1f} per start), "
        f"about {dataset.memory():,} bytes in memory, opened and verified in {opened * 1e3:.0f} ms."
    )


def resident() -> int:
    """Return the largest resident memory of this process so far in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def memory_child(slots: int) -> None:
    """Print the memory that an environment adds to a new process."""
    before = resident()
    _, observation = mixed(slots, 4)
    counts = observation.action_count
    print(json.dumps([resident() - before, observation.nbytes(), float(counts.mean())]))


def memory() -> None:
    """Measure environments of different sizes, each in its own process."""
    rows = []
    actions = 30.0
    for slots in MEMORY_SIZES:
        command = [sys.executable, __file__, "--memory-child", str(slots)]
        output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        peak, observation, actions = json.loads(output)
        rows.append(
            [str(slots), f"{peak / 2**20:.1f}", f"{observation / 2**10:,.0f}", f"{actions:.1f}"]
        )
    table(
        "Memory after 100 steps, H = 8",
        ["B", "added peak resident memory, MiB", "one observation, KiB", "mean actions"],
        rows,
    )
    estimate(actions)


def estimate(actions: float, transitions: int = 200_000) -> None:
    """Estimate a replay buffer. This is arithmetic and no measurement."""
    frame, context, action = 64, 11, 5
    index = 2 + 1 + 1 + 1 + 4  # Action number, actor, reward, end, episode start.
    state = frame + context
    legal = round(actions) * action + 2
    rows = []
    for name, size in [
        ("moves only: replay the prefix to rebuild a state", 2 + index),
        ("one board per state, shared by H frames and the next state", state + index),
        ("the same with the legal actions of each state", state + legal + index),
        (
            "independent rows with H = 8 for state and next state",
            2 * (8 * frame + context + legal) + index,
        ),
    ]:
        rows.append([name, str(size), f"{size * transitions / 2**20:,.1f}"])
    dense = 2 * 64 * 64 * 2
    rows.append(
        [
            "for comparison: attacks and between, both states",
            str(dense),
            f"{dense * transitions / 2**20:,.0f}",
        ]
    )
    table(
        f"Estimated size of {transitions:,} transitions with {actions:.1f} actions per state",
        ["layout", "bytes each", "MiB"],
        rows,
    )


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="measure sampling from this directory too")
    parser.add_argument("--seconds", type=float, default=0.2, help="for each number")
    parser.add_argument("--memory-child", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.memory_child:
        memory_child(options.memory_child)
        return
    if not _native.IS_RELEASE_BUILD:
        raise SystemExit("this is a debug build; use maturin develop --release")
    print(
        f"{platform.platform()}, {os.cpu_count()} cores, Python {platform.python_version()}, "
        f"NumPy {np.__version__}"
    )
    stepping(options.seconds)
    scalar(options.seconds)
    features(options.seconds)
    if options.dataset:
        sampling(options.dataset, options.seconds)
    try:
        import torch
    except ImportError:
        print("\nNot measured: PyTorch, which is not installed.")
    else:
        print(f"\nPyTorch {torch.__version__}")
        transfers(options.seconds)
    memory()


if __name__ == "__main__":
    main()
