"""Measure the replay memory: planning, committing, drawing, rebuilding, and encoding.

Prints Markdown tables with the median and the 95th percentile after a warm-up, and writes the
same numbers as JSON if asked. Every device is synchronized before and after a measurement.

``--quick`` uses small memories and ends within a minute on the CPU. ``--full`` uses the
capacities of the pilot, 200,000 recent and 50,000 historical rows for each of four agents.
Games are random and played from planned starts, so no dataset is needed. All seeds are 0.
Nothing here says how fast or how well a network learns.
"""

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import weakref
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from bench import resident, table
from learner_bench import positive
from model_bench import finish, measure
from rinchess_rl import _native, pair_features
from rinchess_rl.learning import Agent, ChessTransitions, take_rows
from rinchess_rl.machine import is_virtual_mac, processor
from rinchess_rl.model import build_model, preset
from rinchess_rl.replay import (
    PILOT_RULES,
    Episode,
    ParentView,
    PlannedStart,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    StartConfig,
    describe_games,
    pair_games,
    rebuild,
    verify,
)
from rinchess_rl.replay.tiers import Tier

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from replay_games import Driver, reference_rows

AGENTS = ("agent-0", "agent-1", "agent-2", "agent-3")
RUN, SEED = "bench", 0
BATCHES = (64, 128, 256)
ALPHAS = (1.0, 0.5, 0.0)
PILOT = ReplayConfig()
QUICK = ReplayConfig(recent_capacity=40_000, historical_capacity=10_000)
SPARSE = 5_000
"""Games in the worst case of the quick mode."""
STRESS = 20
"""Generations of the stress test in the quick mode."""

type Rows = list[tuple[Episode, int]]


@dataclass(frozen=True)
class Timing:
    """Repeated measurements of one thing in milliseconds."""

    median: float
    p95: float
    repeats: int
    rows_per_second: float

    @classmethod
    def of(cls, times: Sequence[float], rows: int) -> "Timing":
        """Summarize some times in which this many rows were processed."""
        middle = statistics.median(times)
        return cls(middle, float(np.quantile(times, 0.95)), len(times), rows / middle * 1e3)

    def cells(self) -> list[str]:
        """Format the numbers for a table."""
        numbers = f"{self.median:,.3f}", f"{self.p95:,.3f}", f"{self.rows_per_second:,.0f}"
        return [*numbers, str(self.repeats)]


HEADER = ["median ms", "p95 ms", "per second", "repeats"]


class Bench:
    """Measures, prints, and remembers."""

    def __init__(self, device: str, seconds: float) -> None:
        self.device = device
        self.seconds = seconds
        self.summary: dict[str, Any] = {}

    def time(self, function: Callable[[], object], rows: int, device: str = "cpu") -> Timing:
        """Measure one function."""
        return Timing.of(measure(function, device, self.seconds), rows)

    def show(self, key: str, title: str, names: list[str], rows: dict[Any, Timing]) -> None:
        """Print a table, whose keys are the first columns."""
        cells = [
            [*map(str, name if isinstance(name, tuple) else (name,)), *timing.cells()]
            for name, timing in rows.items()
        ]
        table(title, [*names, *HEADER], cells)
        self.summary[key] = [
            dict(zip(names, name if isinstance(name, tuple) else (name,), strict=True))
            | asdict(timing)
            for name, timing in rows.items()
        ]


def fill(config: ReplayConfig, turnover: float) -> tuple[ReplayMemory, list[Episode], float]:
    """Play until every agent has inserted ``turnover`` times its recent capacity.

    Returns the memory, the games of the last generation, and the seconds for playing.
    """
    memory = ReplayMemory(RUN, AGENTS, PILOT_RULES, seed=SEED, config=config)
    played = 0.0
    while min(memory.tiers(agent).insertions for agent in AGENTS) < (
        turnover * config.recent_capacity
    ):
        generation, episodes, seconds = following(memory)
        played += seconds
        memory.commit(generation, episodes)
    return memory, episodes, played


def following(memory: ReplayMemory) -> tuple[int, list[Episode], float]:
    """Plan and play the next generation, and return the seconds for playing it."""
    generation = 0 if memory.generation is None else memory.generation + 1
    planner = Planner(RUN, PILOT_RULES, seed=SEED)
    view = memory.freeze(generation)
    starts = [one for pair in memory.pairs for one in planner.plan(pair, generation, view)]
    view.release()
    begin = time.perf_counter()
    episodes = Driver(SEED).play(pair_games(starts), PILOT_RULES, slots=240)
    return generation, episodes, time.perf_counter() - begin


def planning(bench: Bench, memory: ReplayMemory) -> None:
    """Measure starts by their source, for one pair and its real parents."""
    assert memory.generation is not None
    generation, pair, count = memory.generation + 1, memory.pairs[0], 20
    view = memory.freeze(generation)
    rows = {}
    for source in Source:
        planner = Planner(RUN, PILOT_RULES, seed=SEED, config=StartConfig(quotas={source: count}))
        found = planner.plan(pair, generation, view)
        hits = sum(start.fallback is None for start in found)
        timing = bench.time(partial(planner.plan, pair, generation, view), count)
        rows[source.value, f"{hits}/{count}"] = timing
    title = f"Planning {count} starts from {len(view.parents(pair))} possible parents"
    bench.show("planning", title, ["source", "realized"], rows)
    freeze = bench.time(lambda: memory.freeze(generation), 1)
    print(f"\n`freeze` for six pairs: {freeze.median:.3f} ms, p95 {freeze.p95:.3f} ms.")
    bench.summary["freeze"] = asdict(freeze)


def committing(bench: Bench, memory: ReplayMemory) -> None:
    """Measure the verification of a generation alone, and the whole commit."""
    generation, later, _ = following(memory)
    plies = sum(episode.plies for episode in later)
    derived = {id(one.start) for one in later if one.start.lineage is not None}
    before = memory._committed

    def commit() -> None:
        memory._committed = before  # Tiers never change, so this undoes the last commit.
        memory.commit(generation, later)

    rows = {
        "verify all games": bench.time(partial(verify, later), plies),
        f"derive {len(derived)} starts from their parents again": bench.time(
            partial(memory._verify_lineages, later), len(derived)
        ),
        "commit, with verification": bench.time(commit, plies),
    }
    memory._committed = before
    title = f"One generation: {len(later)} games, {plies:,} plies, {2 * plies:,} insertions"
    bench.show("commit", title, ["stage"], rows)


def drawing(bench: Bench, memory: ReplayMemory) -> None:
    """Measure draws of identities only."""
    rows = {}
    for alpha in ALPHAS:
        memory._config = replace(memory.config, alpha=alpha)  # Only draws depend on it.
        for batch in BATCHES:
            draw = partial(memory.draw, AGENTS[0], batch)
            rows[alpha, batch] = bench.time(draw, batch)
    memory._config = replace(memory.config, alpha=1.0)
    bench.show("draw", "Drawing identities", ["alpha", "B"], rows)


def longest(count: int) -> list[Episode]:
    """Return games with the longest histories that the planner makes.

    A capture-biased start has at most 160 moves. An alternative can follow all of them and up
    to 399 played ones, and its own game can have 400 more. Few random games get that far, so
    these are the longest of many.
    """
    pair = (AGENTS[0], AGENTS[1])

    def play(source: Source, view: ParentView) -> list[Episode]:
        config = StartConfig(quotas={source: 40 * count})
        planner = Planner(RUN, PILOT_RULES, seed=SEED, config=config)
        starts = sorted(planner.plan(pair, view.generation, view), key=lambda s: -len(s.moves))
        found = Driver(SEED).play(pair_games(starts[: 4 * count]), PILOT_RULES, slots=256)
        return sorted(found, key=lambda one: -history_plies(one))

    parents = play(Source.CAPTURES, ParentView(0, {pair: ()}))[:count]
    return play(Source.ALTERNATIVE, ParentView(1, {pair: tuple(parents)}))[:count]


def history_plies(episode: Episode) -> int:
    """Return all moves before the last action of a game, and that action."""
    return len(episode.start.moves) // 2 + episode.plies


def workloads(memory: ReplayMemory) -> dict[str, Callable[[int], Rows]]:
    """Return ways to draw rows from different games."""
    members = memory.tiers(AGENTS[0])
    dense = members.recent.games
    oldest = next(iter(dense.values()))
    generator = np.random.default_rng(SEED)

    def spread(games: Sequence[Episode], batch: int, is_last: bool = False) -> Rows:
        chosen = generator.permutation(np.resize(np.arange(len(games)), batch))
        return [
            (games[n], games[n].plies - 1 if is_last else int(generator.integers(games[n].plies)))
            for n in chosen.tolist()
        ]

    far = longest(BATCHES[0])
    history = list(members.historical.games.values())
    long = sorted(history, key=lambda one: -history_plies(one))
    return {
        "mixed, as drawn": lambda batch: list(memory.draw(AGENTS[0], batch).rows),
        "recent, one game": lambda batch: [
            (oldest, ply % oldest.plies) for ply in range(oldest.plies, oldest.plies + batch)
        ],
        "historical, all games different": lambda batch: spread(history, batch),
        "historical, last ply of the longest": lambda batch: spread(long[:batch], batch, True),
        "longest planned histories, last ply": lambda batch: spread(far, batch, True),
    }


def rebuilding(bench: Bench, memory: ReplayMemory) -> None:
    """Measure rows from different games, and compare with the reference on the same rows."""
    rows, references = {}, {}
    for name, choose in workloads(memory).items():
        for batch in BATCHES:
            chosen = choose(batch)
            games = {id(episode): episode for episode, _ in chosen}
            size = statistics.mean(
                len(one.start.moves) // 2 + max(ply for e, ply in chosen if e is one) + 1
                for one in games.values()
            )
            key = (name, batch, len(games), f"{size:.0f}")
            rows[key] = bench.time(partial(rebuild, chosen), batch)
            if batch == BATCHES[0]:
                begin = time.perf_counter()
                expected = reference_rows(chosen, PILOT_RULES)
                references[name] = (time.perf_counter() - begin) * 1e3, rows[key].median
                require_same(rebuild(chosen), expected)
    names = ["rows", "B", "games", "plies per game"]
    bench.show("rebuild", "Rebuilding rows on the CPU, H = 8, no pair features", names, rows)
    print()
    for name, (slow, fast) in references.items():
        print(
            f"- {name}, B = 64: the reference needs {slow:,.0f} ms, {slow / fast:,.0f} times more"
        )
    bench.summary["reference"] = {name: slow for name, (slow, _) in references.items()}


def require_same(one: ChessTransitions, two: ChessTransitions) -> None:
    """Fail if the fast path differs from the reference."""
    for name in ("action", "codes", "reward", "terminated", "truncated", "reason"):
        assert np.array_equal(getattr(one, name), getattr(two, name)), name
    for seen, expected in ((one.before, two.before), (one.after, two.after)):
        for name in seen.model_inputs():
            assert np.array_equal(getattr(seen, name), getattr(expected, name)), name


def encoding(bench: Bench, memory: ReplayMemory) -> None:
    """Measure what follows on the way to a device, and everything together."""
    cpu = Agent(build_model(preset("tiny"), seed=SEED))
    there = Agent(build_model(preset("tiny"), seed=SEED)).to(bench.device)
    rows = {}
    for batch in BATCHES:
        chosen = memory.materialize(memory.draw(AGENTS[0], batch))
        live = np.flatnonzero(~chosen.terminated)
        boards = np.concatenate([chosen.before.pieces, take_rows(chosen.after, live).pieces])
        ready = chosen.encode(cpu)
        inputs = [one for one in (ready.inputs, ready.next_inputs) if one is not None]
        size = sum(one.nbytes() for one in inputs)

        def whole(batch: int = batch) -> None:
            memory.materialize(memory.draw(AGENTS[0], batch)).encode(there)

        def move(inputs: Any = inputs) -> None:
            for one in inputs:
                one.to(bench.device)

        stages: dict[str, tuple[Callable[[], object], str]] = {
            "pair features alone (native)": (partial(pair_features, boards), "cpu"),
            "encode on the CPU, with pair features": (partial(chosen.encode, cpu), "cpu"),
            f"move {size / 2**20:.0f} MiB of ready inputs to {bench.device}": (move, bench.device),
            f"encode for {bench.device}, with pair features": (
                partial(chosen.encode, there),
                bench.device,
            ),
            f"draw, rebuild, and encode for {bench.device}": (whole, bench.device),
        }
        for name, (function, device) in stages.items():
            if bench.device == "cpu" and name.startswith(("move", "encode for")):
                continue  # Nothing is moved, and the rest was measured already.
            rows[name, batch] = bench.time(function, batch, device)
    title = f"From rows to inputs of `tiny` on {bench.device}, both observations"
    bench.show("encode", title, ["stage", "B"], dict(sorted(rows.items(), key=lambda r: r[0][1])))


def mebibytes(size: float) -> str:
    """Format a size."""
    return f"{size / 2**20:,.1f}"


def occupancy(bench: Bench, memory: ReplayMemory, episodes: list[Episode]) -> None:
    """Report what is retained."""
    stats = memory.stats()
    rows = [
        [
            agent,
            f"{one.recent:,}",
            f"{one.recent_episodes:,}",
            f"{one.historical:,}",
            f"{one.historical_episodes:,}",
            f"{one.evictions:,}",
        ]
        for agent, one in stats.agents.items()
    ]
    header = ["agent", "recent rows", "games", "historical rows", "games", "evictions"]
    table("Retained", header, rows)
    print(
        f"\n{stats.live_episodes:,} different games: {mebibytes(stats.payload_bytes)} MiB of moves "
        f"and actions, of which {mebibytes(stats.prefix_bytes)} MiB are before the starts. "
        f"{stats.sparse_episodes:,} games with {mebibytes(stats.sparse_bytes)} MiB are only kept "
        f"for historical rows. Indices: {mebibytes(stats.index_bytes)} MiB. Caches of rows: none. "
        f"Disk: nothing is written."
    )
    games = describe_games(episodes)
    endings = ", ".join(f"{name} {count}" for name, count in sorted(games.endings.items()))
    print(
        f"The last generation: {games.games} games, {games.plies:,} plies, from "
        f"{games.length.low} to {games.length.high}, median {games.length.median:.0f}; {endings}."
    )
    bench.summary["memory"] = asdict(stats) | {"cache_bytes": 0, "disk_bytes": 0}


def current() -> int:
    """Return the memory of this process now, in bytes, according to the system."""
    output = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], check=True, capture_output=True, text=True
    )
    return int(output.stdout) * 1024


def sparse_child(count: int) -> None:
    """Print the memory of games that a reservoir keeps for one row each.

    The games are copies of real ones with identities, starts, and moves of their own, so that
    nothing is shared.
    """
    pair = (AGENTS[0], AGENTS[1])
    planner = Planner(RUN, PILOT_RULES, seed=SEED)
    starts = planner.plan(pair, 0, ParentView(0, {pair: ()}))
    real = Driver(SEED).play(pair_games(starts), PILOT_RULES)
    gc.collect()
    before = current()

    def copy(number: int) -> Episode:
        one = real[number % len(real)]
        moves = bytes(bytearray(one.start.moves))
        start: PlannedStart = replace(one.start, ordinal=1000 + number, moves=moves)
        return Episode(start, one.leg, bytes(bytearray(one.actions)), replace(one.end))

    games = {number: copy(number) for number in range(count)}
    plies = np.array([number % games[number].plies for number in range(count)], np.uint16)
    tier = Tier(np.arange(count, dtype=np.int64), plies, games)
    payload = sum(len(one.actions) + len(one.start.moves) for one in games.values())
    gc.collect()
    added = current() - before
    chosen = [(tier.games[n], int(tier.plies[n])) for n in range(64)]
    times = measure(partial(rebuild, chosen), "cpu", 0.3)
    print(json.dumps([added, payload, tier.nbytes(), statistics.median(times)]))


def sparse(bench: Bench, count: int) -> None:
    """Measure the worst case of one historical row for each game, in a process of its own."""
    command = [sys.executable, __file__, "--sparse-child", str(count)]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    added, payload, index, median = json.loads(output)
    each = added / count
    capacity = PILOT.historical_capacity
    print(
        f"\n### Worst case of the historical tier: one row for each game\n\n"
        f"Measured: {count:,} different games add {mebibytes(added)} MiB of resident memory, "
        f"{each:,.0f} bytes for each game. {mebibytes(payload)} MiB of it are moves and actions, "
        f"{mebibytes(index)} MiB indices, the rest are objects. 64 rows take {median:.2f} ms.\n"
    )
    projection = 4 * capacity * each
    is_measured = count >= capacity
    print(
        f"Projected, not measured: four agents with {capacity:,} such rows each and no game in "
        f"common need about {mebibytes(projection)} MiB"
        f"{'' if is_measured else ', extrapolated from the smaller number above'}. The "
        f"{4 * PILOT.recent_capacity:,} recent rows add {mebibytes(4 * PILOT.recent_capacity * 10)}"
        f" MiB of indices and at least {mebibytes(2 * PILOT.recent_capacity * 5)} MiB of actions."
    )
    bench.summary["sparse"] = {
        "games": count,
        "resident_bytes": added,
        "payload_bytes": payload,
        "index_bytes": index,
        "rebuild_64_ms": median,
        "projected_bytes_four_agents": projection,
    }


def stress(bench: Bench, generations: int) -> None:
    """Cross the capacities many times and show that old games are freed."""
    config = ReplayConfig(recent_capacity=3_000, historical_capacity=100)
    memory = ReplayMemory(RUN, AGENTS, PILOT_RULES, seed=SEED, config=config)
    planner = Planner(RUN, PILOT_RULES, seed=SEED)
    living: weakref.WeakSet[Episode] = weakref.WeakSet()
    total, worst, counts, sizes = 0, 0.0, [], []
    for generation in range(generations):
        view = memory.freeze(generation)
        starts = [one for pair in memory.pairs for one in planner.plan(pair, generation, view)[:4]]
        view.release()
        episodes = Driver(SEED).play(pair_games(starts), PILOT_RULES)
        memory.commit(generation, episodes)
        total += len(episodes)
        living.update(episodes)
        del episodes
        for agent in AGENTS:
            draws = memory.draw(agent, 64)
            begin = time.perf_counter()
            memory.materialize(draws)
            if generation:  # The first call starts threads.
                worst = max(worst, (time.perf_counter() - begin) * 1e3)
            del draws
        gc.collect()
        stats = memory.stats()
        if len(living) != stats.live_episodes:
            raise SystemExit(f"{len(living)} games are alive, but {stats.live_episodes} are needed")
        counts.append(len(living))
        sizes.append(stats.payload_bytes)
    turns = min(one.insertions for one in stats.agents.values()) / config.recent_capacity
    half = generations // 2
    most, first = max(counts), max(counts[:half])
    bound = len(AGENTS) * config.historical_capacity
    print(
        f"\n### Stress: {generations} generations, {config.recent_capacity:,} recent and "
        f"{config.historical_capacity:,} historical rows\n\n"
        f"Every recent tier was replaced at least {turns:.0f} times. Of {total:,} games "
        f"{counts[-1]:,} are alive, exactly those that a tier needs. At most {most:,} were, "
        f"{first:,} in the first half. The historical rows of all agents can keep at most "
        f"{bound:,} games. At most {mebibytes(max(sizes))} MiB of moves. The slowest of "
        f"{4 * (generations - 1)} batches of 64 rows took {worst:.1f} ms."
    )
    bench.summary["stress"] = {
        "generations": generations,
        "games": total,
        "turnovers": turns,
        "alive": counts[-1],
        "most_alive": max(counts),
        "most_payload_bytes": max(sizes),
        "worst_rebuild_ms": worst,
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--quick", action="store_true", help="small memories, the default")
    size.add_argument("--full", action="store_true", help="the capacities of the pilot")
    parser.add_argument("--device", default="cpu", help="where batches are encoded to")
    parser.add_argument("--seconds", type=float, help="for each number")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    parser.add_argument("--sparse-child", type=positive, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.sparse_child:
        sparse_child(options.sparse_child)
        return
    if not _native.IS_RELEASE_BUILD:
        raise SystemExit("this is a debug build; use maturin develop --release")
    finish(options.device)
    begin = time.perf_counter()
    bench = Bench(options.device, options.seconds or (1.0 if options.full else 0.15))
    config = PILOT if options.full else QUICK
    host = {
        "processor": processor(),
        "is_virtual": is_virtual_mac(),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
        "cores": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pytorch": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "native_threads": min(4, os.cpu_count() or 1),
        "load": os.getloadavg(),
        "device": options.device,
        "mode": "full" if options.full else "quick",
        "seed": SEED,
        "batches": BATCHES,
        "rules": asdict(PILOT_RULES),
        "replay": asdict(config),
    }
    print(", ".join(f"{name} {value}" for name, value in host.items()))
    memory, episodes, played = fill(config, turnover=3.0)
    bench.summary |= {"host": host, "seconds_playing": played}
    occupancy(bench, memory, episodes)
    planning(bench, memory)
    committing(bench, memory)
    drawing(bench, memory)
    rebuilding(bench, memory)
    before_encoding = resident()
    encoding(bench, memory)
    peak = resident()
    print(
        f"\nPeak resident memory of this process, which contains PyTorch and all games of the "
        f"measurements: {mebibytes(before_encoding)} MiB before anything was encoded, and "
        f"{mebibytes(peak)} MiB afterwards. It does not show what a GPU uses, also not with "
        f"unified memory."
    )
    bench.summary["peak_resident_bytes"] = {"before_encoding": before_encoding, "all": peak}
    sparse(bench, PILOT.historical_capacity if options.full else SPARSE)
    stress(bench, 3 * STRESS if options.full else STRESS)
    seconds = time.perf_counter() - begin
    print(f"\nAll of this took {math.ceil(seconds)} s.")
    bench.summary["seconds"] = seconds
    if options.json:
        options.json.write_text(json.dumps(bench.summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
