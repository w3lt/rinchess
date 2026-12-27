"""Measure and project the snapshots of a long run of the pilot, whose history is sparse.

``checkpoint_bench.py --replay pilot`` fills a memory by playing about ten generations. Its million
rows belong to few games. In a long run, the same rows are spread over many more games, and each of
them is stored completely, so snapshots grow for hundreds of generations although no row is added.

Nobody can play a thousand generations here. So a few real generations of random games are played,
and later generations repeat them with names of their own. For each agent, the historical rows are a
uniform sample of all rows that left its queue, which is exactly the law of the reservoir. The
largest state is then packed, read, and restored by the usual code, which checks all counts and
plays all games again. The sizes at other boundaries are counted without packing them.

Games of trained agents can have other lengths. The last table shows what that can change at most.

``--profile pilot8`` does this for eight instances, with their real pairs and quotas. All rows of
1,000 generations and the objects around them need about twice the memory of four agents, so
``--measured`` can pack a smaller boundary. All sizes of ``replay.bin`` are counted in the same way,
which is compared with the packed one.
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from bench import resident, table
from numpy.typing import NDArray
from rinchess_rl import _native
from rinchess_rl.checkpoint.arrays import chunks, contents, parse
from rinchess_rl.checkpoint.retention import HISTORICAL, MILESTONE, RECOVERY
from rinchess_rl.population import PopulationConfig, pilot8_config
from rinchess_rl.population.state import games_per_generation, origin_of
from rinchess_rl.replay import Episode, Planner, ReplayMemory, Source, pair_games
from rinchess_rl.replay.identity import advances, stream
from rinchess_rl.replay.state import Membership, MemoryState, Origin, check_state
from rinchess_rl.replay.storage import (
    GAME_BYTES,
    ROW_BYTES,
    START_BYTES,
    game_bytes_at_most,
    pack,
    same_state,
    unpack,
)
from rinchess_rl.replay.tiers import Tier

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from replay_games import Driver

MIB = 2**20


@dataclass(frozen=True)
class Profile:
    """One experiment, and what its snapshots contain besides the memories, in bytes."""

    config: PopulationConfig
    fixed: float
    """Networks, moments, and documents of a snapshot, by ``checkpoint_bench.py``."""
    exports: float
    """One set, by the same measurement."""
    report: int
    """A report of the pilot with its probes, and its commit."""


PROFILES = {
    "pilot": Profile(PopulationConfig(run="pilot", seed=0), 43.9 * MIB, 11.3 * MIB, 70_000),
    "pilot8": Profile(pilot8_config(seed=0), 87.8 * MIB, 22.6 * MIB, 330_000),
}


@dataclass(frozen=True)
class Pool:
    """Real generations, which are repeated."""

    config: PopulationConfig
    games: list[list[Episode]]
    """By generation, in the order of their serial numbers."""

    @classmethod
    def play(cls, config: PopulationConfig, generations: int) -> "Pool":
        """Play random games from planned starts. Only the first ones have no parents."""
        memory = ReplayMemory(
            config.run,
            tuple(config.variants),
            config.rules,
            seed=config.seed,
            config=config.replay,
        )
        planner = Planner(config.run, config.rules, seed=config.seed, config=config.starts)
        found = []
        for generation in range(generations):
            view = memory.freeze(generation)
            starts = [
                one
                for pair in memory.pairs
                for one in planner.plan(
                    pair, generation, view, quotas=config.quotas(pair, generation)
                )
            ]
            view.release()
            played = Driver(config.seed).play(pair_games(starts), config.rules, slots=240)
            memory.commit(generation, played)
            found.append(sorted(played, key=lambda one: one.id))
        return cls(config, found)

    def at(self, serial: int) -> Episode:
        """Return the game that is repeated for a serial number."""
        generation, place = divmod(serial, games_per_generation(self.config))
        return self.games[generation % len(self.games)][place]

    def copies(self, serials: NDArray[np.int64]) -> dict[int, Episode]:
        """Return games with names and memory of their own. Both legs share a start."""
        found, starts = {}, {}
        for serial in serials.tolist():
            one = self.at(serial)
            generation = serial // games_per_generation(self.config)
            key = generation, one.start.pair, one.start.ordinal
            if key not in starts:
                moves = bytes(bytearray(one.start.moves))
                lineage = one.start.lineage
                if lineage is not None:  # All real generations are repeated together.
                    parent = lineage.parent
                    shift = generation - one.start.generation
                    parent = replace(parent, generation=parent.generation + shift)
                    lineage = replace(lineage, parent=parent)
                starts[key] = replace(
                    one.start, generation=generation, moves=moves, lineage=lineage
                )
            found[serial] = Episode(starts[key], one.leg, bytes(bytearray(one.actions)), one.end)
        return found


@dataclass(frozen=True)
class Rows:
    """The rows of one agent at a boundary."""

    recent: tuple[NDArray[np.int64], NDArray[np.uint16]]
    historical: tuple[NDArray[np.int64], NDArray[np.uint16]]
    insertions: int
    inserted: Counter[Source]


def sample(pool: Pool, agent: str, completed: int, random: np.random.Generator) -> Rows:
    """Return the recent rows, and a uniform sample of all older ones."""
    each = games_per_generation(pool.config)
    period = [game for generation in pool.games for game in generation]
    is_own = np.array([agent in game.start.pair for game in period])
    lengths = np.array([game.plies for game in period])
    serials = np.arange(completed * each, dtype=np.int64)
    serials = serials[is_own[serials % len(period)]]
    plies = lengths[serials % len(period)]
    ends = np.cumsum(plies)

    def rows(places: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.uint16]]:
        games = np.searchsorted(ends, places, side="right")
        return serials[games], (places - ends[games] + plies[games]).astype(np.uint16)

    total = int(ends[-1])
    evicted = max(0, total - pool.config.replay.recent_capacity)
    kept = min(evicted, pool.config.replay.historical_capacity)
    inserted: Counter[Source] = Counter()
    for serial, count in zip(serials.tolist(), plies.tolist(), strict=True):
        inserted[period[serial % len(period)].start.realized] += count
    return Rows(
        rows(np.arange(evicted, total)),
        rows(random.choice(evicted, kept, replace=False)),
        total,
        inserted,
    )


def retained(rows: dict[str, Rows]) -> NDArray[np.int64]:
    """Return the serial numbers of all games that any tier needs."""
    return np.unique(
        np.concatenate([part[0] for one in rows.values() for part in (one.recent, one.historical)])
    )


def counted(pool: Pool, rows: dict[str, Rows], serials: NDArray[np.int64]) -> int:
    """Return the size of ``replay.bin`` without making it."""
    each = games_per_generation(pool.config)
    slots = sum(len(part[0]) for one in rows.values() for part in (one.recent, one.historical))
    starts = np.unique(serials // 2)  # The two legs of a start follow each other.
    actions = np.array([len(game.actions) for generation in pool.games for game in generation])
    moves = np.array([len(one.start.moves) for generation in pool.games for one in generation[::2]])
    size = ROW_BYTES * slots + GAME_BYTES * len(serials) + START_BYTES * len(starts)
    size += int(actions[serials % (each * len(pool.games))].sum())
    return size + int(moves[starts % (each // 2 * len(pool.games))].sum())


def state_of(pool: Pool, rows: dict[str, Rows], completed: int) -> MemoryState:
    """Return a state that a memory accepts."""
    games = pool.copies(retained(rows))
    members, capacity = {}, pool.config.replay.historical_capacity
    for agent, one in rows.items():
        kept, evictions = len(one.historical[0]), one.insertions - len(one.recent[0])
        random = stream(pool.config.seed, "reservoir", agent)
        # Each row after the first ones needs one random number. One number moves the state by 1.
        odd = _native.Rng.from_state(0)
        odd.unit()
        first, choices = random.state, evictions - kept
        state = (first + choices * odd.state) % 2**64
        assert advances(first, state) == choices
        expected = capacity * (np.log(evictions) - np.log(capacity)) if choices else 0
        replaced = min(choices, int(expected))
        members[agent] = Membership(
            recent=Tier(*one.recent, games),
            historical=Tier(*one.historical, games),
            reservoir=state,
            insertions=one.insertions,
            evictions=evictions,
            replacements=replaced,
            discards=choices - replaced,
            inserted=dict(one.inserted),
        )
    draws = {agent: stream(pool.config.seed, "draws", agent).state for agent in rows}
    serial = completed * games_per_generation(pool.config)
    return MemoryState(completed - 1, serial, members, draws, {agent: {} for agent in rows})


def timed[Result](
    found: dict[str, list[float]], name: str, function: Callable[[], Result]
) -> Result:
    """Measure one call in seconds."""
    begin = time.perf_counter()
    result = function()
    found.setdefault(name, []).append(time.perf_counter() - begin)
    return result


def unpacked(document: Any, rows: Any, data: bytes, origin: Origin) -> MemoryState:
    """Return the state in a file."""
    return unpack(document, parse(rows, data, "replay"), origin)


def measure(pool: Pool, rows: dict[str, Rows], completed: int, repeats: int) -> dict[str, Any]:
    """Pack, read, and restore a complete memory by the usual code."""
    origin = origin_of(pool.config)
    state = state_of(pool, rows, completed)
    times: dict[str, list[float]] = {}
    for _ in range(repeats):
        document, arrays = timed(times, "pack", partial(pack, state, origin))
        data = timed(times, "bytes", partial(b"".join, chunks(arrays)))
        table_of = contents(arrays)
        again = timed(
            times,
            "read and build all objects",
            partial(unpacked, document, table_of, data, origin),
        )
        wrong = timed(times, "compare with the memory", partial(same_state, state, again))
        assert wrong == []
        memory = ReplayMemory(
            origin.run, origin.agents, origin.rules, seed=origin.seed, config=origin.config
        )
        timed(times, "check rows and counts", partial(check_state, again, origin))
        timed(times, "the same, and play all games again", partial(memory.restore, again))
    assert len(data) == counted(pool, rows, retained(rows)) + 2 * 8, "the counting is wrong"
    cells = [
        [name, f"{statistics.median(one):.2f}", f"{max(one):.2f}", str(len(one))]
        for name, one in times.items()
    ]
    table(f"The memory at C = {completed:,}", ["part", "median s", "slowest s", "repeats"], cells)
    return {
        "completed": completed,
        "games": len(state.games()),
        "bytes": len(data),
        "document_bytes": len(json.dumps(document)),
        "seconds": times,
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--profile", choices=PROFILES, default="pilot", help="four agents, or eight"
    )
    parser.add_argument("--completed", type=int, default=1000, help="generations of the run")
    parser.add_argument(
        "--measured", type=int, help="pack this boundary instead of the last one, with less memory"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    if options.completed < MILESTONE or options.repeats < 1:
        parser.error(f"there must be {MILESTONE} generations and one repeat")
    measured = options.completed if options.measured is None else options.measured
    if not 10 <= measured <= options.completed:
        parser.error("--measured must be from 10 to --completed")
    profile = PROFILES[options.profile]
    config, fixed = profile.config, profile.fixed
    names = list(config.variants)
    if options.profile == "pilot8":
        gibibytes = 1 + 4 * min(1.0, measured / 1000)
        print(
            f"WARNING: packing the memories of eight instances after {measured:,} generations can "
            f"need about {gibibytes:.0f} GiB. This is a rough guess from four agents; use "
            "--measured with a smaller number if that is too much"
        )
    begin = time.perf_counter()
    pool = Pool.play(config, 8)
    real = [game for generation in pool.games for game in generation]
    print(
        f"{len(real)} different random games of {np.mean([one.plies for one in real]):.0f} plies "
        f"after {np.mean([len(one.start.moves) // 2 for one in real]):.0f} moves on average, "
        f"played in {time.perf_counter() - begin:.0f} s"
    )
    random = np.random.default_rng(0)
    last = options.completed
    wanted = {10, *range(MILESTONE, last + 1, MILESTONE), *range(last - RECOVERY, last + 1)}
    wanted.add(measured)
    sizes, games, cells = {}, {}, []
    for completed in sorted(wanted):
        rows = {agent: sample(pool, agent, completed, random) for agent in names}
        serials = retained(rows)
        sizes[completed], games[completed] = counted(pool, rows, serials), len(serials)
        if completed == measured:
            chosen = rows
        own = len(np.unique(rows[names[0]].historical[0]))
        if completed in (10, last) or not completed % MILESTONE:
            cells.append(
                [
                    f"{completed:,}",
                    f"{own:,}",
                    f"{len(serials):,}",
                    f"{sizes[completed] / MIB:.1f}",
                    f"{(fixed + sizes[completed]) / MIB:.1f}",
                ]
            )
    found: dict[str, Any] = {"measured": measure(pool, chosen, measured, options.repeats)}
    header = [
        "C",
        f"historical games of {names[0]}",
        "games of all",
        "replay.bin MiB",
        "snapshot MiB",
    ]
    table("Sizes, counted for a sample of each reservoir", header, cells)
    projections = []
    for completed in sorted({MILESTONE, last}):
        latest = set(range(completed - RECOVERY + 1, completed + 1))
        kept = sorted(latest | set(range(MILESTONE, completed + 1, MILESTONE)))
        # Neighbors of a smaller boundary were not sampled. They are not larger than it.
        snapshots = sum(fixed + sizes.get(one, sizes[completed]) for one in kept)
        rest = completed // HISTORICAL * profile.exports + completed * profile.report
        projections.append(
            {
                "completed": completed,
                "snapshots": len(kept),
                "kept": snapshots + rest,
                "writing": snapshots + rest + fixed + sizes[completed],
            }
        )
    table(
        "Projection of a run, without pins",
        ["C", "snapshots", "MiB kept", "MiB while writing"],
        [
            [f"{one['completed']:,}", str(one["snapshots"])]
            + [f"{one[name] / MIB:,.0f}" for name in ("kept", "writing")]
            for one in projections
        ],
    )
    slots = len(config.variants) * config.replay.historical_capacity
    recent = len(config.variants) * config.replay.recent_capacity
    each = game_bytes_at_most(config.rules, config.starts)
    typical = found["measured"]["bytes"] - ROW_BYTES * (slots + recent)
    typical /= found["measured"]["games"]
    limits = [
        [name, f"{size:,.0f}", f"{(ROW_BYTES * (slots + recent) + slots * size) / MIB:,.0f}"]
        for name, size in (("as measured", typical), ("as long as the rules allow", each))
    ]
    table(
        f"If each of the {slots:,} historical rows had a game of its own",
        ["games", "bytes for each", "replay.bin MiB"],
        limits,
    )
    print(f"\npeak resident memory of the process: {resident() / MIB:,.0f} MiB")
    if options.json:
        found |= {"sizes": sizes, "games": games, "projections": projections}
        options.json.write_text(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
