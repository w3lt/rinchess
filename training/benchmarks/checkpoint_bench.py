"""Measure how long it takes to store and restore a run, and how much space that needs.

``--quick`` uses temporary directories and ends within about two minutes: the smoke population
after real updates is published and restored several times. ``--replay`` also packs and restores
the replay memory of the pilot after it was filled with random games, which takes minutes of
playing first, or a smaller one with ``--replay small``. ``--profile smoke8`` measures eight
instances instead of four agents.

"Write" contains the synchronization of each file with the drive. Reading back comes from the
cache of the system, so it says nothing about the drive. Every device is synchronized before a
measurement ends.
"""

import argparse
import json
import statistics
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from bench import resident, table
from replay_bench import PILOT, QUICK, fill
from rinchess_rl.checkpoint import ManagedRun
from rinchess_rl.checkpoint.arrays import Arrays, chunks, contents, parse
from rinchess_rl.checkpoint.control import Control
from rinchess_rl.checkpoint.exports import draft_export
from rinchess_rl.checkpoint.randomness import capture_random, restore_random
from rinchess_rl.checkpoint.retention import HISTORICAL, MILESTONE, RECOVERY
from rinchess_rl.checkpoint.session import checked_draft
from rinchess_rl.checkpoint.snapshot import Snapshot, component_bytes, draft_snapshot, read_snapshot
from rinchess_rl.checkpoint.store import RunStore, new_id
from rinchess_rl.machine import is_virtual_mac, processor
from rinchess_rl.population import (
    Population,
    PopulationConfig,
    manifest,
    smoke8_config,
    smoke_config,
)
from rinchess_rl.replay import ReplayMemory
from rinchess_rl.replay.state import MemoryState
from rinchess_rl.replay.storage import pack, unpack

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from device_check import available_devices
from model_check import ignores_bias

MIB = 2**20
REPORT_BYTES = 70_000
"""A report of the pilot with its probes, and its commit. It was measured in phase IV-C.3."""
REPORT_BYTES_8 = 330_000
"""The same for eight instances, with the copy of the report in ``generations.jsonl``."""
PROFILES = {"smoke": smoke_config, "smoke8": smoke8_config}


class Times:
    """Repeated measurements by name, in milliseconds."""

    def __init__(self) -> None:
        self.found: dict[str, list[float]] = defaultdict(list)

    def time[Result](
        self, name: str, function: Callable[..., Result], *arguments: Any, **options: Any
    ) -> Result:
        """Measure one call."""
        begin = time.perf_counter()
        result = function(*arguments, **options)
        self.found[name].append((time.perf_counter() - begin) * 1e3)
        return result

    def show(self, title: str) -> dict[str, Any]:
        """Print a table and return its numbers."""
        rows = {
            name: {
                "median_ms": statistics.median(times),
                "p95_ms": float(np.quantile(times, 0.95)),
                "repeats": len(times),
            }
            for name, times in self.found.items()
        }
        cells = [
            [name, f"{one['median_ms']:,.1f}", f"{one['p95_ms']:,.1f}", str(one["repeats"])]
            for name, one in rows.items()
        ]
        table(title, ["part", "median ms", "p95 ms", "repeats"], cells)
        return rows


def size_of(directory: Path) -> int:
    """Return the bytes in all files of a directory."""
    return sum(one.stat().st_size for one in directory.rglob("*") if one.is_file())


PHASES = {
    "payloads written": "publish: write, hash, and synchronize",
    "payloads verified": "publish: read back and hash",
    "manifest": "publish: manifest",
    "snapshots verified": "publish: decode and compare with the memory",
    "snapshots renamed": "publish: rename",
    "head replaced": "publish: event, commit, and HEAD",
    "published": "publish: synchronize the directory of HEAD",
}
"""The steps of ``RunStore`` at which a part ends."""


def smoke(
    device: torch.device, repeats: int, place: Path, config: PopulationConfig
) -> dict[str, Any]:
    """Publish and restore a small population after real updates."""
    times, sizes, highest = Times(), {}, 0
    with ManagedRun.create(place / "run", config, device) as run:
        for _ in range(3):
            times.time("a whole generation with its publication", run.run_generation)
        population = run.population
        environment = read_snapshot(
            run.store.snapshot(run.store.head.snapshot), run.store.head.snapshot
        ).environment
        last = time.perf_counter()

        def step(name: str) -> None:
            nonlocal last, highest
            now = time.perf_counter()
            if name in PHASES:
                times.found[PHASES[name]].append((now - last) * 1e3)
            if name in PHASES or name == "begin":
                last = time.perf_counter()
            if name == "snapshots verified":
                highest = max(highest, size_of(place / "store"))

        # The same state again and again, as if it was that of later generations.
        identity = {"run": "bench", "branch": "bench"}
        with RunStore.create(place / "store", identity, step=step) as store:
            for number in range(repeats):
                state = times.time("capture, with the device", population.capture)
                randomness = times.time("random numbers", capture_random, device)
                snapshot = Snapshot(state, randomness, environment)
                times.time("pack", draft_snapshot, "s", snapshot, None)
                draft = checked_draft(new_id("s", number), snapshot, None)
                sizes = component_bytes(draft)
                times.time(
                    "publish: everything",
                    store._publish,
                    kind="generation" if number else "new",
                    event_id=str(number),
                    content={"report": {"document": "{}"}},
                    control=Control(),
                    completed=number,
                    snapshot=draft,
                )
        export = draft_export("e", population, "s", "bench", (), {}).bytes()
        head = run.store.head.snapshot
        directory = run.store.snapshot(head)
        for _ in range(repeats):
            found = times.time("restore: read and check", read_snapshot, directory, head)
            times.time(
                "restore: build, play the games again, and copy",
                Population.restored,
                found.state,
                device,
            )
            times.time(
                "restore: random numbers",
                restore_random,
                found.randomness,
                device,
            )
        counts = {
            "games": len(state.memory.games()),
            "slots": sum(len(m.recent) + len(m.historical) for m in state.memory.members.values()),
            "updates": state.boundary.updates,
        }

    def reopen() -> None:
        ManagedRun.resume(place / "run", device).close()

    for _ in range(repeats):
        times.time(
            "resume: until the next generation can begin",
            reopen,
        )
    rows = times.show(f"The {config.label} population on {device}")
    show_sizes(sizes)
    whole = sum(sizes.values())
    counts["report_bytes"] = len(population.boundary.report.document)  # type: ignore[union-attr]
    print(
        f"\n{counts['games']} games in {counts['slots']} slots, {counts['updates']} updates\n"
        f"one snapshot {whole / MIB:.2f} MiB, one set of exports {export / MIB:.2f} MiB, most in "
        f"the directory at once {highest / MIB:.2f} MiB ({min(repeats - 1, RECOVERY)} old and a "
        f"new one), "
        f"one report {counts['report_bytes']:,} bytes"
    )
    return {
        "times": rows,
        "bytes": sizes,
        "export_bytes": export,
        "highest_bytes": highest,
        **counts,
    }


def show_sizes(sizes: dict[str, int]) -> None:
    """Print the size of each file."""
    rows = [[name, f"{size:,}"] for name, size in sizes.items()]
    table("Files of a snapshot", ["file", "bytes"], [*rows, ["all", f"{sum(sizes.values()):,}"]])


def joined(arrays: Arrays) -> bytes:
    """Return the content of a file."""
    return b"".join(chunks(arrays))


def unpacked(document: Any, rows: Any, data: bytes, memory: ReplayMemory) -> MemoryState:
    """Return the state in a file."""
    return unpack(document, parse(rows, data, "replay"), memory.origin)


def replay(kind: str, repeats: int) -> dict[str, Any]:
    """Pack and restore a memory that was filled one and a half times."""
    config = PILOT if kind == "pilot" else QUICK
    begin = time.perf_counter()
    memory, _, _ = fill(config, 1.5)
    print(f"\nfilled the memory with random games in {time.perf_counter() - begin:.0f} s")
    times = Times()
    for _ in range(repeats):
        state = times.time("capture", memory.capture)
        document, arrays = times.time("pack", pack, state, memory.origin)
        data = times.time("bytes", joined, arrays)
        rows = contents(arrays)
        again = times.time(
            "unpack and check",
            unpacked,
            document,
            rows,
            data,
            memory,
        )
        other = ReplayMemory(
            memory.run, memory.agents, memory.rules, seed=memory.seed, config=memory.config
        )
        times.time("restore, and play all games again", other.restore, again)
    slots = sum(len(one.recent) + len(one.historical) for one in state.members.values())
    found = {
        "times": times.show(f"The replay memory of the {kind} case"),
        "bytes": len(data),
        "games": len(state.games()),
        "slots": slots,
        "capacity": [config.recent_capacity, config.historical_capacity],
    }
    print(
        f"\n{len(state.games()):,} games in {slots:,} slots: {len(data) / MIB:.2f} MiB, "
        f"{len(data) / slots:.1f} bytes for each slot"
    )
    return found


def estimate(
    found: dict[str, Any], memory: dict[str, Any] | None, agents: int = 4
) -> list[dict[str, Any]]:
    """Print how much a run of the pilot keeps. Its networks are as large as those here.

    The size of a full memory is that after a few generations, when many rows share a game. Later
    ones are several times as large, see ``checkpoint_sparse.py``.
    """
    parts = found["bytes"]
    slots = agents * (PILOT.recent_capacity + PILOT.historical_capacity)
    if memory is not None:
        full, source = memory["bytes"] / memory["slots"] * slots, "measured for each slot"
    else:
        full, source = parts["replay.bin"] / found["slots"] * slots, "from the few slots above"
    report = REPORT_BYTES if agents == 4 else REPORT_BYTES_8
    rest = sum(size for name, size in parts.items() if name != "replay.bin")
    snapshot = rest + full
    rows, result = [], []
    for completed in (100, 1000):
        latest = set(range(completed - RECOVERY + 1, completed + 1))
        milestones = set(range(MILESTONE, completed + 1, MILESTONE))
        kept, exports = len(latest | milestones), completed // HISTORICAL
        one = {
            "completed": completed,
            "snapshots": kept,
            "shared": len(latest & milestones),
            "exports": exports,
            "bytes": kept * snapshot + exports * found["export_bytes"] + completed * report,
        }
        result.append(one)
        rows.append(
            [
                str(completed),
                f"{kept} ({len(latest)} latest, {len(milestones)} milestones, "
                f"{one['shared']} of them both)",
                str(exports),
                f"{one['bytes'] / MIB:,.0f}",
                f"{(one['bytes'] + snapshot) / MIB:,.0f}",
            ]
        )
    table(
        "Estimate for the pilot with the memory of a short run, not a measurement",
        ["completed", "snapshots", "exports", "MiB kept", "MiB while writing"],
        rows,
    )
    print(
        f"\nassumes full memories of {slots:,} slots with {full / MIB:.1f} MiB ({source}), "
        f"{rest / MIB:.1f} MiB of everything else in a snapshot, "
        f"{found['export_bytes'] / MIB:.1f} MiB for a set of exports, {report:,} bytes for "
        "a report, and no pins. A long run needs more, see checkpoint_sparse.py"
        f"{'' if agents == 4 else ' --profile pilot8'}"
    )
    return result


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", required=True)
    parser.add_argument(
        "--profile", choices=PROFILES, default="smoke", help="four agents, or eight instances"
    )
    parser.add_argument("--replay", choices=("small", "pilot"), help="also a large memory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        raise SystemExit(f"there is no device {options.device}")
    if options.repeats < 1:
        parser.error("there must be a repeat")
    if options.replay and options.profile == "smoke8":
        parser.error("--replay has four agents; use checkpoint_sparse.py --profile pilot8")
    has_defect = ignores_bias(device)
    place = "virtual machine" if is_virtual_mac() else "physical machine"
    print(
        f"{processor()}, {place}, PyTorch {torch.__version__}, {options.device}, "
        f"{torch.get_num_threads()} threads"
    )
    if has_defect:
        print(f"{device} ignores the bias of nn.Linear: these are times of a wrong computation")
    config = PROFILES[options.profile]()
    if PopulationConfig(run="pilot", seed=0).model != config.model:
        raise SystemExit("the estimate needs networks of the same size")
    with tempfile.TemporaryDirectory(prefix="rinchess-checkpoint-") as directory:
        summary: dict[str, Any] = {"smoke": smoke(device, options.repeats, Path(directory), config)}
    if options.replay:
        summary["replay"] = replay(options.replay, options.repeats)
    summary["estimate"] = estimate(summary["smoke"], summary.get("replay"), len(config.variants))
    print(f"\npeak resident memory of the process: {resident() / MIB:,.0f} MiB")
    if options.json:
        summary["host"] = {
            "manifest": manifest(config, device),
            "processor": processor(),
            "has_bias_defect": has_defect,
            "peak_resident": resident(),
        }
        options.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
