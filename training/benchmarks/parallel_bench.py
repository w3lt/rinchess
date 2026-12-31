"""Measure how many updates several learners make at the same time, each in its own process.

    python benchmarks/parallel_bench.py --device mps --json parallel.json

Training updates one agent after the other. Agents only share the games that were played before, so
they could also learn at the same time. This program shows what that is worth on one machine. A
layout such as ``2g+4c`` has two processes on the GPU and four on the CPU, with one thread each.
``today`` is what training does now: one process with the usual threads. It is measured first and
last, and the difference shows how much the machine itself changed in between.

All processes compute complete updates of the pilot from the same drawn batches, and begin
together. Layouts that would need too much memory, or more cores than there are, are skipped with a
reason. Nothing is trained, and no run is read or written: all learners are thrown away.

The table also says how long all eight agents would need. Each agent stays in one process there,
as rounding differs between devices. **That is a projection**: it ignores that processes get faster
when others are done, how agents get their batches, and that a machine gets slower when it is hot.
Use ``--seconds 60`` to see some of the latter. Close other programs, and pause training.

**Do not choose a number of learners by this table alone.** On an M4 Pro, eight looked as fast as
four here, and were several times slower in whole generations. ``generation_bench.py --full
--learners`` measures those.
"""

import argparse
import math
import multiprocessing
import os
import queue
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from bench import resident, table
from generation_bench import TYPICAL_UPDATES
from model_bench import finish
from rinchess_rl.population import EIGHT_VARIANTS
from update_bench import describe_host, unsuitable, write
from update_fixtures import agent_of, fresh_learner, load, make_batches, save, start_state

# `update_fixtures` has added the examples to the path.
from device_check import available_devices  # isort: skip
from model_check import ignores_bias  # isort: skip

FORMAT, VERSION = "rinchess-parallel-bench", 1
AGENTS = len(EIGHT_VARIANTS)
NETWORK = "free"
"""The network of four of the eight agents. The others need about as long."""
BATCHES = 4
TODAY = "today"
LAYOUTS = ("2g", "3g", "4c", "6c", "8c", "1g+4c", "2g+2c", "2g+4c", "2g+6c")
PROCESS_BYTES = {"g": 700 << 20, "c": 1000 << 20}
"""What one process needs, a little more than was measured."""
MEMORY_SHARE = 2 / 3
"""The part of the memory of the machine that all processes together may need."""
START_SECONDS = 180
"""How long the slowest process may need until it can begin."""


class LayoutError(RuntimeError):
    """A process of a layout did not finish."""


@dataclass(frozen=True, slots=True)
class Layout:
    """How many learners work at the same time, and where."""

    gpu: int
    cpu: int

    def __post_init__(self) -> None:
        """Reject a layout without work, or with processes that no agent would need."""
        if not 1 <= self.gpu + self.cpu <= AGENTS:
            raise ValueError(f"a layout needs 1 to {AGENTS} processes, not {self.gpu + self.cpu}")

    @classmethod
    def parse(cls, text: str) -> "Layout":
        """Read a name such as ``2g``, ``4c``, or ``2g+4c``."""
        found = re.fullmatch(r"(?:(\d+)g)?(?:(?:^|(?<=g)\+)(\d+)c)?", text)
        if not text or found is None:
            raise ValueError(f"a layout is like 2g, 4c, or 2g+4c, not {text!r}")
        return cls(int(found[1] or 0), int(found[2] or 0))

    def __str__(self) -> str:
        return "+".join(f"{n}{kind}" for n, kind in ((self.gpu, "g"), (self.cpu, "c")) if n)

    def problem(self, memory: int, cores: int) -> str | None:
        """Return why this machine should not try the layout, or ``None``."""
        needed = self.gpu * PROCESS_BYTES["g"] + self.cpu * PROCESS_BYTES["c"]
        if needed > MEMORY_SHARE * memory:
            return f"needs about {needed / 2**30:.1f} of {memory / 2**30:.0f} GiB of memory"
        if self.gpu + self.cpu > cores:
            return f"needs {self.gpu + self.cpu} of {cores} cores"
        return None


def layout(text: str) -> Layout:
    """Read a layout from the command line."""
    try:
        return Layout.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def positive(text: str) -> float:
    """Read a positive number of seconds."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, not {text!r}")
    return value


def work(
    device: str, threads: int | None, path: Path, seconds: float, barrier: Any, results: Any
) -> None:
    """Make updates in a new process until the time is over, and send what happened."""
    try:
        if threads is not None:
            torch.set_num_threads(threads)
        batches = load(path)
        learner = fresh_learner(start_state(NETWORK), NETWORK, torch.device(device))
        agent = agent_of(learner)
        for batch in batches:  # The first pass of each shape prepares the device.
            learner.update(batch.encode(agent))
        finish(device)
        barrier.wait(START_SECONDS)
        count, begin = 0, time.perf_counter()
        while time.perf_counter() - begin < seconds:
            learner.update(batches[count % len(batches)].encode(agent))
            count += 1
        finish(device)
        spent = time.perf_counter() - begin
        found = {"device": device, "updates": count, "seconds": spent, "peak_resident": resident()}
        results.put(found | {"updates_per_second": count / spent})
    except BaseException as error:
        results.put({"error": f"{type(error).__name__}: {error}"[:500]})
        raise


def run_processes(places: Sequence[tuple[str, int | None]], path: Path, seconds: float) -> Any:
    """Run one process for each device and number of threads, and return all results.

    Raises ``LayoutError`` if one of them fails or is killed. None is left behind.
    """
    context = multiprocessing.get_context("spawn")
    barrier, results = context.Barrier(len(places)), context.Queue()
    processes = [
        context.Process(target=work, args=(*place, path, seconds, barrier, results), daemon=True)
        for place in places
    ]
    found: list[dict[str, Any]] = []
    limit = time.monotonic() + START_SECONDS + 10 * seconds
    try:
        for process in processes:
            process.start()
        while len(found) < len(processes):
            try:
                one = results.get(timeout=1)
            except queue.Empty:
                # Somebody who was killed, for example without memory, sends nothing.
                if any(process.exitcode for process in processes):
                    raise LayoutError("a process was killed") from None
                if time.monotonic() > limit:
                    raise LayoutError("the processes did not finish in time") from None
                continue
            if "error" in one:
                raise LayoutError(one["error"])
            found.append(one)
        for process in processes:
            process.join(30)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(10)
    return sorted(found, key=lambda one: (one["device"], -one["updates_per_second"]))


def learning_seconds(rates: Sequence[float], updates: int, agents: int = AGENTS) -> float:
    """Return how long all agents need if each one stays in one of these processes.

    Every agent goes to the process that would be done with it first.
    """
    spent = [0.0] * len(rates)
    for _ in range(agents):
        ends = [one + updates / rate for one, rate in zip(spent, rates, strict=True)]
        first = ends.index(min(ends))
        spent[first] = ends[first]
    return max(spent)


def measured(
    name: str, places: Sequence[tuple[str, int | None]], path: Path, options: argparse.Namespace
) -> dict[str, Any]:
    """Measure one layout. A failure becomes a part of the report."""
    print(f"{name} ...", flush=True)
    try:
        found = run_processes(places, path, options.seconds)
    except LayoutError as error:
        return {"layout": name, "status": "failed", "reason": str(error)}
    rates = [one["updates_per_second"] for one in found]
    return {
        "layout": name,
        "status": "measured",
        "processes": found,
        "updates_per_second": sum(rates),
        "learning_minutes": learning_seconds(rates, options.updates) / 60,
        "peak_resident": sum(one["peak_resident"] for one in found),
    }


def report(options: argparse.Namespace) -> dict[str, Any]:
    """Measure ``today``, all layouts, and ``today`` again."""
    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        raise SystemExit(f"there is no device {options.device}")
    if device.type == "cpu" and any(one.gpu for one in options.layouts or ()):
        raise SystemExit("layouts with g need --device mps or cuda")
    layouts = options.layouts or [
        one for one in map(Layout.parse, LAYOUTS) if device.type != "cpu" or not one.gpu
    ]
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    cores = os.cpu_count() or 1
    host = describe_host(device, ignores_bias(device)) | {"memory": memory, "cores": cores}
    results = []
    with tempfile.TemporaryDirectory(prefix="rinchess-bench-") as directory:
        path = Path(directory) / "batches.npz"
        save(make_batches(BATCHES), path)
        now = [(device.type, None)]
        results.append(measured(TODAY, now, path, options))
        for one in layouts:
            if reason := one.problem(memory, cores):
                results.append({"layout": str(one), "status": "skipped", "reason": reason})
                continue
            places = [(device.type, 1)] * one.gpu + [("cpu", 1)] * one.cpu
            results.append(measured(str(one), places, path, options))
        results.append(measured(TODAY, now, path, options))
    return {
        "format": FORMAT,
        "version": VERSION,
        "host": host,
        "not_suitable": unsuitable("full", host),
        "network": NETWORK,
        "seconds": options.seconds,
        "updates_per_agent": options.updates,
        "results": results,
    }


def show(found: dict[str, Any]) -> None:
    """Print a table for people."""
    host, results = found["host"], found["results"]
    print(
        f"\n# Learners at the same time on {host['processor']} ({host['device']})\n\n"
        f"{host['cores']} cores, {host['memory'] / 2**30:.0f} GiB of memory, PyTorch "
        f"{host['torch']}, revision {host['revision'][:12]}"
        f"{' with uncommitted changes' if host['is_dirty'] else ''}, "
        f"{found['seconds']:g} s for each layout"
    )
    both = [
        one["updates_per_second"]
        for one in results
        if one["layout"] == TODAY and one["status"] == "measured"
    ]
    usual = sum(both) / len(both) if both else math.nan
    rows = []
    for one in results:
        if one["status"] != "measured":
            rows.append([one["layout"], f"{one['status']}: {one['reason']}", "", "", ""])
            continue
        rate = one["updates_per_second"]
        rows.append(
            [
                one["layout"],
                f"{rate:.2f}",
                f"{rate / usual:.2f}x" if both else "",
                f"{one['learning_minutes']:.1f}",
                f"{one['peak_resident'] / 2**20:,.0f}",
            ]
        )
    title = f"All {AGENTS} agents with {found['updates_per_agent']} updates each"
    header = ["layout", "updates/s", "of today", "learning, min (projected)", "peak MiB, all"]
    table(title, header, rows)
    if found["not_suitable"]:
        print(f"\n**Not suitable for decisions**: {'; '.join(found['not_suitable'])}.")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", required=True, choices=("mps", "cuda", "cpu"))
    parser.add_argument("--layouts", type=layout, nargs="+", help=f"instead of {' '.join(LAYOUTS)}")
    parser.add_argument("--seconds", type=positive, default=20, help="for each layout")
    parser.add_argument(
        "--updates", type=int, default=TYPICAL_UPDATES, help="of each agent, for the projection"
    )
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    if options.updates < 1:
        parser.error("--updates must be positive")
    found = report(options)
    write(found, options.json)
    show(found)
    if any(one["status"] == "failed" for one in found["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
