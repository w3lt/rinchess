"""Measure one whole generation of ``pilot8``: games, replay, updates, and writing.

    python benchmarks/generation_bench.py --quick --device cuda --json l4.json
    python benchmarks/generation_bench.py --full --evaluate --device cuda --json l4.json

**The work is fixed.** Before the first update every choice is uniform, so the 560 games of the
first generation are the same on every device, move by move, and the report has their hash. This
run has no warm-up, so the agents learn from these games at once. ``--full`` makes all updates
that belong to them, ``--quick`` a sixteenth, from which it projects the time of all.

A later generation depends on what the agents have learned, and rounding makes that different on
every device. ``--natural`` plays some of them too. Their times are reported apart, and nothing
compares them.

This is the code of a real run with real writing, but it has another name, begins in an empty
temporary directory, and is thrown away. It never reads or writes a run. Updates are timed
without synchronizing the device more than training does, so that nothing here is slower than it.

``--learners`` lets so many agents learn at the same time, as in ``checkpoint_run.py``. The parts of
the generation are always real times, so they add up. The time of one update is that in its own
process, in which the others are at work too.
"""

import argparse
import hashlib
import json
import resource
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import torch
from bench_report import describe_host, unsuitable, write
from costs import Costs
from costs import markdown as cost_lines
from rinchess_rl.checkpoint import Backups, ManagedRun, verify
from rinchess_rl.evaluation import Cadence, RunEvaluation, pilot_evaluation
from rinchess_rl.population import PopulationConfig, pilot8_config
from rinchess_rl.population.telemetry import device_peaks
from rinchess_rl.precision import query_gpu, require_full_precision
from update_bench import empty_cache
from update_fixtures import state_digest, state_sketch

# `update_fixtures` has added the examples to the path.
from device_check import available_devices  # isort: skip
from model_check import ignores_bias  # isort: skip

FORMAT, VERSION = "rinchess-generation-bench", 1
QUICK_RATIO = Fraction(1, 16)
"""How often a row is used by ``--quick``. Training uses each about once."""
TYPICAL_UPDATES = 596
"""Updates of each agent in a usual generation: 4,769 in eight generations of an earlier run. The
random games of a first generation have another length, so times are also projected to this."""
COLLECTION = (
    "planning",
    "snapshots",
    "inference",
    "sampling",
    "environment",
    "verification and commit",
)
REPLAY, LEARNING = "replay to ready inputs", "learning"

now = time.perf_counter


def configuration(ratio: Fraction | int = 1) -> PopulationConfig:
    """Return ``pilot8`` without a warm-up, under a name that no real run has."""
    return pilot8_config(run="bench", seed=0, label="bench", warmup=0, replay_ratio=Fraction(ratio))


class Watch:
    """Asks the driver every second what the GPU does."""

    def __init__(self, device: torch.device, every: float = 1.0) -> None:
        """Ask nothing if the device is no NVIDIA GPU."""
        self.used: list[float] = []
        self._is_needed = device.type == "cuda"
        self._every = every
        self._end = threading.Event()

    def _look(self) -> None:
        while not self._end.wait(self._every):
            answer = query_gpu("utilization.gpu")
            if answer is not None and answer.isdecimal():
                self.used.append(float(answer))

    @contextmanager
    def running(self) -> Iterator[None]:
        """Look until the block ends."""
        thread = threading.Thread(target=self._look, daemon=True)
        if self._is_needed:
            thread.start()
        try:
            yield
        finally:
            self._end.set()
            if self._is_needed:
                thread.join()

    def summary(self) -> dict[str, Any] | None:
        """Return the mean share of time in which the GPU computed anything, in percent."""
        if not self.used:
            return None
        return {"mean_percent": statistics.fmean(self.used), "samples": len(self.used)}


def time_updates(run: ManagedRun) -> list[float]:
    """Let the learners write the time of each update in milliseconds into the result.

    An update waits for its last check of the device, so only the target network can still be
    computed when it returns, and the next batch waits for that. Updates in other processes are
    not seen here, see ``Population.update_times``.
    """
    found: list[float] = []

    def timed(update: Any) -> Any:
        def measured(batch: Any) -> Any:
            begin = now()
            report = update(batch)
            found.append((now() - begin) * 1e3)
            return report

        return measured

    for name in run.config.variants:
        learner: Any = run.population.learner(name)
        learner.update = timed(learner.update)
    return found


def games_digest(run: ManagedRun) -> str:
    """Return a hash of all games that the agents remember, with every move."""
    found = hashlib.sha256()
    for game in sorted(run.population.capture().memory.games().values(), key=lambda one: one.id):
        found.update(f"{game.id} {game.end} ".encode())
        found.update(game.start.moves + b"/" + game.actions)
    return found.hexdigest()


def initial_state(run: ManagedRun) -> dict[str, Any]:
    """Return hashes and sketches of all learners, see ``state_sketch``."""
    states = run.population.capture().learners
    hashes = {name: state_digest(one) for name, one in states.items()}
    whole = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    sketch = {
        f"{name}/{part}": numbers
        for name, one in states.items()
        for part, numbers in state_sketch(one).items()
    }
    return {"state_digest": whole, "state_sketch": sketch}


def describe_updates(times: Sequence[float]) -> dict[str, float] | None:
    """Return the median and the tail, and the first update alone, which prepares the device."""
    if not times:
        return None
    middle, high, higher = np.quantile(times, (0.5, 0.95, 0.99)).tolist()
    return {
        "count": len(times),
        "first_ms": times[0],
        "median_ms": middle,
        "p95_ms": high,
        "p99_ms": higher,
        "largest_ms": max(times),
        "mean_ms": statistics.fmean(times),
    }


def all_device_peaks(
    device: torch.device, learners: Mapping[str, Any] | None
) -> dict[str, int | None]:
    """Return the largest memory on the device, with that of processes that learned.

    A process only knows its own. Not all of them reach their peak at the same time, so with
    several this is the most that it can be.
    """
    others = [one["memory"] for one in learners["processes"]] if learners else []
    return {
        name: None if own is None else own + sum(one[name] for one in others)
        for name, own in device_peaks(device).items()
    }


def generation(run: ManagedRun, times: list[float], device: torch.device) -> dict[str, Any]:
    """Run and publish one generation, and return what it did and how long that took."""
    times.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    watch, begin = Watch(device), now()
    with watch.running():
        done = run.run_generation()
        whole = now() - begin
    found = done.report.to_dict()
    seconds, games, budget = found["seconds"], found["games"], found["budget"]
    if budget["completed_steps_per_learner"] != budget["scheduled_steps_per_learner"]:
        raise RuntimeError("not all updates were made")
    updates = budget["completed_steps_per_learner"] * len(found["agents"])
    times.extend(chain.from_iterable(run.population.update_times.values()))
    if len(times) != updates:
        raise RuntimeError(f"{len(times)} of {updates} updates were timed")
    parts = {
        "collection": sum(seconds.get(name, 0.0) for name in COLLECTION),
        "replay": seconds.get(REPLAY, 0.0),
        "learning": seconds.get(LEARNING, 0.0),
        "probes": seconds.get("probes", 0.0),
        "publishing": whole - seconds["all"],
    }
    parts["everything else"] = whole - sum(parts.values())
    losses = [one["learning"].get("loss") for one in found["agents"].values()]
    return {
        "number": found["generation"],
        "games": games["games"],
        "plies": games["plies"],
        "endings": games["endings"],
        "insertions": budget["all_new_insertions"],
        "updates_per_agent": budget["completed_steps_per_learner"],
        "updates": updates,
        "updates_per_second": updates / (parts["replay"] + parts["learning"]) if updates else None,
        "seconds": {"all": whole, **parts},
        "phases": seconds,
        "processes": found.get("learners"),
        "plies_per_second": games["plies"] / parts["collection"],
        "games_per_second": games["games"] / parts["collection"],
        "update": describe_updates(times),
        "median_losses": [one and one["p50"] for one in losses],
        **all_device_peaks(device, found.get("learners")),
        "gpu_utilization": watch.summary(),
    }


def project(found: Mapping[str, Any], updates: int, plies: float) -> dict[str, Any]:
    """Return the time of a generation with other numbers of updates and plies."""
    seconds = found["seconds"]
    if not found["updates"]:
        raise RuntimeError("there was no update to measure")
    learning = (seconds["replay"] + seconds["learning"]) / found["updates"] * updates
    playing = seconds["collection"] / found["plies"] * plies
    rest = seconds["probes"] + seconds["publishing"] + seconds["everything else"]
    whole = playing + learning + rest
    return {
        "updates": updates,
        "plies": round(plies),
        "minutes": whole / 60,
        "collection_seconds": playing,
        "learning_seconds": learning,
        "other_seconds": rest,
    }


def measure_evaluation(run: ManagedRun) -> dict[str, Any] | None:
    """Play the league that the evaluation defines for this boundary."""
    if run.evaluation is None:
        return None
    pending, begin = len(run.control.pending), now()
    done = run.evaluate()
    seconds = now() - begin
    if done.played != pending or done.pending:
        raise RuntimeError("the evaluation was not complete")
    return {"pairs": pending, "seconds": seconds, "seconds_per_pair": seconds / pending}


def measure_backup(run: ManagedRun, place: Path) -> dict[str, Any]:
    """Write a backup into a new directory, read it again, and remove it."""
    with tempfile.TemporaryDirectory(prefix="rinchess-bench-", dir=place) as directory:
        backups, begin = Backups(Path(directory)), now()
        done = backups.save(run.store)
        assert done is not None
        seconds, begin = now() - begin, now()
        problem = backups.check(done.receipt)
        if problem is not None:
            raise RuntimeError(problem)
        return {"bytes": done.bytes, "seconds": seconds, "check_seconds": now() - begin}


def measure(
    config: PopulationConfig,
    device: torch.device,
    place: Path | None = None,
    *,
    natural: int = 0,
    has_evaluation: bool = False,
    backups: Path | None = None,
    workers: int | None = None,
    learners: int = 1,
) -> dict[str, Any]:
    """Run the fixed generation, and return its work, its times, and its checks."""
    evaluation = None
    if has_evaluation:
        # A league after every generation, and no games against earlier selves.
        cadence = Cadence(league=1, history=100, major=400)
        definition = pilot_evaluation(seed=1, device=device.type, cadence=cadence)
        evaluation = RunEvaluation(definition, limit=1 + natural)
    with tempfile.TemporaryDirectory(prefix="rinchess-bench-", dir=place) as directory:
        path = Path(directory) / "run"
        with ManagedRun.create(
            path, config, device, workers=workers, evaluation=evaluation, learners=learners
        ) as run:
            start, times = initial_state(run), time_updates(run)
            fixed = generation(run, times, device)
            work = {
                "configuration": config.digest(),
                "seed": config.seed,
                "replay_ratio": str(config.replay_ratio),
                "games": fixed["games"],
                "plies": fixed["plies"],
                "updates_per_agent": fixed["updates_per_agent"],
                "games_digest": games_digest(run),
                **start,
            }
            played = measure_evaluation(run)
            saved = None if backups is None else measure_backup(run, backups)
            others = []
            for _ in range(natural):
                others.append(generation(run, times, device))
                run.evaluate() if evaluation else None
        begin = now()
        verified = verify(path)
        checks = {
            "precision": "FP32, and TF32 is off",
            "stored_run": "verified",
            "stored_games_played_again": verified.games,
            "seconds": now() - begin,
        }
    agents, usual = len(config.variants), config.batch_size * len(config.variants) / 2
    full, _ = replace(config, replay_ratio=Fraction(1)).budget.spend(0, fixed["insertions"])
    resident = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    processes = (fixed["processes"] or {"processes": []})["processes"]
    others_resident = [one["memory"]["process_peak_resident"] for one in processes]
    return {
        "learners": learners,
        "work": work,
        "fixed_generation": fixed,
        "same_games_all_updates": project(fixed, full * agents, fixed["plies"]),
        "typical_generation": project(fixed, TYPICAL_UPDATES * agents, TYPICAL_UPDATES * usual),
        "natural_generations": others,
        "evaluation": played,
        "backup": saved,
        "checks": checks,
        "process_peak_resident": resident,
        # Not all of them reach their peak at the same time, so this is the most that it can be.
        "all_processes_peak_resident": resident + sum(others_resident),
    }


def report(options: argparse.Namespace) -> dict[str, Any]:
    """Measure what was asked for. An error becomes a part of the report."""
    device = torch.device(options.device)
    found: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "mode": "quick" if options.quick else "full",
        "label": options.label,
        "status": "failed",
        "reason": None,
    }
    if device.type not in [one.type for one in available_devices()]:
        return found | {"reason": f"there is no device {options.device}"}
    try:
        require_full_precision(device)
        host = describe_host(device, ignores_bias(device))
        found["host"] = host
        # A quick run makes fewer updates, but it is no test like that of the updates alone.
        reasons = unsuitable("full", host)
        found["suitability"] = {"is_suitable": not reasons, "reasons": reasons}
        empty_cache(device)
        numbers = measure(
            configuration(QUICK_RATIO if options.quick else 1),
            device,
            options.place,
            natural=options.natural,
            has_evaluation=options.evaluate,
            backups=options.backups,
            workers=options.workers,
            learners=options.learners,
        )
    except Exception as error:
        return found | {"reason": f"{type(error).__name__}: {error}"}
    found |= {"status": "measured", **numbers}
    if options.units_per_hour is not None:
        costs = Costs(
            minutes=numbers["typical_generation"]["minutes"],
            units_per_hour=options.units_per_hour,
            evaluation_seconds=(numbers["evaluation"] or {"seconds_per_pair": 0.0})[
                "seconds_per_pair"
            ],
        )
        found["costs"] = costs.to_dict()
    return found


def markdown(found: Mapping[str, Any]) -> str:
    """Return a report for people."""
    host = found.get("host", {})
    name = host.get("gpu") or f"{host.get('processor')} ({host.get('device')})"
    lines = [f"# One generation on {name}", ""]
    if found["status"] != "measured":
        return "\n".join([*lines, f"**FAILED**: {found['reason']}", ""])
    fixed, work = found["fixed_generation"], found["work"]
    share = "all updates" if found["mode"] == "full" else f"{work['replay_ratio']} of all updates"
    lines += [
        f"Fixed work: {fixed['games']} games with {fixed['plies']:,} plies and {share} "
        f"({fixed['updates']:,}). Revision {host['revision']}"
        f"{' with uncommitted changes' if host['is_dirty'] else ''}, PyTorch {host['torch']}, "
        f"{'driver ' + str(host['gpu_driver']) + ', ' if 'gpu_driver' in host else ''}FP32. "
        f"Agents that learned at the same time: {found['learners']}.",
        "",
        "| part | s |",
        "|---|---:|",
        *(f"| {name} | {seconds:,.1f} |" for name, seconds in fixed["seconds"].items()),
        "",
        f"- {fixed['plies_per_second']:,.0f} plies and {fixed['games_per_second']:.2f} games per "
        "second of collection",
    ]
    update = fixed["update"]
    lines += [
        f"- one update: median {update['median_ms']:.1f} ms, 95% below {update['p95_ms']:.1f} ms, "
        f"99% below {update['p99_ms']:.1f} ms, the first one {update['first_ms']:.0f} ms",
        f"- {fixed['updates_per_second']:.2f} updates per second of all agents, with their batches",
        f"- largest memory of the process: {found['process_peak_resident'] / 2**20:,.0f} MiB"
        + (
            f", and of all processes: {found['all_processes_peak_resident'] / 2**20:,.0f} MiB"
            if found["learners"] > 1
            else ""
        ),
    ]
    if fixed["device_peak_allocated"] is not None:
        several = " of all processes, at most" if found["learners"] > 1 else ""
        lines.append(
            f"- largest memory of the GPU{several}: "
            f"{fixed['device_peak_allocated'] / 2**20:,.0f} MiB in tensors, "
            f"{fixed['device_peak_reserved'] / 2**20:,.0f} MiB reserved"
        )
    if fixed["gpu_utilization"]:
        lines.append(
            f"- the GPU was busy {fixed['gpu_utilization']['mean_percent']:.0f}% of the time"
        )
    if found["evaluation"]:
        one = found["evaluation"]
        lines.append(f"- a league of {one['pairs']} pairs of games: {one['seconds']:,.0f} s")
    if found["backup"]:
        one = found["backup"]
        lines.append(
            f"- a first backup of {one['bytes'] / 2**20:,.0f} MiB: {one['seconds']:,.1f} s"
        )
    same, typical = found["same_games_all_updates"], found["typical_generation"]
    is_measured = "measured" if found["mode"] == "full" else "projected"
    lines += [
        "",
        f"The same games with all updates: {same['minutes']:.2f} min ({is_measured}).",
        f"A usual generation with {TYPICAL_UPDATES} updates of each agent: "
        f"{typical['minutes']:.2f} min (projected from the time of a ply and of an update).",
    ]
    if found["natural_generations"]:
        minutes = ", ".join(
            f"{one['seconds']['all'] / 60:.2f}" for one in found["natural_generations"]
        )
        lines.append(f"Later generations, whose games differ by device: {minutes} min.")
    if found["suitability"]["reasons"]:
        reasons = "; ".join(found["suitability"]["reasons"])
        lines += ["", f"**Not suitable for decisions**: {reasons}."]
    if "costs" in found:
        lines += ["", "## Costs", "", *cost_lines(found["costs"])]
    return "\n".join([*lines, ""])


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="all games, a sixteenth of the updates")
    mode.add_argument("--full", action="store_true", help="all games and updates")
    parser.add_argument("--device", required=True, choices=("cuda", "mps", "cpu"))
    parser.add_argument("--natural", type=int, default=0, help="so many later generations too")
    parser.add_argument("--evaluate", action="store_true", help="also play a league of evaluation")
    parser.add_argument("--backups", type=Path, help="also time a backup in this directory")
    parser.add_argument("--place", type=Path, help="a directory for the temporary run")
    parser.add_argument("--workers", type=int, help="threads that play chess")
    parser.add_argument(
        "--learners", type=int, default=1, help="agents that learn at the same time"
    )
    parser.add_argument("--units-per-hour", type=float, help="what the runtime costs, for costs")
    parser.add_argument("--label", default="", help="a name for the report")
    parser.add_argument("--json", type=Path, help="write all numbers to this file")
    parser.add_argument("--markdown", type=Path, help="write a report for people to this file")
    options = parser.parse_args()
    if options.natural < 0:
        parser.error("--natural cannot be negative")
    if not 1 <= options.learners <= len(configuration().variants):
        parser.error(f"--learners must be from 1 to {len(configuration().variants)}")
    if options.natural and options.quick:
        parser.error("--natural needs --full, because later generations need all updates")
    found = report(options)
    write(found, options.json)
    text = markdown(found)
    if options.markdown:
        options.markdown.write_text(text)
    print(text)
    if found["status"] != "measured":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
