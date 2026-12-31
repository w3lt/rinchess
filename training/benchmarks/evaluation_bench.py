"""Measure what an evaluation costs, and estimate that of a long run.

``--quick`` uses temporary directories and ends within about two minutes. It has two parts:

1. All 600 games of C = 100 by the rules of the pilot, with players that compute nothing. So
   everything except the networks is measured with the real number of games: planning, the
   environment, choices, the commits of 300 pairs, and the report with its PGN.
2. A small run of eight real instances with the networks of the pilot: the last league and games
   against real earlier selves, with both policies. This measures loading and inference.

The estimates put both together. How long the games of trained agents are is unknown, so they are
given for several lengths. Every device is synchronized before a measurement ends.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from bench import resident, table
from checkpoint_bench import size_of
from numpy.typing import NDArray
from rinchess_rl import Observation
from rinchess_rl.checkpoint import ManagedRun, RunStore, verify
from rinchess_rl.checkpoint.bundle import Draft
from rinchess_rl.checkpoint.control import Control
from rinchess_rl.checkpoint.rounds import fixtures_of
from rinchess_rl.checkpoint.store import new_id
from rinchess_rl.evaluation import (
    Cadence,
    Pairing,
    PairResult,
    RunEvaluation,
    Side,
    pilot_evaluation,
    plan_round,
    play_pairs,
)
from rinchess_rl.evaluation.play import Games
from rinchess_rl.evaluation.report import ReportSource, Round, build_report
from rinchess_rl.evaluation.results import check_games
from rinchess_rl.machine import is_virtual_mac, processor
from rinchess_rl.population import EIGHT, manifest, smoke8_config
from rinchess_rl.population.collect import Clock
from rinchess_rl.population.telemetry import memory_report
from rinchess_rl.replay import GameRules

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from device_check import available_devices
from model_check import ignores_bias

MIB = 2**20
IDS = tuple(sorted(EIGHT))
MAJOR, LIMIT = 100, 1_000
LENGTHS = (100, 200, 400)
"""Average plies of a game for the estimates. The last one is the most that there can be."""


class Cheap:
    """Values that depend on the position and the action, and cost almost nothing."""

    def __init__(self, weight: float) -> None:
        self.weight = weight

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Return the same numbers for a position in every batch."""
        board = (observation.pieces * np.arange(1, 65)).sum(axis=1)[:, None]
        action = observation.from_square * 3.0 + observation.to_square * 7.0
        q: NDArray[np.floating[Any]] = np.sin(
            self.weight * (action + observation.promotion * 11.0) + board
        )
        return q


def whole_round(place: Path) -> dict[str, Any]:
    """Play, publish, and report all games of a major round with cheap players."""
    definition = pilot_evaluation(seed=1, device="cpu")
    begin = time.perf_counter()
    plan = plan_round(MAJOR, IDS, definition)
    seconds = {"planning": time.perf_counter() - begin}
    everybody = sorted({one for pairing in plan for one in pairing.contestants})
    actors = {one: Cheap(1 + n / 7) for n, one in enumerate(everybody)}
    sides = {
        one: Side(one.agent, one.completed, "bench", "e", "0" * 64, "0" * 64, "bench", 0)
        for one in everybody
    }
    name = new_id("s", MAJOR)
    snapshot = Draft(name, {"id": name}, {"empty.json": [b"{}"]})
    fixtures = {one: f for f, one in fixtures_of(plan, definition.name, snapshot.id).items()}
    results: dict[Pairing, PairResult | None] = dict.fromkeys(plan)
    identity = {"run": "bench", "branch": "bench"}
    clock, checking, last = Clock(), 0.0, []
    with RunStore.create(place / "store", identity) as store:
        begin = time.perf_counter()
        control = Control().scheduled(tuple(fixtures.values()))
        store._publish(
            kind="new",
            event_id="0",
            content={},
            control=control,
            completed=MAJOR,
            snapshot=snapshot,
        )
        seconds["boundary with 300 pending pairs"] = time.perf_counter() - begin
        boundary_bytes = size_of(place / "store/commits")

        def finished(pairing: Pairing, games: Games) -> None:
            nonlocal checking
            one, two = pairing.contestants
            both = (sides[one], sides[two])
            result = PairResult(pairing, definition.name, "c", snapshot.id, both, games)
            begin = time.perf_counter()
            check_games([result], definition, workers=1)
            checking += time.perf_counter() - begin
            store.record_result(fixtures[pairing], result.to_document())
            last.append(time.perf_counter() - begin)
            results[pairing] = result

        effort = play_pairs(plan, actors, definition, finished, clock=clock)
        if store.head.control.pending or effort.finished != len(plan):
            raise SystemExit("WRONG: the round is not complete")
    seconds |= {
        "environment": clock.seconds["environment"],
        "values of cheap players": clock.seconds["inference"],
        "choice": clock.seconds["choice"],
        "check by playing again": checking,
        "events, commits, and synchronization": clock.seconds["publication"] - checking,
    }
    begin = time.perf_counter()
    with RunStore.read(place / "store") as store:
        opening = time.perf_counter() - begin
        store.stored_results(store.results())
        seconds["read the results again"] = time.perf_counter() - begin
        count = len(store.history)
    begin = time.perf_counter()
    source = ReportSource(
        is_official=True,
        run="bench",
        branch="bench",
        label="bench",
        configuration="c",
        snapshot=snapshot.id,
        agents=IDS,
        definition=definition,
        round=Round(MAJOR, results),
    )
    files = build_report(source)
    seconds["report with PGN"] = time.perf_counter() - begin
    plies = sum(len(game.moves) for one in results.values() if one for game in one.games)
    rows = [[name, f"{one:.3f}"] for name, one in seconds.items()]
    table(f"All {2 * len(plan)} games of C = {MAJOR} without networks", ["part", "s"], rows)
    events = size_of(place / "store/events")
    commits = size_of(place / "store/commits")
    pgn = sum(len(data) for name, data in files.items() if name.startswith("pgn/"))
    report = sum(map(len, files.values()))
    found = {
        "games": 2 * len(plan),
        "plies": plies,
        "steps": effort.steps,
        "seconds": seconds,
        "publication_ms": {
            "median": float(np.median(last)) * 1e3,
            "p95": float(np.quantile(last, 0.95)) * 1e3,
        },
        "bytes": {"events": events, "commits": commits, "report": report, "pgn": pgn},
        "boundary_bytes": boundary_bytes,
        "bytes_per_pending_pair": boundary_bytes / len(plan),
        "opening_ms_per_mib_of_commits": opening * 1e3 / (commits / MIB),
        "opening_ms_per_commit": opening * 1e3 / count,
        "decisions_per_second": plies
        / sum(clock.seconds[name] for name in ("environment", "choice")),
    }
    print(
        f"\n{plies:,} plies, on average {plies / (2 * len(plan)):.0f} for each game; events "
        f"{events / MIB:.2f} MiB, commits {commits / MIB:.2f} MiB, report {report / MIB:.2f} MiB, "
        f"of which {pgn / MIB:.2f} MiB are PGN"
    )
    return found


def real_run(place: Path, device: torch.device, plies: int) -> dict[str, Any]:
    """Evaluate two small generations of the real population."""
    rules = GameRules(draw_policy="auto", max_plies=plies, perspective="actor", history=8)
    definition = pilot_evaluation(
        seed=1, device=device.type, cadence=Cadence(2, 1, 4), sampled=1, rules=rules
    )
    evaluation, config = RunEvaluation(definition, 2), smoke8_config()
    rounds = []
    with ManagedRun.create(place, config, device, evaluation=evaluation, probes=False) as run:
        for _ in range(2):
            run.run_generation()
            begin = time.perf_counter()
            done = run.evaluate()
            whole = time.perf_counter() - begin
            positions = sum(one.positions for one in done.efforts)
            batches = sum(one.evaluations for one in done.efforts)
            rounds.append(
                {
                    "completed": run.completed,
                    "pairs": done.played,
                    "decisions": positions,
                    "batches": batches,
                    "seconds": {**done.seconds, "everything": whole},
                }
            )
        if not run.is_complete:
            raise SystemExit("WRONG: the run is not complete")
        memory = memory_report(device)
        archive = size_of(run.store.export(run.store.exported()[0]))
    begin = time.perf_counter()
    verified = verify(place)
    checking = time.perf_counter() - begin
    names = sorted({name for one in rounds for name in one["seconds"]})  # type: ignore[attr-defined]
    rows = [
        [name, *(f"{one['seconds'].get(name, 0):.3f}" for one in rounds)]  # type: ignore[attr-defined]
        for name in names
    ]
    rows += [[name, *(str(one[name]) for one in rounds)] for name in ("decisions", "batches")]
    titles = [f"C = {one['completed']}, {one['pairs']} pairs" for one in rounds]
    table(f"Real networks on {device}, at most {plies} plies: seconds", ["part", *titles], rows)
    decisions = sum(one["decisions"] for one in rounds)  # type: ignore[misc]
    inference = sum(one["seconds"]["inference"] for one in rounds)  # type: ignore[index]
    batches = sum(one["batches"] for one in rounds)  # type: ignore[misc]
    loads = sum(one["seconds"]["loading"] for one in rounds)  # type: ignore[index]
    print(
        f"\n{decisions / inference:,.0f} decisions/s in batches of {decisions / batches:.1f}; "
        f"one set of eight agents loads in {loads / 4:.2f} s and has {archive / MIB:.2f} MiB; "
        f"{verified.evaluated} pairs verified in {checking:.1f} s"
    )
    return {
        "plies": plies,
        "rounds": rounds,
        "decisions_per_second": decisions / inference,
        "batch": decisions / batches,
        "seconds_per_set": loads / 4,
        "archive_bytes": archive,
        "memory": memory,
        "verify_seconds": checking,
    }


def estimate(whole: dict[str, Any], real: dict[str, Any]) -> dict[str, Any]:
    """Print the time of a major round, and time and space of a run until its usual limit."""
    definition = pilot_evaluation(seed=1, device="cpu")
    cadence = definition.cadence
    counts = {n: len(plan_round(n, IDS, definition)) for n in range(1, LIMIT + 1)}
    sets = {n: len(cadence.anchors(n)) + 1 for n, pairs in counts.items() if pairs}
    fixed = sum(
        whole["seconds"][name]
        for name in ("events, commits, and synchronization", "read the results again")
    ) / (whole["games"] / 2)
    per_ply = (
        sum(
            whole["seconds"][name]
            for name in ("environment", "choice", "check by playing again", "report with PGN")
        )
        / whole["plies"]
    ) + 1 / real["decisions_per_second"]
    ply_bytes = (whole["bytes"]["events"] + whole["bytes"]["report"]) / whole["plies"]
    pending = whole["bytes_per_pending_pair"]
    found: dict[str, Any] = {"lengths": {}}
    rows = []
    for plies in LENGTHS:

        def seconds(completed: int, plies: int = plies) -> float:
            playing = counts[completed] * (fixed + 2 * plies * per_ply)
            return float(playing + sets.get(completed, 0) * real["seconds_per_set"])

        until = {n: sum(seconds(k) for k in range(1, n + 1)) for n in (MAJOR, LIMIT)}
        space = {}
        for last in (MAJOR, LIMIT):
            pairs = [counts[n] for n in range(1, last + 1)]
            commits = sum(pending * one * (one + 1) / 2 + 700 * one for one in pairs)
            exported = sum(cadence.is_exported(n) for n in range(last + 1))
            space[last] = {
                "exports": exported * real["archive_bytes"],
                "commits": commits,
                "events and reports": 2 * sum(pairs) * plies * ply_bytes,
            }
        found["lengths"][plies] = {
            "seconds_of_major_round": seconds(MAJOR),
            "seconds": until,
            "bytes": space,
        }
        rows.append(
            [
                str(plies),
                f"{seconds(10) / 60:.1f}",
                f"{seconds(MAJOR) / 60:.1f}",
                f"{until[MAJOR] / 3600:.2f}",
                f"{until[LIMIT] / 3600:.1f}",
                f"{sum(space[MAJOR].values()) / MIB:,.0f}",
                f"{sum(space[LIMIT].values()) / MIB:,.0f}",
            ]
        )
    headers = ["plies a game", "league, min", "C = 100, min", "until 100, h", "until 1000, h"]
    table(
        "Estimate for the pilot, not a measurement",
        [*headers, "MiB until 100", "MiB until 1000"],
        rows,
    )
    commits = LIMIT + sum(counts.values())
    size = found["lengths"][LENGTHS[0]]["bytes"][LIMIT]["commits"]
    opening = size / MIB * whole["opening_ms_per_mib_of_commits"] / 1e3
    found |= {"commits": commits, "opening_seconds": opening}
    print(
        f"\nassumes {real['decisions_per_second']:,.0f} decisions/s, measured in batches of "
        f"{real['batch']:.0f} (a real round has larger ones), and {ply_bytes:.0f} bytes for each "
        f"ply. The space contains exports, events, commits, and reports, but no snapshots.\n"
        f"At C = {LIMIT}, the history has {commits:,} commits with {size / MIB:,.0f} MiB, and "
        f"opening the run reads them in about {opening:.0f} s"
    )
    return found


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--plies", type=int, default=20, help="the longest game of real agents")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        raise SystemExit(f"there is no device {options.device}")
    if options.plies < 1:
        parser.error("a game needs a ply")
    has_defect = ignores_bias(device)
    place = "virtual machine" if is_virtual_mac() else "physical machine"
    print(
        f"{processor()}, {place}, PyTorch {torch.__version__}, {options.device}, "
        f"{torch.get_num_threads()} threads"
    )
    if has_defect:
        print(f"{device} ignores the bias of nn.Linear: these are times of a wrong computation")
    with tempfile.TemporaryDirectory(prefix="rinchess-evaluation-") as directory:
        summary: dict[str, Any] = {"round": whole_round(Path(directory))}
        summary["real"] = real_run(Path(directory) / "real", device, options.plies)
    summary["estimate"] = estimate(summary["round"], summary["real"])
    memory = summary["real"]["memory"]
    if device.type == "cpu":
        text = "no other device"
    else:
        text = ", ".join(
            f"{name.removeprefix('device_')} {memory[name] / MIB:,.0f} MiB"
            for name in ("device_allocated", "device_reserved")
            if memory.get(name) is not None
        )
    print(f"\npeak resident memory of the process: {resident() / MIB:,.0f} MiB; {device}: {text}")
    if options.json:
        summary["host"] = {
            "manifest": manifest(smoke8_config(), device),
            "processor": processor(),
            "has_bias_defect": has_defect,
            "peak_resident": resident(),
        }
        options.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
