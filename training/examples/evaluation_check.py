"""Train, evaluate, interrupt, reopen, and fork a tiny run of the real eight instances.

The protocol is that of the pilot in small: both policies, a league at C = 2 and 4, and at C = 4
games against the agents of C = 0, 1, 2, and 3. The networks are those of the pilot, and games end
after six plies, of which the first three can be drawn.

1. On the CPU, with one thread and deterministic operations: training with an evaluation that is
   interrupted in the middle must equal training without one in every bit.
2. On the CPU and on every other device: contestants come from files and are where they should be,
   the evaluation leaves the generators of the device alone, nothing is played twice after an
   interruption, lost reports are made again without playing and with the same bytes, a fork
   plays the original weights of its parent after that is gone, and an altered export is noticed.

Nothing here trains for long or measures how well anybody plays. It needs about 500 MiB on
the disk. The first part runs next to the second one, so the times are no measurements.
"""

import argparse
import json
import platform
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from itertools import count
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from checkpoint_check import size_of, state_differences
from model_check import difference, ignores_bias
from population_check import require
from rinchess_rl.checkpoint import (
    ManagedRun,
    RunStore,
    StateError,
    fork,
    use_strict_profile,
    verify,
)
from rinchess_rl.checkpoint.contestants import frozen_actor, load_contestants
from rinchess_rl.checkpoint.randomness import capture_random
from rinchess_rl.evaluation import Cadence, RunEvaluation, smoke_evaluation
from rinchess_rl.machine import is_virtual_mac
from rinchess_rl.population import manifest, smoke8_config
from rinchess_rl.replay import GameRules

LAST, PLIES = 4, 6
PAIRS = {1: 16, 2: 72, 3: 16, 4: 120}
"""Pairs of games after each generation: 2 for each of 28 matchups and each earlier self."""


def protocol(device: torch.device) -> RunEvaluation:
    """Return the protocol of this check."""
    rules = GameRules(draw_policy="auto", max_plies=PLIES, perspective="actor", history=8)
    definition = smoke_evaluation(
        seed=1, device=device.type, cadence=Cadence(2, 1, 4), rules=rules, sampled_plies=PLIES // 2
    )
    return RunEvaluation(definition, LAST)


def after(number: int) -> Callable[[], bool]:
    """Return a clock whose time is over after it was asked so often."""
    asked = count()
    return lambda: next(asked) < number


def play_run(
    place: Path, device: torch.device, seed: int, parent: Path | None = None, **options: Any
) -> dict[str, Any]:
    """Complete a run whose last round is interrupted, and return what it took.

    ``parent`` gets a copy of the run before its last generation.
    """
    config = smoke8_config(seed=seed)
    found: dict[str, Any] = {"pairs": {}, "seconds": 0.0, "positions": 0}
    options |= {"probes": False, "evaluation": protocol(device)}
    with ManagedRun.create(place, config, device, **options) as run:
        for completed in range(1, LAST + 1):
            run.run_generation()
            require(len(run.control.pending) == PAIRS[completed], f"wrong plan of G{completed}")
            before = capture_random(device)
            begin = time.perf_counter()
            done = run.evaluate(after(70) if completed == LAST else lambda: True)
            found["seconds"] += time.perf_counter() - begin
            found["positions"] += sum(one.positions for one in done.efforts)
            found["pairs"][completed] = done.played
            wrong = capture_random(device).differences(before)
            require(not wrong, f"{device}: the evaluation used random numbers: {wrong}")
            if completed == LAST - 1 and parent is not None:
                shutil.copytree(place, parent)
    require(0 < found["pairs"][LAST] < PAIRS[LAST], "the last round was not interrupted")
    with ManagedRun.resume(place, device, workers=options.get("workers")) as run:
        remaining = len(run.control.pending)
        require(remaining == PAIRS[LAST] - found["pairs"][LAST], "the pending work was lost")
        begin = time.perf_counter()
        done = run.evaluate()
        found["seconds"] += time.perf_counter() - begin
        found["positions"] += sum(one.positions for one in done.efforts)
        require(done.played == remaining and run.is_complete, "the run is not complete")
        found["pairs"][LAST] += done.played
    return found


def check_contestants(place: Path, device: torch.device) -> dict[str, Any]:
    """Load the last agents and the initial ones, and compare the device with the CPU."""
    errors, places = {}, set()
    with RunStore.read(place) as store:
        config = smoke8_config(seed=store.identity["configuration"]["seed"])
        seen = protocol(device).definition.rules.environment(2).reset()
        for completed in (0, LAST):
            contestants = load_contestants(store, config, completed)
            for who, (one, _) in contestants.items():
                expected = frozen_actor(one.agent, torch.device("cpu"), "actor").values(seen)
                actor = frozen_actor(one.agent, device, "actor")
                places |= {p.device.type for p in one.agent.parameters()}
                values = torch.from_numpy(actor.values(seen))
                legal = torch.from_numpy(seen.legal_mask.copy())
                found = difference(values[legal], torch.from_numpy(expected)[legal])
                errors[str(who)] = {"absolute": found[0], "share_of_allowed": found[1]}
    require(places == {device.type}, f"the contestants are on {places}, not on {device}")
    return errors


def check_reports(place: Path, device: torch.device) -> str:
    """Remove all reports, and make them again. Returns the last one."""
    directory = place / "reports"

    def contents() -> dict[str, bytes]:
        files = [one for one in directory.rglob("*") if one.is_file()]
        return {str(one.relative_to(directory)): one.read_bytes() for one in files}

    whole = contents()
    shutil.rmtree(directory)
    with ManagedRun.resume(place, device) as run:
        done = run.evaluate()
        require(done.played == 0, "a game was played twice")
    require(contents() == whole, "reports that were made again are different")
    (name,) = [one for one in whole if one.startswith(f"C{LAST:08d}") and one.endswith("report.md")]
    return whole[name].decode()


def check_branches(place: Path, parent: Path, device: torch.device) -> None:
    """Fork before the major round, evaluate without the parent, and damage an export."""
    fork(parent, place / "child", "child", "a check")
    parent.rename(place / "gone")
    with ManagedRun.resume(place / "child", device) as run:
        run.run_generation()
        done = run.evaluate()
        require(done.played == PAIRS[LAST] and run.is_complete, "the fork is not complete")
        initial = run.store.export(run.store.exported()[0])
    verify(place / "child")
    file = initial / "delta2.pt"
    data = bytearray(file.read_bytes())
    data[len(data) // 2] ^= 1
    file.write_bytes(data)
    try:
        ManagedRun.resume(place / "child", device).close()
    except StateError as error:
        print(f"{device}: one altered bit was noticed: {error}")
    else:
        raise SystemExit("WRONG: one altered bit of G0 was not noticed")


def check_isolation(place: Path, seed: int) -> str:
    """Compare a strict run with and without an evaluation, which nothing may distinguish.

    Needs a process of its own, because the strict profile cannot be left again.
    """
    use_strict_profile()
    states = []
    for name in ("with", "without"):
        if name == "with":
            play_run(place / name, torch.device("cpu"), seed, workers=1, is_strict=True)
        else:
            with ManagedRun.create(
                place / name, smoke8_config(seed=seed), workers=1, is_strict=True, probes=False
            ) as run:
                for _ in range(LAST):
                    run.run_generation()
        with ManagedRun.resume(place / name, workers=1) as run:
            states.append((run.population.capture(), capture_random(torch.device("cpu"))))
    (one, first), (two, second) = states
    wrong = state_differences(one, two) + first.differences(second)
    require(not wrong, f"the evaluation changed the training: {wrong}")
    updates = one.boundary.updates
    return f"cpu: after {LAST} generations and {updates} updates, training equals that without"


def check_device(place: Path, device: torch.device, seed: int) -> dict[str, Any]:
    """Check everything on one device."""
    has_defect = ignores_bias(device)
    found = play_run(place / "run", device, seed, place / "parent")
    verified = verify(place / "run")
    require(verified.evaluated == sum(PAIRS.values()), "results are missing")
    report = check_reports(place / "run", device)
    errors = check_contestants(place / "run", device)
    worst = max(one["share_of_allowed"] for one in errors.values())
    print(
        f"{device}: {verified.evaluated} pairs of games with {found['positions']} decisions in "
        f"{found['seconds']:.1f} s, interrupted once and played once; reports were made again\n"
        f"{device}: values of 16 contestants, {worst:.1%} of the allowed difference to the CPU"
        f"{'; DEFECT: nn.Linear ignores its bias, see device_check.py' if has_defect else ''}"
    )
    found |= {"bytes": size_of(place / "run"), "contestants": errors, "has_bias_defect": has_defect}
    check_branches(place, place / "parent", device)
    print(f"{device}: a fork at G{LAST - 1} played G0 and later selves without its parent")
    return {**found, "report": report, "is_usable": worst <= 1 and not has_defect}


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    parser.add_argument("--cpu", action="store_true", help="do not check any other device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write a summary to this file")
    parser.add_argument("--show", action="store_true", help="also print the last report")
    options = parser.parse_args()
    if options.cpu and options.require not in (None, "cpu"):
        parser.error("--cpu checks no other device")
    devices = device_check.available_devices()
    kinds = [device.type for device in devices]
    host = f"{platform.platform()}{', virtual' if is_virtual_mac() else ''}"
    print(f"PyTorch {torch.__version__}, {host}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    summary: dict[str, Any] = {
        "manifest": manifest(smoke8_config(seed=options.seed), torch.device("cpu")),
        "definition": protocol(torch.device("cpu")).to_record(),
        "devices": dict.fromkeys(("cpu", "mps", "cuda")),
    }
    with (
        tempfile.TemporaryDirectory(prefix="rinchess-evaluation-") as directory,
        ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool,
    ):
        for name in ("strict", *kinds):
            (Path(directory) / name).mkdir()
        isolation = pool.submit(check_isolation, Path(directory) / "strict", options.seed)
        for device in devices:
            if device.type == "cpu" or not options.cpu:
                place = Path(directory) / device.type
                summary["devices"][device.type] = check_device(place, device, options.seed)
                shutil.rmtree(place)
        print(isolation.result())
    for kind, found in summary["devices"].items():
        if found is None:
            reason = "not tested because of --cpu" if kind in kinds else "untested, not available"
            print(f"{kind}: {reason}")
    if options.show:
        print("\n" + next(one for one in summary["devices"].values() if one)["report"])
    if options.json:
        options.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not all(found["is_usable"] for found in summary["devices"].values() if found):
        raise SystemExit("a device does not compute as it should; do not train there")
    print("evaluations work on every device that was checked")


if __name__ == "__main__":
    main()
