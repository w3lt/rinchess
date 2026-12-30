r"""Say whether a machine can train, and check that its GPU computes like the CPU.

    python examples/cloud_check.py environment --place /content
    python examples/cloud_check.py correctness --logs /content/checks --json checks.json

``environment`` takes seconds. It lists the hardware and the versions, computes something small on
the GPU, and says what to do about each problem.

``correctness`` runs the existing checks one after the other, each in its own process with its
complete output in a file. Their tolerances are those for every other device: a check that fails on
an NVIDIA GPU is a reason to look for the cause and none to allow more. All of them run even if one
fails, and the program fails then. It takes several minutes. Nothing is trained but tiny networks
that are thrown away.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from cloud_setup import DRIVER
from model_check import ignores_bias
from numerics_check import PRODUCT_LIMIT, product_errors
from rinchess_rl import _native
from rinchess_rl.population.manifest import source_versions
from rinchess_rl.precision import describe_gpu, describe_precision, driver_version

TRAINING = Path(__file__).resolve().parent.parent
GIB = 1 << 30
MEMORY, GPU_MEMORY, SPACE = 6 * GIB, 6 * GIB, 10 * GIB
"""What a run of eight instances needs at least, with some reserve."""


def host_memory() -> int | None:
    """Return the memory of this machine in bytes, or ``None`` if the system does not say it."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError):
        return None


def describe_machine(device: torch.device, place: Path) -> dict[str, Any]:
    """Return everything about this machine that a run depends on, without any name of it."""
    versions = source_versions()
    return {
        "system": platform.platform(),
        "cores": os.cpu_count(),
        "memory": host_memory(),
        "disk_free": shutil.disk_usage(place).free,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "device": device.type,
        **(describe_gpu(device) or {}),
        **describe_precision(device),
        "is_release_build": _native.IS_RELEASE_BUILD,
        "revision": versions["source"]["tested"],
        "is_dirty": versions["source"]["is_dirty"],
    }


def problems(found: dict[str, Any], kind: str) -> list[str]:
    """Return why this machine should not train, and what to do about each reason."""
    wrong = []
    if kind == "cuda":
        if found["torch_cuda"] is None:
            wrong.append(
                "this PyTorch has no CUDA; run examples/cloud_setup.py, and never `uv run` without "
                "--no-sync afterwards, because that installs the version for development"
            )
        elif found["device"] != "cuda":
            wrong.append(
                f"PyTorch does not find a GPU (driver {driver_version()}); choose a runtime with a "
                f"GPU, whose driver must be {DRIVER} or later"
            )
        elif found["gpu_memory"] < GPU_MEMORY:
            wrong.append(
                f"the GPU has only {found['gpu_memory'] / GIB:.1f} GiB; choose another one"
            )
    elif found["device"] != kind:
        wrong.append(f"there is no device {kind}")
    if found["memory"] is not None and found["memory"] < MEMORY:
        wrong.append(f"only {found['memory'] / GIB:.1f} GiB of memory; choose a larger machine")
    if found["disk_free"] < SPACE:
        wrong.append(f"only {found['disk_free'] / GIB:.1f} GiB are free on the disk; make room")
    if not found["is_release_build"]:
        wrong.append("the extension is a debug build; run examples/cloud_setup.py")
    return wrong


def compute(device: torch.device) -> list[str]:
    """Compute something on a device, and return what is wrong with it."""
    try:
        errors = product_errors(device)
        has_defect = ignores_bias(device)
    except RuntimeError as error:
        return [f"{device} cannot compute: {error}; restart the runtime or get another one"]
    wrong = [
        f"{name} on {device} differs from FP64 by {error:.1e}, which is not FP32"
        for name, error in errors.items()
        if not error <= PRODUCT_LIMIT
    ]
    return wrong + [f"{device} ignores the bias of nn.Linear; do not train there"] * has_defect


def show(found: dict[str, Any]) -> None:
    """Print a machine, one line for each thing."""
    for name, value in found.items():
        is_size = name in ("memory", "disk_free", "gpu_memory") and value is not None
        text = f"{value / GIB:.1f} GiB" if is_size else str(value)
        print(f"  {name.replace('_', ' '):18} {text}")


def environment(options: argparse.Namespace) -> int:
    """Look at the machine, and return the status of the program."""
    kinds = [one.type for one in device_check.available_devices()]
    device = torch.device(options.device if options.device in kinds else "cpu")
    found = describe_machine(device, options.place)
    show(found)
    wrong = problems(found, options.device)
    if not wrong:
        wrong = compute(device)
    write({"machine": found, "problems": wrong}, options.json)
    if wrong:
        print("\nthis machine cannot train:", *(f"- {one}" for one in wrong), sep="\n")
        return 1
    print(f"\nthis machine can compute on {device}")
    return 0


@dataclass(frozen=True, slots=True)
class Step:
    """One of the existing checks."""

    name: str
    arguments: tuple[str, ...]


def steps(kind: str, *, has_tests: bool) -> list[Step]:
    """Return all checks of a device, the quick ones first."""
    # These programs compare every device with the CPU, and the CPU with itself.
    only = ("--require", kind)
    eight = ("--profile", "smoke8")
    found = [
        Step("devices", ("examples/device_check.py", *only)),
        Step("numerics", ("examples/numerics_check.py", *only)),
        Step("networks", ("examples/model_check.py", *only)),
        Step("learner", ("examples/learner_check.py", *only, "--updates", "0")),
        Step("replay", ("examples/replay_check.py", *only)),
        Step("population", ("examples/population_check.py", *only, *eight)),
        Step("checkpoints", ("examples/checkpoint_check.py", *only, *eight)),
        Step("evaluation", ("examples/evaluation_check.py", *only)),
    ]
    bench = ("benchmarks/update_bench.py", "--quick", "--suite", "checks", "--device", kind)
    found += [
        Step(f"updates-{name}", (*bench, "--network", name))
        for name in ("free", "relational", "spatial")
    ]
    if has_tests and kind == "cuda":
        found.append(Step("tests", ("-m", "pytest", "-p", "no:cacheprovider", "-k", "cuda")))
    return found


def run_steps(wanted: Sequence[Step], logs: Path) -> list[dict[str, Any]]:
    """Run checks one after the other, and return how each one ended."""
    logs.mkdir(parents=True, exist_ok=True)
    found = []
    for step in wanted:
        begin, path = time.monotonic(), logs / f"{step.name}.txt"
        with path.open("wb") as file:
            command = [sys.executable, *step.arguments]
            status = subprocess.run(
                command, cwd=TRAINING, stdout=file, stderr=subprocess.STDOUT, check=False
            ).returncode
        seconds = time.monotonic() - begin
        print(f"  {step.name:18} {'passed' if status == 0 else 'FAILED'} in {seconds:5.0f} s")
        if status:
            lines = path.read_text(errors="replace").splitlines()
            print(*(f"    | {one}" for one in lines[-15:]), sep="\n")
        sys.stdout.flush()
        found.append({"name": step.name, "status": status, "seconds": seconds})
    return found


def correctness(options: argparse.Namespace) -> int:
    """Run all checks, and return the status of the program."""
    kinds = [one.type for one in device_check.available_devices()]
    if options.device not in kinds:
        print(f"there is no device {options.device}", file=sys.stderr)
        return 1
    wanted = steps(options.device, has_tests=not options.no_tests)
    if options.only:
        if unknown := set(options.only) - {one.name for one in wanted}:
            raise SystemExit(f"there are no checks {sorted(unknown)}")
        wanted = [one for one in wanted if one.name in options.only]
    device = torch.device(options.device)
    machine = describe_machine(device, options.logs.parent)
    print(f"{machine.get('gpu', device)}, PyTorch {machine['torch']}")
    found = run_steps(wanted, options.logs)
    failed = [one["name"] for one in found if one["status"]]
    write({"machine": machine, "checks": found, "is_passed": not failed}, options.json)
    if failed:
        print(f"\nFAILED: {', '.join(failed)}. Do not train here; the output is in {options.logs}")
        return 1
    print(f"\nall {len(found)} checks passed on {device}")
    return 0


def write(found: Any, path: Path | None) -> None:
    """Write a report, if there is a path."""
    if path:
        path.write_text(json.dumps(found, indent=2, allow_nan=False) + "\n")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, dest="command")
    look = commands.add_parser("environment", help="only look, for some seconds")
    look.add_argument("--place", type=Path, default=Path(), help="where the runs will be")
    look.set_defaults(function=environment)
    compare = commands.add_parser("correctness", help="run all checks, for several minutes")
    compare.add_argument("--logs", type=Path, required=True, help="a directory for all output")
    compare.add_argument("--only", nargs="+", metavar="CHECK", help="only these")
    compare.add_argument("--no-tests", action="store_true", help="without pytest")
    compare.set_defaults(function=correctness)
    for one in (look, compare):
        one.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
        one.add_argument("--json", type=Path, help="also write a summary to this file")
    options = parser.parse_args()
    raise SystemExit(options.function(options))


if __name__ == "__main__":
    main()
