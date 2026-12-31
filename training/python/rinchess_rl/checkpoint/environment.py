"""With what a snapshot was made, and whether training can go on from it here.

A state can be restored exactly wherever its numbers mean the same. What is computed from it
later can differ in the last bits with another version, number of threads, or chip.
"""

import os
import platform
import subprocess
import sys
from functools import cache
from typing import Any

import torch

from rinchess_rl import _native
from rinchess_rl.env import default_workers
from rinchess_rl.learning.agent import POLICY_VERSION
from rinchess_rl.population.config import POPULATION_VERSION
from rinchess_rl.population.manifest import source_versions
from rinchess_rl.population.policy import SAMPLER_VERSION
from rinchess_rl.population.variants import VARIANT_VERSION
from rinchess_rl.precision import describe_gpu, describe_precision
from rinchess_rl.replay.identity import SCHEMA_VERSION, STREAM_VERSION
from rinchess_rl.replay.storage import REPLAY_FORMAT
from rinchess_rl.strict import StateError, table

VERSIONS = {
    "population": POPULATION_VERSION,
    "variants": VARIANT_VERSION,
    "sampler": SAMPLER_VERSION,
    "policy": POLICY_VERSION,
    "episodes": SCHEMA_VERSION,
    "streams": STREAM_VERSION,
    "replay": REPLAY_FORMAT,
    "contract": _native.CONTRACT_VERSION,
}
"""What the numbers of a snapshot mean. There is no migration, so all must be equal."""

_REQUIRED = ("device", "torch", "numpy", "python", "default_dtype", "byteorder", "machine")
"""What must be equal to go on with a run."""
_PINNED = (
    "threads",
    "interop_threads",
    "workers",
    "is_deterministic",
    "is_release_build",
    "system",
    "processor",
)
"""What must be equal too if equal bits were promised."""


@cache
def _processor() -> str:
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        return done.stdout.strip() or platform.processor()
    return platform.processor() or platform.machine()


@cache
def _source() -> dict[str, Any]:
    """Return the versions of the program as it was when it was first asked."""
    return source_versions()


def describe_environment(
    device: torch.device,
    workers: int | None,
    *,
    has_probes: bool,
    is_strict: bool,
    learners: int = 1,
) -> dict[str, Any]:
    """Return everything about this process that can influence numbers, and its source.

    There is no name of a person, a computer, or a directory in it. An NVIDIA GPU adds which one
    it is, its driver, and the settings of its precision. Another one is only a note later. Several
    learners at the same time are named too. Without that, records stay as they always were.
    """
    versions = _source()
    major, minor, *_ = platform.python_version_tuple()
    return {
        "is_strict": is_strict,
        "has_probes": has_probes,
        "device": device.type,
        "torch": str(torch.__version__),
        "numpy": versions["packages"]["numpy"],
        "python": f"{major}.{minor}",
        "python_release": platform.python_version(),
        "default_dtype": str(torch.get_default_dtype()),
        "byteorder": sys.byteorder,
        "machine": platform.machine(),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "workers": default_workers() if workers is None else workers,
        "is_deterministic": torch.are_deterministic_algorithms_enabled(),
        "is_release_build": _native.IS_RELEASE_BUILD,
        "system": platform.platform(),
        "processor": _processor(),
        "is_virtual_mac": versions["is_virtual_mac"],
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "package": versions["packages"]["rinchess-rl"],
        "revision": versions["source"]["tested"],
        "is_dirty": versions["source"]["is_dirty"],
        **({} if learners == 1 else {"learners": learners}),
        **_accelerator(device),
    }


def _accelerator(device: torch.device) -> dict[str, Any]:
    """Return what only an NVIDIA GPU has, so that records of other devices stay as they were."""
    return (describe_gpu(device) or {}) | (
        describe_precision(device) if device.type == "cuda" else {}
    )


def check_record(value: Any) -> dict[str, Any]:
    """Return a stored environment. Most fields can be missing or new: they are compared later."""
    found = table(value, "the environment", (str, int, bool, type(None)))
    if any(type(found.get(name)) is not bool for name in ("is_strict", "has_probes")):
        raise StateError("the environment does not say how the run is checked")
    return found


def compare_environments(
    saved: dict[str, Any], current: dict[str, Any], *, is_strict: bool
) -> tuple[list[str], list[str]]:
    """Return what forbids to go on, and what is only different."""
    needed = (*_REQUIRED, *_PINNED) if is_strict else _REQUIRED
    problems: list[str] = []
    notes: list[str] = []
    for name in sorted(saved.keys() | current.keys()):
        if saved.get(name) != current.get(name):
            text = f"{name} was {saved.get(name)!r} and is {current.get(name)!r}"
            (problems if name in needed else notes).append(text)
    if is_strict:
        problems += [f"equal bits need {text}" for text in _missing_for_bits(current)]
    return problems, notes


def _missing_for_bits(current: dict[str, Any]) -> list[str]:
    wanted = {
        "device": "cpu",
        "threads": 1,
        "interop_threads": 1,
        "workers": 1,
        "is_deterministic": True,
    }
    missing = [f"{name} = {value!r}" for name, value in wanted.items() if current[name] != value]
    if current.get("learners", 1) != 1:
        missing.append(f"learners = 1, not {current['learners']}")
    return missing


def use_strict_profile() -> None:
    """Make PyTorch repeat every bit: one thread, and only deterministic operations."""
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)  # Only possible before PyTorch has done anything.
    torch.use_deterministic_algorithms(True)
