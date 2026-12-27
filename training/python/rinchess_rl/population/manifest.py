"""Where, with what, and from which source a run was made."""

import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import torch

from rinchess_rl import _native
from rinchess_rl.population.config import (
    POPULATION_VERSION,
    PopulationConfig,
    pilot8_config,
    plain,
)
from rinchess_rl.replay.identity import STREAM_VERSION

MANIFEST_VERSION = 1
_PACKAGES = ("numpy", "torch", "rinchess-rl")


def _git(*arguments: str) -> str | None:
    """Ask git about the directory of this file. ``None`` if that is no repository."""
    command = ["git", "-C", str(Path(__file__).parent), *arguments]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _virtual() -> bool | None:
    """Return whether this is a virtual Mac, or ``None`` if it is no Mac."""
    if sys.platform != "darwin":
        return None
    command = ["sysctl", "-n", "kern.hv_vmm_present"]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.stdout.strip() == "1"


def source_versions() -> dict[str, Any]:
    """Return the revision of the source and the versions of all packages."""
    status = _git("status", "--porcelain")
    return {
        "source": {
            "tested": _git("rev-parse", "HEAD"),
            "base": _git("merge-base", "HEAD", "origin/main"),
            "is_dirty": None if status is None else bool(status),
        },
        "packages": {name: _version(name) for name in _PACKAGES},
        "is_virtual_mac": _virtual(),
    }


def manifest(config: PopulationConfig, device: torch.device | str) -> dict[str, Any]:
    """Return everything that is needed to repeat a run, as plain data.

    It contains no name of a person or of a computer.
    """
    usual = PopulationConfig if config.tournament is None else pilot8_config
    pilot = usual(run=config.run, seed=config.seed).to_dict()
    resolved = config.to_dict()
    found: dict[str, Any] = {
        "version": MANIFEST_VERSION,
        **source_versions(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": str(torch.device(device)),
        "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "threads": {
            "torch": torch.get_num_threads(),
            "torch_interop": torch.get_num_interop_threads(),
        },
        "contract": _native.CONTRACT_VERSION,
        "is_release_build": _native.IS_RELEASE_BUILD,
        "seeds": {
            "master": config.seed,
            "generator": "SplitMix64 of the seed and FNV-1a of a key",
            "key": ["rinchess-replay", STREAM_VERSION, "purpose", "..."],
            "networks": config.initial_seeds(),
            "networks_key": ["population-init", POPULATION_VERSION, "agent"],
        },
        "digest": config.digest(),
        "configuration": resolved,
        "overrides": {key: value for key, value in resolved.items() if pilot[key] != value},
    }
    return {key: plain(value) for key, value in found.items()}
