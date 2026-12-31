"""What the reports of several benchmarks have in common: their machine, and reading them."""

import json
import platform
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from rinchess_rl import _native
from rinchess_rl.machine import processor
from rinchess_rl.population.manifest import source_versions
from rinchess_rl.precision import describe_gpu, describe_precision


class IncomparableError(ValueError):
    """Reports are not about the same work, or a result is not valid."""


def value(report: Mapping[str, Any], path: str) -> Any:
    """Return what a report has at a path such as ``host.torch``, or ``None``."""
    found: Any = report
    for part in path.split("."):
        found = found.get(part) if isinstance(found, Mapping) else None
    return found


def describe_host(device: torch.device, has_defect: bool) -> dict[str, Any]:
    """Return what the numbers depend on, without a name of a person or a computer."""
    versions = source_versions()
    return {
        "processor": processor(),
        "is_virtual_mac": versions["is_virtual_mac"],
        "system": platform.platform(),
        "python": platform.python_version(),
        "device": device.type,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "has_bias_defect": has_defect,
        "is_release_build": _native.IS_RELEASE_BUILD,
        "revision": versions["source"]["tested"],
        "is_dirty": versions["source"]["is_dirty"],
        # Only of an NVIDIA GPU, so that reports of other devices stay as they were.
        **(describe_gpu(device) or {}),
        **(describe_precision(device) if device.type == "cuda" else {}),
    }


def unsuitable(mode: str, host: Mapping[str, Any]) -> list[str]:
    """Return why no decision about performance should be based on a report."""
    found = {
        "a quick run only shows that everything works": mode == "quick",
        "a virtual machine says nothing about a physical one": host["is_virtual_mac"],
        "the device has the known defect of nn.Linear": host["has_bias_defect"],
        "this is a debug build": not host["is_release_build"],
    }
    return [reason for reason, applies in found.items() if applies]


def write(found: Mapping[str, Any], path: Path | None) -> None:
    """Write a report or a comparison, if there is a path."""
    if path:
        path.write_text(json.dumps(found, indent=2, allow_nan=False) + "\n")
