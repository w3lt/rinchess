"""Carry out what somebody chose in ``notebooks/colab.ipynb``.

Also works with the Python of the system, because the notebook asks it with ``--check`` whether the
settings are possible before it installs anything.

    python examples/colab_run.py settings.json

The notebook only collects settings, gets the code, and calls programs. What follows from the
settings is decided here, where tests can look at it. Only the modes ``start`` and ``resume``
train, and only if ``CONFIRM_TRAINING`` is true and the revision is a complete hash.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

TRAINING = Path(__file__).parent.parent
MODES = {
    "validate": "look at the machine, for some seconds",
    "correctness": "compare CUDA with the CPU",
    "quick-benchmark": "see that the benchmark of updates works",
    "full-benchmark": "measure isolated updates",
    "generation-benchmark": "measure a whole generation of a run that is thrown away",
    "status": "look at the backups of a run",
    "start": "begin a new run and train",
    "resume": "go on with a run and train",
}
"""What a session can do. Only the last two train."""
TRAINS = ("start", "resume")
ON_DRIVE = ("status", *TRAINS)
"""What makes no sense without storage that stays."""


class SettingsError(ValueError):
    """The settings contradict themselves, or something is missing."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """The names are those of the form in the notebook."""

    MODE: str = "validate"
    CONFIRM_TRAINING: bool = False
    REVISION: str = "main"
    REPOSITORY: str = "https://github.com/w3lt/rinchess.git"
    TOKEN_SECRET: str = ""
    GPU: str = ""
    UNITS_PER_HOUR: float = 0.0
    USE_DRIVE: bool = True
    DRIVE_DIRECTORY: str = "rinchess"
    RUN_NAME: str = "genesis-seed-2"
    SEED: int = 2
    REFERENCE: str = ""
    TARGET: int = 200
    MORE_GENERATIONS: int = 0
    SESSION_HOURS: float = 8.0
    MAX_UNITS: float = 0.0
    MARGIN_MINUTES: float = 10.0
    BACKUP_EVERY: int = 1
    BACKUP: str = ""
    TAKE_OVER: bool = False
    FULL_GENERATION: bool = False
    DISCONNECT_AFTER: bool = False

    def __post_init__(self) -> None:
        """Reject everything that would fail later, when it has cost something."""
        for one in fields(self):
            value, usual = getattr(self, one.name), type(one.default)
            is_right = type(value) is usual or (usual is float and type(value) is int)
            if not is_right or (usual is float and not math.isfinite(value)):
                raise SettingsError(f"{one.name} must be a {usual.__name__}, not {value!r}")
            if usual in (int, float) and value < 0:
                raise SettingsError(f"{one.name} cannot be negative")
        if self.MODE not in MODES:
            raise SettingsError(f"MODE must be one of {', '.join(MODES)}, not {self.MODE!r}")
        for name in ("RUN_NAME", "DRIVE_DIRECTORY"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", getattr(self, name)):
                raise SettingsError(f"{name} must be a plain name, not {getattr(self, name)!r}")
        if self.MODE in ON_DRIVE and not self.USE_DRIVE:
            raise SettingsError(f"{self.MODE} needs USE_DRIVE, because a runtime does not stay")
        if self.MAX_UNITS and not self.UNITS_PER_HOUR:
            raise SettingsError("MAX_UNITS needs UNITS_PER_HOUR; see View resources in Colab")
        if self.MODE in TRAINS:
            self._require_training()

    def _require_training(self) -> None:
        if not self.CONFIRM_TRAINING:
            raise SettingsError(f"{self.MODE} trains and costs units: tick CONFIRM_TRAINING")
        if not re.fullmatch(r"[0-9a-f]{40}", self.REVISION):
            raise SettingsError(
                "training needs a complete hash as REVISION, so that every session has the same "
                f"code; {self.REVISION!r} can change. The mode validate prints the hash"
            )
        if not self.TARGET or not self.SESSION_HOURS or not self.BACKUP_EVERY:
            raise SettingsError("TARGET, SESSION_HOURS, and BACKUP_EVERY must be positive")
        if self.MODE == "start" and not self.REFERENCE:
            raise SettingsError(
                "start needs REFERENCE: the run.json of the original Genesis run, as a path in "
                "DRIVE_DIRECTORY. It is compared with the new run. Without a comparison: none"
            )

    @classmethod
    def read(cls, path: Path) -> "Settings":
        """Read a file of the notebook. Raises ``SettingsError``."""
        try:
            found = json.loads(path.read_text())
        except ValueError as error:
            raise SettingsError(f"{path.name} is no JSON: {error}") from None
        if type(found) is not dict:
            raise SettingsError(f"{path.name} is no record of settings")
        if unknown := found.keys() - {one.name for one in fields(cls)}:
            raise SettingsError(f"unknown settings: {sorted(unknown)}")
        return cls(**found)


@dataclass(frozen=True, slots=True)
class Places:
    """Where everything is on a runtime."""

    root: Path = Path("/content")
    drive: Path = Path("/content/drive/MyDrive")

    @property
    def began(self) -> Path:
        """An empty file that is as old as the first cell on this runtime."""
        return self.root / ".rinchess-began"


@dataclass(frozen=True, slots=True)
class Plan:
    """What happens, in this order."""

    commands: list[list[str]]
    """Programs with their arguments. The first failure ends everything."""
    training: list[str] | None = None
    """The program that replaces this one at the end, so that it gets the signals itself."""
    results: Path | None = None
    """A directory on the runtime whose content is copied to ``kept``, also after a failure."""
    kept: Path | None = None
    outputs: list[Path] = field(default_factory=list)
    """Directories that have to exist."""


def make_plan(settings: Settings, places: Places, used: float, stamp: str) -> Plan:
    """Return what the settings mean. ``used`` are the minutes that the runtime exists."""
    base = places.drive / settings.DRIVE_DIRECTORY if settings.USE_DRIVE else places.root / "kept"
    run, backups = places.root / "runs" / settings.RUN_NAME, base / settings.RUN_NAME
    look = [
        "examples/cloud_check.py",
        "environment",
        "--device",
        "cuda",
        "--place",
        str(places.root),
    ]
    if settings.MODE == "status":  # Needs no GPU.
        return Plan([["examples/cloud_run.py", "status", str(backups), "--check"]])
    if settings.MODE == "validate":
        return Plan([look])
    if settings.MODE in TRAINS:
        return Plan([look], training=_training(settings, run, backups, base, used))

    name = f"{stamp}-{settings.MODE}"
    results = places.root / "results" / name
    machine = [*look, "--json", str(results / "machine.json")]
    found, text = str(results / "report.json"), str(results / "report.md")
    updates = ["benchmarks/update_bench.py", "--device", "cuda", "--json", found]
    commands = {
        "correctness": [
            "examples/cloud_check.py",
            "correctness",
            *("--device", "cuda", "--logs", str(results / "logs"), "--json", found),
        ],
        "quick-benchmark": [*updates, "--quick", "--suite", "updates", "memory"],
        "full-benchmark": [*updates, "--full", "--suite", "updates", "shapes", "memory"],
        "generation-benchmark": [
            "benchmarks/generation_bench.py",
            "--full" if settings.FULL_GENERATION else "--quick",
            *("--device", "cuda", "--evaluate", "--place", str(places.root)),
            *("--json", found, "--markdown", text),
            *(["--backups", str(base)] if settings.USE_DRIVE else []),
            *_rate(settings),
        ],
    }
    kept = base / "results" / name
    return Plan([machine, commands[settings.MODE]], None, results, kept, [results, base])


def _rate(settings: Settings) -> list[str]:
    rate = settings.UNITS_PER_HOUR
    return ["--units-per-hour", f"{rate:g}"] if rate else []


def _training(settings: Settings, run: Path, backups: Path, base: Path, used: float) -> list[str]:
    """Return the command that trains."""
    command = ["examples/cloud_run.py", settings.MODE, str(run), str(backups)]
    command += ["--device", "cuda", "--target", str(settings.TARGET)]
    command += ["--hours", f"{settings.SESSION_HOURS:g}", "--used", f"{used:.1f}"]
    command += ["--margin", f"{settings.MARGIN_MINUTES:g}", "--every", str(settings.BACKUP_EVERY)]
    command += _rate(settings)
    if settings.MORE_GENERATIONS:
        command += ["--generations", str(settings.MORE_GENERATIONS)]
    if settings.MAX_UNITS:
        command += ["--units", f"{settings.MAX_UNITS:g}"]
    if settings.TAKE_OVER:
        command.append("--take-over")
    if settings.MODE == "start":
        command += ["--config", "pilot8", "--seed", str(settings.SEED)]
        if settings.REFERENCE == "none":
            command.append("--without-reference")
        else:
            command += ["--reference", str(base / settings.REFERENCE)]
    elif settings.BACKUP:
        command += ["--backup", settings.BACKUP]
    return command


def carry_out(plan: Plan, replace: Callable[[str, list[str]], Any] = os.execv) -> int:
    """Run a plan, and return the status of the first program that failed, or 0."""
    for one in plan.outputs:
        one.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        for command in plan.commands:
            print(f"\n$ python {' '.join(command)}", flush=True)
            status = subprocess.run(
                [sys.executable, *command], cwd=TRAINING, check=False
            ).returncode
            if status:
                return status
    finally:
        if plan.results is not None and plan.kept is not None:
            shutil.copytree(plan.results, plan.kept, dirs_exist_ok=True)
            print(f"\nthe results are in {plan.kept}", flush=True)
    if plan.training is not None:
        print(f"\n$ python {' '.join(plan.training)}", flush=True)
        os.chdir(TRAINING)
        replace(sys.executable, [sys.executable, *plan.training])
    return status


def minutes_since(places: Places) -> float:
    """Return how long this runtime has been in use, or 0 if the notebook did not say it."""
    try:
        return max(time.time() - places.began.stat().st_mtime, 0) / 60
    except FileNotFoundError:
        return 0.0


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path, help="JSON with the settings of the notebook")
    parser.add_argument("--check", action="store_true", help="only look whether they are possible")
    parser.add_argument("--root", type=Path, default=Places().root)
    parser.add_argument("--drive", type=Path, default=Places().drive)
    options = parser.parse_args()
    try:
        settings = Settings.read(options.settings)
    except SettingsError as error:
        raise SystemExit(f"these settings are not possible: {error}") from None
    if options.check:
        print(f"{settings.MODE}: {MODES[settings.MODE]}")
        return
    places = Places(options.root, options.drive)
    if settings.USE_DRIVE and settings.MODE != "validate" and not places.drive.is_dir():
        raise SystemExit(f"{places.drive} does not exist; run the cell that connects Google Drive")
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    raise SystemExit(carry_out(make_plan(settings, places, minutes_since(places), stamp)))


if __name__ == "__main__":
    main()
