r"""Train on a machine that can disappear, with backups on storage that stays.

    BACKUPS=/content/drive/MyDrive/rinchess/seed-2
    python examples/cloud_run.py start /content/runs/seed-2 $BACKUPS \
        --seed 2 --reference run.json --target 200 --hours 8
    python examples/cloud_run.py resume /content/runs/seed-2 $BACKUPS --target 200 --hours 8
    python examples/cloud_run.py status $BACKUPS
    python examples/cloud_run.py stop $BACKUPS

The run itself is on the local disk, and every completed generation is copied to the second
directory, see ``checkpoint/backup.py``. ``start`` refuses if there is anything already, and
``resume`` if there is nothing, so repeating a command never begins a second run and never resets
one. ``resume`` takes the run that is on this machine, or restores the newest complete backup.

A session ends after a generation when the first of these is reached: ``--target`` completed
generations, ``--generations`` additional ones, ``--hours``, or ``--units``. The next generation
only begins if one that takes a quarter longer than the longest of the last three still ends
``--margin`` minutes before that. **Units are estimated** from the time and the rate that you
enter; only the page of your account knows the real number.

``stop``, or Ctrl-C once, ends the session after the current generation. Ctrl-C twice ends it at
once and loses that generation, which ``resume`` plays again.
"""

import argparse
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import torch
from checkpoint_run import require_ignored, usable_device
from population_run import count, describe, positive
from rinchess_rl.checkpoint import (
    BackupError,
    Backups,
    BusyError,
    ControlError,
    ForeignBackupError,
    Lease,
    LeaseLostError,
    ManagedRun,
    PublicationError,
    StateError,
)
from rinchess_rl.checkpoint.identity import check_identity, evaluation_of
from rinchess_rl.checkpoint.reports import REPORTS
from rinchess_rl.evaluation import RunEvaluation, pilot_evaluation, smoke_evaluation
from rinchess_rl.population import PopulationConfig, pilot8_config, smoke8_config
from rinchess_rl.population.manifest import source_versions
from rinchess_rl.precision import describe_gpu, describe_precision
from rinchess_rl.strict import loads

LIMIT = 1_000
"""After how many generations a new run is complete, as in all runs of ``pilot8``."""
SLOWER = 1.25
"""How much longer than the longest of the last ones the next generation may take."""
STOP = "STOP"
CONFIGURATIONS = {
    "pilot8": (pilot8_config, pilot_evaluation),
    "smoke8": (smoke8_config, smoke_evaluation),
}

now = time.monotonic


# Limits


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """When a session ends."""

    target: int
    """Completed generations of the run, whatever this session has done."""
    hours: float
    generations: int | None = None
    """Generations of this session."""
    margin: float = 10.0
    """Minutes that are kept free for the last evaluation and the last backup."""
    units: float | None = None
    """Compute units of this session, estimated from the time."""
    units_per_hour: float | None = None
    used: float = 0.0
    """Minutes that the machine has already cost, for example for the setup."""

    def __post_init__(self) -> None:
        """Reject limits that cannot be kept."""
        if self.units is not None and self.units_per_hour is None:
            raise ValueError("a budget of units needs --units-per-hour, which the runtime shows")
        if self.margin * 60 >= self.seconds:
            raise ValueError(
                f"{self.seconds / 60:.0f} min remain in this session, and {self.margin:g} of them "
                "are kept free, so nothing could begin"
            )

    @property
    def seconds(self) -> float:
        """How long the session may last from now on."""
        whole = self.hours * 3600
        if self.units is not None and self.units_per_hour is not None:
            whole = min(whole, self.units / self.units_per_hour * 3600)
        return whole - self.used * 60

    def estimated_units(self, elapsed: float) -> float | None:
        """Return what the machine has cost after some seconds of this session."""
        if self.units_per_hour is None:
            return None
        return (elapsed + self.used * 60) / 3600 * self.units_per_hour

    def end(self, completed: int, first: int, limit: int) -> int:
        """Return after how many completed generations the session ends."""
        ends = [self.target, limit]
        if self.generations is not None:
            ends.append(first + self.generations)
        return max(min(ends), completed)


class Clock:
    """Decides whether there is time for more."""

    def __init__(self, limits: Limits, last: float | None, clock: Callable[[], float]) -> None:
        """Begin now. ``last`` is how long an earlier generation took, if anybody knows."""
        self._clock = clock
        self._begin = clock()
        self._deadline = self._begin + limits.seconds - limits.margin * 60
        self._last: deque[float] = deque([] if last is None else [last], maxlen=3)

    @property
    def elapsed(self) -> float:
        """The seconds since the beginning."""
        return self._clock() - self._begin

    @property
    def is_over(self) -> bool:
        """Whether only the time for the end remains."""
        return self._clock() >= self._deadline

    def add(self, seconds: float) -> None:
        """Remember how long a generation took."""
        self._last.append(seconds)

    def needed(self) -> float:
        """Return how long the next generation may take, or 0 if nobody knows."""
        return SLOWER * max(self._last, default=0.0)

    def has_time(self) -> bool:
        """Return whether another generation would end before the deadline."""
        return self._clock() + self.needed() <= self._deadline


# Before a session


def differences(one: Any, two: Any, place: str = "") -> list[str]:
    """Return where two records differ."""
    if isinstance(one, Mapping) and isinstance(two, Mapping):
        found = []
        for name in sorted({*one, *two}, key=str):
            inner = f"{place}.{name}" if place else str(name)
            if name not in one or name not in two:
                found.append(
                    f"{inner} is only in {'the new run' if name in two else 'the reference'}"
                )
            else:
                found += differences(one[name], two[name], inner)
        return found
    return [] if one == two else [f"{place}: {one!r} in the reference, {two!r} in the new run"]


def compare_reference(
    document: dict[str, Any], config: PopulationConfig, evaluation: RunEvaluation
) -> list[str]:
    """Return what a new run does differently from another one, apart from seed and device.

    ``document`` is the ``run.json`` of the other one. Raises ``StateError`` if it is damaged.
    """
    known, protocol = check_identity(document), evaluation_of(document)
    one, two = known.to_record(), config.to_record()
    for record in (one, two):
        record.pop("seed")
    wrong = differences(one, two)
    if protocol is None:
        return [*wrong, "the reference has no evaluation"]
    # The name of a definition is a hash that contains the device, so that has to be exchanged.
    here = replace(protocol.definition, device=evaluation.definition.device)
    moved = replace(protocol, definition=here)
    return wrong + differences(moved.to_record(), evaluation.to_record(), "evaluation")


def require_same_source(backups: Backups, options: argparse.Namespace) -> None:
    """End the program if the code is not what the newest backup was made with."""
    source = source_versions()["source"]
    if source["is_dirty"] and not options.accept_revision:
        raise SystemExit("there are uncommitted changes; a run needs a revision that can be named")
    receipts, _ = backups.scan()
    if not receipts:
        return
    before = receipts[0].about.get("revision")
    if before != source["tested"] and not options.accept_revision:
        raise SystemExit(
            f"the last backup was made with the revision {before}, and this is {source['tested']}. "
            "Use that revision again. If you know that the new one trains in the same way, repeat "
            "the command with --accept-revision, which the log will show"
        )


# A session


class EndOfSessionError(RuntimeError):
    """The session has to end, because its results are not safe any more."""


class Log:
    """Prints, and keeps everything for the backups."""

    def __init__(self, path: Path) -> None:
        """Write a new file, which has the name of the session."""
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, text: str) -> None:
        """Print some lines and write them."""
        print(text, flush=True)
        with self.path.open("a") as file:
            file.write(f"{text}\n")

    def copy(self, directory: Path) -> None:
        """Copy the file for people. Nothing needs it, so failures are only printed."""
        try:
            place = directory / "logs"
            place.mkdir(exist_ok=True)
            shutil.copyfile(self.path, place / self.path.name)
        except OSError as error:
            print(f"  WARNING: the log was not copied: {error}")


class Session:
    """Generations, evaluations, and backups of one process."""

    def __init__(
        self,
        run: ManagedRun,
        backups: Backups,
        lease: Lease,
        options: argparse.Namespace,
        log: Log,
        clock: Callable[[], float] = now,
    ) -> None:
        """Take over an open run."""
        self.run, self.backups, self.lease, self.log = run, backups, lease, log
        self.limits: Limits = options.limits
        self.first = run.completed
        self._options = options
        self._saved: int | None = None
        """After how many generations the last backup was made."""
        self._saved_head: str | None = None
        report = run.boundary.report
        last = None if report is None else report.to_dict()["seconds"]["all"]
        self.clock = Clock(self.limits, last, clock)
        self._is_interrupted = False
        source = source_versions()["source"]
        gpu = describe_gpu(run.population.device) or {}
        self._about = {
            "session": lease.session,
            "revision": source["tested"],
            "is_dirty": source["is_dirty"],
            "torch": str(torch.__version__),
            "device": run.population.device.type,
            "gpu": gpu.get("gpu"),
            "gpu_driver": gpu.get("gpu_driver"),
        }

    def interrupt(self, *_: object) -> None:
        """End after this generation, or at once if somebody asks again."""
        if self._is_interrupted:
            raise KeyboardInterrupt
        self._is_interrupted = True
        print("\nending after this generation; interrupt again to lose it", flush=True)

    def reason_to_end(self) -> str | None:
        """Return why no other generation begins, or ``None``."""
        completed = self.run.completed
        assert self.run.evaluation is not None
        limit = self.run.evaluation.limit
        if completed >= limit:
            return f"the run is complete after {limit} generations"
        if completed >= self.limits.target:
            return f"the target of {self.limits.target} generations is reached"
        if completed >= self.limits.end(completed, self.first, limit):
            return f"this session has made its {self.limits.generations} generations"
        return self.reason_to_hurry() or self._reason_of_time()

    def reason_to_hurry(self) -> str | None:
        """Return why nothing at all begins any more, or ``None``."""
        if self._is_interrupted:
            return "somebody interrupted the session"
        if stops := [one for one in stop_files(self._options) if one.exists()]:
            return f"somebody asked for the end with {stops[0]}"
        return "the time or the units of this session are used up" if self.clock.is_over else None

    def _reason_of_time(self) -> str | None:
        if self.clock.has_time():
            return None
        return (
            f"another generation may take {self.clock.needed() / 60:.1f} min, which would not end "
            f"{self.limits.margin:g} min before the end of the session"
        )

    @property
    def is_saved(self) -> bool:
        """Whether the last backup has everything that was published."""
        return self._saved_head == self.run.store.head.id

    def save(self) -> None:
        """Make a backup. A failure is a warning until too much would be lost."""
        completed, begin = self.run.completed, self.clock.elapsed
        try:
            self.lease.require()
            done = self.backups.save(self.run.store, self._about)
        except (ForeignBackupError, LeaseLostError):
            raise  # Whoever has continued this run must not be disturbed.
        except (BackupError, OSError) as error:
            self.log(f"  WARNING: no backup of G{completed}: {error}")
            unsaved = completed - (self.first if self._saved is None else self._saved)
            if unsaved >= self._options.unsaved:
                raise EndOfSessionError(
                    f"{unsaved} generations are only on this machine. They are safe in "
                    f"{self._options.run} as long as it exists. Repair the storage, and resume here"
                ) from error
            return
        self._saved, self._saved_head = completed, self.run.store.head.id
        if done is None:
            return
        seconds = self.clock.elapsed - begin
        self.log(f"  backup {done.receipt.id}: {done.bytes / 2**20:,.0f} MiB in {seconds:.0f} s")
        for warning in done.warnings:
            self.log(f"  WARNING: {warning}")
        self._copy_reports()
        self.log.copy(self.backups.directory)

    def _copy_reports(self) -> None:
        """Copy new reports of the evaluation for people. The backups have them anyway."""
        source, target = self.run.store.directory / REPORTS, self.backups.directory / "reports"
        for one in sorted(source.iterdir()) if source.is_dir() else []:
            try:
                if one.is_dir() and not (target / one.name / "manifest.json").exists():
                    shutil.copytree(one, target / one.name, dirs_exist_ok=True)
            except OSError as error:
                self.log(f"  WARNING: the report {one.name} was not copied: {error}")

    def evaluate(self) -> bool:
        """Play what is pending while there is time, and return whether nothing is left."""
        pending = len(self.run.control.pending)
        done = self.run.evaluate(lambda: self.reason_to_hurry() is None)
        if pending:
            self.log(
                f"  evaluation at G{self.run.completed}: {done.played} of {pending} pairs of games "
                f"in {sum(done.seconds.values()):.0f} s"
            )
        for warning in done.warnings:
            self.log(f"  WARNING: {warning}")
        if done.played or done.reports:
            self.save()
        return not done.pending

    def _cost(self) -> str:
        units = self.limits.estimated_units(self.clock.elapsed)
        hours = f"{self.clock.elapsed / 3600:.2f} h"
        return hours if units is None else f"{hours}, about {units:.1f} units"

    def work(self) -> None:
        """Complete generations until a limit is reached."""
        run = self.run
        assert run.evaluation is not None
        self.log(f"run {run.config.run}, seed {run.config.seed}, {run.config.identity()[:16]}")
        self.log(f"evaluation {run.evaluation.definition.name}, limit {run.evaluation.limit}")
        self.log(f"made with {json.dumps(self._about)}")
        self.log(f"precision {json.dumps(describe_precision(run.population.device))}")
        for note in run.notes:
            self.log(f"  note: {note}")
        self.log(f"completed: {self.first}, target of this session: {self.limits.target}")
        run.require_space(
            self.limits.end(self.first, self.first, run.evaluation.limit) - self.first
        )
        self.save()
        reason = None if self.evaluate() else (self.reason_to_hurry() or "games are pending")
        while reason is None and (reason := self.reason_to_end()) is None:
            begin = self.clock.elapsed
            done = run.run_generation()
            self.log(describe(done.report.to_dict()))
            for warning in done.published.warnings:
                self.log(f"  WARNING: {warning}")
            if run.completed % self._options.every == 0:
                self.save()
            self.clock.add(self.clock.elapsed - begin)
            if not self.evaluate():
                reason = self.reason_to_hurry() or "games are pending"
            self.log(f"  G{run.completed} after {self._cost()} of this session")
        if not self.is_saved:
            self.save()
        made = run.completed - self.first
        self.log(f"the session ends: {reason}")
        self.log(f"G{run.completed}, {made} more than before, after {self._cost()}")
        if not self.is_saved:
            raise EndOfSessionError(f"G{run.completed} has no backup; do not delete this machine")
        self.log.copy(self.backups.directory)


def stop_files(options: argparse.Namespace) -> tuple[Path, ...]:
    """Return the files that ask for the end. The local one is seen at once."""
    return options.backups / STOP, options.run.with_name(f"{options.run.name}.{STOP}")


def session_file(options: argparse.Namespace) -> Path:
    """Return the file that remembers the last session of this machine."""
    return Path(options.run.with_name(f"{options.run.name}.session"))


def acquire(lease: Lease, options: argparse.Namespace, *, is_locked: bool) -> None:
    """Become the only session that writes backups.

    If this process holds the lock of the local run, the last session of this machine has ended,
    whatever its lease says.
    """
    path, holder = session_file(options), lease.holder()
    is_own = is_locked and holder is not None and path.exists() and path.read_text() == holder[0]
    lease.acquire(take_over=options.take_over or is_own)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(lease.session)


def carry_out(run: ManagedRun, backups: Backups, lease: Lease, options: argparse.Namespace) -> None:
    """Do the work of a session, and close everything whatever happens."""
    logs = options.run.parent / f"{options.run.name}.logs"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    log = Log(logs / f"{stamp}-{lease.session}.txt")
    session = Session(run, backups, lease, options, log)
    usual = {one: signal.signal(one, session.interrupt) for one in (signal.SIGINT, signal.SIGTERM)}
    try:
        session.work()
    except BaseException as error:
        log(f"the session failed: {type(error).__name__}: {error}")
        if not isinstance(error, (ForeignBackupError, LeaseLostError)):
            log.copy(backups.directory)
        raise
    finally:
        for one, handler in usual.items():
            signal.signal(one, handler)
        run.close()


def start(options: argparse.Namespace) -> None:
    """Begin a new run. Refuses if there is a run or a backup already."""
    require_ignored(options.run)
    backups, lease = Backups(options.backups), Lease(options.backups)
    advice = "Use resume to go on with it, or other directories for another run"
    if options.run.exists():
        raise SystemExit(f"there is a run in {options.run} already. {advice}")
    if not backups.is_empty():
        raise SystemExit(f"there are backups in {options.backups} already. {advice}")
    require_same_source(backups, options)
    device = usable_device(options.device)
    make, protocol = CONFIGURATIONS[options.config]
    config = make(seed=options.seed, run=options.config, label=options.config)
    evaluation = RunEvaluation(protocol(seed=1, device=device.type), LIMIT)
    if options.reference is None:
        print("NOT COMPARED with the run.json of an earlier run, as you asked")
    else:
        wrong = compare_reference(
            loads(options.reference.read_bytes(), str(options.reference)), config, evaluation
        )
        if wrong:
            raise SystemExit("\n  ".join(["this would be another experiment:", *wrong]))
        print(f"equal to {options.reference} apart from the seed and the device")
    with lease:
        acquire(lease, options, is_locked=False)
        if not backups.is_empty():
            raise SystemExit("another session has begun this run in the meantime")
        clear_stops(options)
        # As in checkpoint_run.py: no part of a run uses these today.
        random.seed(config.seed)
        np.random.seed(config.seed % 2**32)  # noqa: NPY002
        torch.manual_seed(config.seed)
        run = ManagedRun.create(
            options.run, config, device, workers=options.workers, evaluation=evaluation
        )
        carry_out(run, backups, lease, options)


def resume(options: argparse.Namespace) -> None:
    """Go on with the run on this machine, or with its newest complete backup."""
    require_ignored(options.run)
    backups, lease = Backups(options.backups), Lease(options.backups)
    is_local = options.run.exists()
    if not is_local and backups.is_empty():
        raise SystemExit(
            f"there is neither a run in {options.run} nor a backup in {options.backups}. Look "
            "whether the storage is connected. Only if this is a new run, use start"
        )
    if is_local and options.backup:
        raise SystemExit(f"--backup would replace {options.run}; move that directory away first")
    require_same_source(backups, options)
    device = usable_device(options.device)
    with lease:
        if is_local:
            run = ManagedRun.resume(options.run, device, workers=options.workers)
            try:
                acquire(lease, options, is_locked=True)
                skipped = backups.attach(run.store)
            except BaseException:
                run.close()
                raise
        else:
            acquire(lease, options, is_locked=False)
            restored = backups.restore(options.run, options.backup)
            skipped = restored.skipped
            print(f"restored G{restored.receipt.completed} from {restored.receipt.id}")
            run = ManagedRun.resume(options.run, device, workers=options.workers)
        for name, why in skipped.items():
            print(f"  WARNING: {name} was not used: {why}")
        clear_stops(options)
        carry_out(run, backups, lease, options)


def clear_stops(options: argparse.Namespace) -> None:
    """Forget that somebody wanted an earlier session to end."""
    for path in stop_files(options):
        path.unlink(missing_ok=True)


def status(options: argparse.Namespace) -> None:
    """Describe the backups, and change nothing."""
    backups = Backups(options.backups)
    receipts, damaged = backups.scan()
    holder = Lease(options.backups).holder()
    if holder is not None:
        print(f"session {holder[0]} was active {max(holder[1], 0):.0f} s ago")
    print(f"{len(receipts)} backups, {backups.size() / 2**20:,.0f} MiB")
    problems = dict(damaged)
    for one in receipts:
        text = "receipt is right"
        if options.check:
            problem = backups.check(one)
            text = problem or "complete"
            if problem:
                problems[one.id] = problem
        print(f"  G{one.completed} {one.id}, {one.created}, {one.about.get('gpu')}: {text}")
    for name, why in damaged.items():
        print(f"  damaged: {name}: {why}")
    if problems or not receipts:
        raise SystemExit(1)


def stop(options: argparse.Namespace) -> None:
    """Ask the active session to end after its generation."""
    if not options.backups.is_dir():
        raise SystemExit(f"there is no directory {options.backups}")
    (options.backups / STOP).touch()
    print("the session ends after its generation, or sooner if it plays evaluation games")


def fail(error: Exception) -> NoReturn:
    """End the program with a message."""
    raise SystemExit(f"{type(error).__name__}: {error}") from None


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, dest="command")
    for name, function in (("start", start), ("resume", resume)):
        one = commands.add_parser(name, help=function.__doc__, description=function.__doc__)
        one.set_defaults(function=function)
        one.add_argument("run", type=Path, help="a directory on the local disk")
        one.add_argument("backups", type=Path, help="a directory on storage that stays")
        one.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
        one.add_argument("--target", type=count, required=True, help="completed generations")
        one.add_argument("--hours", type=positive, required=True, help="of this session at most")
        one.add_argument("--generations", type=count, help="more generations at most")
        one.add_argument("--margin", type=positive, default=10.0, help="minutes kept for the end")
        one.add_argument("--units", type=positive, help="estimated units of this session at most")
        one.add_argument("--units-per-hour", type=positive, help="what the runtime shows")
        one.add_argument("--used", type=float, default=0.0, help="minutes before this command")
        one.add_argument("--every", type=count, default=1, help="generations between backups")
        one.add_argument("--unsaved", type=count, default=3, help="end after so many failures")
        one.add_argument("--workers", type=int, help="threads that play chess")
        one.add_argument("--take-over", action="store_true", help="the other session has ended")
        one.add_argument("--accept-revision", action="store_true", help="use other code")
        if name == "start":
            one.add_argument("--config", choices=CONFIGURATIONS, default="pilot8")
            one.add_argument("--seed", type=int, required=True)
            reference = one.add_mutually_exclusive_group(required=True)
            reference.add_argument("--reference", type=Path, help="run.json of an earlier run")
            reference.add_argument("--without-reference", action="store_true")
        else:
            one.add_argument("--backup", metavar="ID", help="this backup, and give up all others")
    look = commands.add_parser("status", help=status.__doc__, description=status.__doc__)
    look.add_argument("--check", action="store_true", help="read all files, which takes minutes")
    look.set_defaults(function=status)
    end = commands.add_parser("stop", help=stop.__doc__, description=stop.__doc__)
    end.set_defaults(function=stop)
    for one in (look, end):
        one.add_argument("backups", type=Path)

    options = parser.parse_args()
    options.backups = options.backups.resolve()
    if "run" in options:
        options.run = options.run.resolve()
        if options.run.is_relative_to(options.backups) or options.backups.is_relative_to(
            options.run
        ):
            parser.error("the run and its backups need different directories")
        if not (math.isfinite(options.used) and options.used >= 0):
            parser.error("--used must be a number of minutes")
        try:
            options.limits = Limits(
                target=options.target,
                hours=options.hours,
                generations=options.generations,
                margin=options.margin,
                units=options.units,
                units_per_hour=options.units_per_hour,
                used=options.used,
            )
        except ValueError as error:
            parser.error(str(error))
    try:
        options.function(options)
    except KeyboardInterrupt:
        print("interrupted; everything that was published is safe on this machine", file=sys.stderr)
        raise SystemExit(130) from None
    except (
        BackupError,
        BusyError,
        ControlError,
        EndOfSessionError,
        LeaseLostError,
        PublicationError,
        StateError,
        OSError,
    ) as error:
        fail(error)
    finally:
        if hasattr(os, "sync"):
            os.sync()


if __name__ == "__main__":
    main()
