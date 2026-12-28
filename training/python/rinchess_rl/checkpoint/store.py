"""The directory of a run: one writer, immutable records, and one name for what is valid.

    run.json          what the run is, written once
    HEAD              the commit that is valid, replaced atomically
    commits/<id>.json what each step published, with the hash of the one before it
    events/<id>.json  reports and results, one for each commit
    snapshots/<id>/   complete states
    exports/<id>/     agents for inference, never removed
    staging/          what is not finished
    generations.jsonl a copy of all reports for people, made again whenever it is wrong

**Replacing ``HEAD`` is the only publication.** A complete snapshot or commit that ``HEAD`` does
not lead to means nothing, whatever its name or its time. The store knows nothing about chess,
networks, or random numbers of a run.
"""

import hashlib
import json
import os
import secrets
import shutil
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from rinchess_rl.checkpoint.bundle import Draft, check_bundle, read_manifest, write_bundle
from rinchess_rl.checkpoint.control import ConflictError, Control, ControlError, Fixture
from rinchess_rl.checkpoint.files import (
    BusyError,
    FileInfo,
    Lock,
    names_in,
    read_file,
    sync,
    sync_directory,
    write_new,
)
from rinchess_rl.checkpoint.records import (
    INITIAL,
    Commit,
    Event,
    Reference,
    follows,
    head_bytes,
    parse_head,
    result_event,
)
from rinchess_rl.checkpoint.retention import retained
from rinchess_rl.strict import StateError, dumps, items, loads, record

RESERVE = 256 << 20
"""Bytes that a commit leaves free on the disk."""
SMALL = 4 << 20
"""The largest commit, identity, or ``HEAD``."""
EVENT_LIMIT = 64 << 20

IDENTITY = "run.json"
HEAD = "HEAD"
SUMMARY = "generations.jsonl"
CARRIED = "carried"
"""The part of the first event with the exports and results that came from a source."""
_DIRECTORIES = ("commits", "events", "snapshots", "exports", "staging")


class PublicationError(RuntimeError):
    """A step was not published. ``HEAD`` is as before, and this session has ended."""


class UncertainPublicationError(PublicationError):
    """``HEAD`` names the new step, but it may not survive a loss of power.

    This session has ended. Whoever opens the run again sees one of both steps as a whole.
    """


class NoSpaceError(PublicationError):
    """There is not enough space on the disk, so nothing was written."""


@dataclass(frozen=True, slots=True)
class Published:
    """A step that is durable."""

    commit: Commit
    warnings: tuple[str, ...]
    """What failed afterwards. It can be done again at any time."""


@dataclass(frozen=True, slots=True)
class StoredResult:
    """The content of a published result."""

    fixture: Fixture
    result: Any
    stop: str | None
    telemetry: Any
    """What it took, which does not belong to the result, or ``None``."""
    created: str
    """When it was published first, in UTC."""

    def to_record(self) -> dict[str, Any]:
        """Return plain data for ``from_record``."""
        return {
            "fixture": self.fixture.to_record(),
            "result": self.result,
            "stop": self.stop,
            "telemetry": self.telemetry,
            "created": self.created,
        }

    @classmethod
    def from_record(cls, value: Any) -> Self:
        """Read the result of ``to_record``. Raises ``StateError``."""
        if type(value) is not dict or value.keys() != set(cls.__slots__):
            raise StateError("a result that was carried is damaged")
        return cls(**{**value, "fixture": Fixture.from_record(value["fixture"])})


def new_id(kind: str, number: int) -> str:
    """Return a new name. Its digits come from the system and from no generator of a run."""
    return f"{kind}{number:08d}-{secrets.token_hex(6)}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunStore:
    """An open directory of a run. Use it as a context manager."""

    def __init__(
        self,
        directory: Path,
        identity: dict[str, Any],
        digest: str,
        history: list[Commit],
        locks: list[Lock],
        *,
        is_writer: bool,
        reserve: int = RESERVE,
        step: Callable[[str], None] = lambda _: None,
    ) -> None:
        """Use ``create``, ``open``, or ``read`` instead."""
        self.directory = directory
        self.identity = identity
        self.digest = digest
        self.reserve = reserve
        self._history = history
        self._locks = locks
        self._is_writer = is_writer
        self._step = step
        """Called with a name after each step of a publication. Tests fail or end here."""
        self._admit: Callable[[Fixture, Any], object] | None = None
        """Raises ``StateError`` for a result that is wrong. Only an evaluated run needs it."""
        self._problem: str | None = None
        self._results = self._known_results()
        self._carried_content: dict[str, list[Any]] | None = None

    # Opening

    @classmethod
    def create(cls, directory: Path, identity: dict[str, Any], **options: Any) -> Self:
        """Take an empty or absent directory for a new run, which has no commit yet."""
        directory.mkdir(parents=True, exist_ok=True)
        lock = _writer_lock(directory)
        try:
            if any(directory.iterdir()):
                raise StateError(f"{directory} is not empty, and a new run needs a new place")
            for name in _DIRECTORIES:
                (directory / name).mkdir()
            info = write_new(directory / IDENTITY, [dumps(identity)])
            sync_directory(directory)
            sync_directory(directory.parent)
        except BaseException:
            lock.release()
            raise
        return cls(directory, identity, info.sha256, [], [lock], is_writer=True, **options)

    @classmethod
    def open(cls, directory: Path, **options: Any) -> Self:
        """Open a run to go on with it. Raises ``BusyError`` if somebody else does."""
        require_run(directory)
        lock = _writer_lock(directory)
        try:
            identity, digest, history = read_history(directory)
            # If the last session ended before it knew that HEAD is durable, make sure of it now.
            for name in ("commits", "events", "snapshots", "exports"):
                sync_directory(directory / name)
            descriptor = os.open(directory / HEAD, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                sync(descriptor)
            finally:
                os.close(descriptor)
            sync_directory(directory)
        except BaseException:
            lock.release()
            raise
        return cls(directory, identity, digest, history, [lock], is_writer=True, **options)

    @classmethod
    def read(cls, directory: Path) -> Self:
        """Open a run without changing it, also while it is written.

        Snapshots that exist now are not removed until this is closed.
        """
        require_run(directory)
        lock = reader_lock(directory)
        try:
            identity, digest, history = read_history(directory)
        except BaseException:
            lock.release()
            raise
        return cls(directory, identity, digest, history, [lock], is_writer=False)

    def close(self) -> None:
        """Let others use the run."""
        for lock in self._locks:
            lock.release()
        self._problem = self._problem or "it was closed"

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    # Looking

    @property
    def history(self) -> tuple[Commit, ...]:
        """All published commits, from the first one on."""
        return tuple(self._history)

    @property
    def head(self) -> Commit:
        """The commit that is valid."""
        if not self._history:
            raise StateError("nothing was published yet")
        return self._history[-1]

    def leftovers(self) -> list[str]:
        """Return what earlier attempts left. It means nothing, and nobody removes it."""
        known = {one.snapshot.id for one in self._history}
        known |= {one.id for one in self.exported().values()}
        return [
            f"{place}/{name}"
            for place in ("snapshots", "exports", "staging")
            for name in sorted(names_in(self.directory / place) - known)
        ]

    def snapshot(self, reference: Reference) -> Path:
        """Return the directory of a snapshot."""
        return self.directory / "snapshots" / reference.id

    def export(self, reference: Reference) -> Path:
        """Return the directory of an export."""
        return self.directory / "exports" / reference.id

    def exported(self) -> dict[int, Reference]:
        """Return all sets of exports by their completed generations, also those of a source."""
        found = {
            row["completed"]: Reference.from_record(row["export"])
            for row in self._carried()["exports"]
        }
        return found | {
            one.completed: one.export for one in self._history if one.export is not None
        }

    def stored_results(self, fixtures: Container[Fixture]) -> dict[Fixture, StoredResult]:
        """Return the content of some results that this directory has, in their order.

        The content of others may only be known by its hash, after a recovery.
        """
        found = {}
        for row in self._carried()["results"]:
            one = StoredResult.from_record(row)
            if self._results.get(one.fixture) != _result_digest(one.result, one.stop):
                raise StateError(f"the carried result of {one.fixture} is another one")
            if one.fixture in fixtures:
                found[one.fixture] = one
        for commit in self._history:
            fixture = commit.event.fixture
            if fixture is None or fixture not in fixtures:
                continue
            content = self.event(commit)
            one = StoredResult(
                fixture,
                content["result"],
                content["stop"],
                content.get("telemetry"),
                commit.created,
            )
            if commit.event.result != _result_digest(one.result, one.stop):
                raise StateError(f"the result of {fixture} has another hash than its commit")
            found[fixture] = one
        return found

    def with_content(self) -> set[Fixture]:
        """Return the results whose content this directory has, and not only the hash."""
        found = {Fixture.from_record(row["fixture"]) for row in self._carried()["results"]}
        return found | {one.event.fixture for one in self._history if one.event.fixture is not None}

    def _carried(self) -> dict[str, list[Any]]:
        """Return what a recovery or a fork took from its source, besides the state."""
        if self._carried_content is None:
            content = {}
            if self._history and self._history[0].event.kind in INITIAL[1:]:
                content = self.event(self._history[0]).get(CARRIED, {})
            self._carried_content = {
                name: items(content.get(name, []), f"carried {name}", dict)
                for name in ("exports", "results")
            }
        return self._carried_content

    def event(self, commit: Commit) -> Any:
        """Return the content of an event. Raises ``StateError``."""
        return read_event(self.directory, commit)

    def results(self) -> dict[Fixture, str]:
        """Return the hash of the result of each completed fixture."""
        return dict(self._results)

    def _known_results(self) -> dict[Fixture, str]:
        found: dict[Fixture, str] = {}
        for commit in self._history:
            if commit.event.kind == "recovery":
                found |= inherited_results(self.event(commit))
            elif commit.event.fixture is not None and commit.event.result is not None:
                found[commit.event.fixture] = commit.event.result
        return found

    # Publishing

    def _publish(
        self,
        *,
        kind: str,
        event_id: str,
        content: Any,
        control: Control,
        completed: int | None = None,
        snapshot: Draft | None = None,
        export: Draft | None = None,
        carried: Sequence[Draft] = (),
        fixture: Fixture | None = None,
        result: str | None = None,
    ) -> Published:
        """Publish one step completely or not at all, without asking whether it is right.

        Only for this package, which checks first. All others use ``ManagedRun``, or
        ``record_result`` and the decisions below.

        ``carried`` are exports of a source, which the content has to name.

        Without a snapshot, the step is about the snapshot of the last one. After any failure,
        the session has ended, and the run has to be opened again.
        """
        self.require_writer()
        parent = self._history[-1] if self._history else None
        if any(one.event.id == event_id for one in self._history):
            raise ControlError(f"{event_id} was already published")
        if snapshot is None and parent is None:
            raise StateError("the first commit needs a snapshot")
        event_data = dumps(content)
        written = sum(one.bytes() for one in (snapshot, export, *carried) if one)
        written += len(event_data)
        self.require_space(written)
        commit: Commit | None = None
        is_replacing = False
        try:
            self._require_head(parent)
            self._step("begin")
            references = {}
            for name, draft in (("snapshots", snapshot), ("exports", export)):
                if draft is not None:
                    references[name] = self._place(name, draft)
            for draft in carried:
                self._place("exports", draft)
            number = 0 if parent is None else parent.sequence + 1
            count = completed if completed is not None else (parent.completed if parent else 0)
            name = new_id("c", number)
            event = self._write_small("events", name, event_data)
            self._step("event")
            assert parent is not None or snapshot is not None
            commit = Commit(
                id=name,
                sequence=number,
                parent=None if parent is None else parent.reference(),
                run=self.identity["run"],
                identity=self.digest,
                completed=count,
                snapshot=references["snapshots"] if parent is None or snapshot else parent.snapshot,
                export=references.get("exports"),
                event=Event(event_id, kind, event.sha256, event.bytes, fixture, result),
                control=control,
                created=_now(),
            )
            commit = Commit.from_bytes(commit.to_bytes())
            if parent is not None:
                follows(commit, parent)
            self._write_small("commits", name, commit.to_bytes())
            self._step("commit")
            staged = self.directory / "staging" / f"HEAD-{name}"
            write_new(staged, [head_bytes(commit.reference())])
            self._step("head written")
            is_replacing = True
            os.replace(staged, self.directory / HEAD)
            self._step("head replaced")
            sync_directory(self.directory)
        except BaseException as error:
            self._fail(error, parent, commit if is_replacing else None)
            raise AssertionError("unreachable") from None
        self._history.append(commit)
        if fixture is not None and result is not None:
            self._results[fixture] = result
        self._step("published")
        # A result adds no report. The summary of a long run is large, and one round has hundreds
        # of results, so reading it after each of them would take longer than the games.
        return Published(commit, tuple(self.tidy(has_reports=kind != "result")))

    def _place(self, kind: str, draft: Draft) -> Reference:
        """Write and check a bundle, and give it its final name."""
        staged = self.directory / "staging" / draft.id
        if os.path.lexists(staged):
            raise StateError(f"{staged.name} exists already")
        try:
            reference = write_bundle(staged, draft, self._step)
            (draft.check or check_bundle)(staged, reference)
            self._step(f"{kind} verified")
            sync_directory(staged.parent)
        except Exception:
            shutil.rmtree(staged, ignore_errors=True)  # Written by this call, so it is known.
            raise
        target = self.directory / kind / draft.id
        if os.path.lexists(target):
            raise StateError(f"{target.name} exists already")
        os.rename(staged, target)
        self._step(f"{kind} renamed")
        sync_directory(target.parent)
        sync_directory(staged.parent)
        return reference

    def _write_small(self, kind: str, name: str, data: bytes) -> FileInfo:
        """Write a record under a temporary name first, so that no half of one has its name."""
        staged = self.directory / "staging" / f"{kind}-{name}.json"
        info = write_new(staged, [data])
        read_file(staged, EVENT_LIMIT, info)
        os.rename(staged, self.directory / kind / f"{name}.json")
        sync_directory(self.directory / kind)
        return info

    def _fail(self, error: BaseException, parent: Commit | None, tried: Commit | None) -> None:
        """End the session, find out which step survived, and raise."""
        self._problem = f"a publication failed: {type(error).__name__}: {error}"
        old = "nothing" if parent is None else parent.id
        if tried is None:
            if isinstance(error, Exception):
                raise PublicationError(f"{error}; {old} is still valid") from error
            raise error
        try:
            found = parse_head(read_file(self.directory / HEAD, SMALL))
        except StateError as problem:
            raise UncertainPublicationError(
                f"{error}; HEAD cannot be read any more: {problem}"
            ) from error
        if found != tried.reference():
            if isinstance(error, Exception):
                raise PublicationError(f"{error}; {old} is still valid") from error
            raise error
        raise UncertainPublicationError(
            f"{type(error).__name__}: {error}; HEAD names {tried.id}, but that may not be "
            "durable. Open the run again"
        ) from error

    def require_writer(self) -> None:
        """Raise an exception unless this session may publish something."""
        if not self._is_writer:
            raise StateError("this run was opened for reading")
        if self._problem is not None:
            raise PublicationError(f"this session has ended: {self._problem}")

    def _require_head(self, expected: Commit | None) -> None:
        """Raise ``StateError`` if anybody else has published something, in spite of the lock."""
        path = self.directory / HEAD
        if expected is None:
            if os.path.lexists(path):
                raise StateError("there is a HEAD already")
        elif parse_head(read_file(path, SMALL)) != expected.reference():
            raise StateError(f"HEAD does not name {expected.id} any more")

    def require_space(self, needed: int) -> None:
        """Raise ``NoSpaceError`` unless so many bytes fit and leave the reserve."""
        free = shutil.disk_usage(self.directory).free
        if free < needed + self.reserve:
            raise NoSpaceError(
                f"{needed:,} bytes and a reserve of {self.reserve:,} are needed, "
                f"but only {free:,} are free. Nothing was written or removed"
            )

    # Control

    def record_result(
        self,
        fixture: Fixture,
        content: Any,
        *,
        stop: str | None = None,
        telemetry: Any = None,
    ) -> Published | None:
        """Publish the result of a pending fixture, and perhaps a decision to stop, as one step.

        ``telemetry`` is stored next to it. It may differ when somebody tries again.

        Returns ``None`` if exactly this result is already there, with the same decision.
        Another one for the same fixture is a ``ConflictError``: what was published first counts,
        whoever tries again.

        In a run with an evaluation, ``ManagedRun`` checks the content before anything is
        published, and without it there are no results. In all others, the content can be anything.
        """
        self.require_writer()
        # The decision is a part of it: a retry with another one must not be ignored.
        result = _result_digest(content, stop)
        if fixture in self._results:
            if self._results[fixture] == result:
                return None
            raise ConflictError(f"{fixture} has another result already")
        control = self.head.control
        if fixture not in control.pending:
            raise ControlError(f"{fixture} is not pending")
        control = control.without(fixture)
        if stop is not None:
            control = _stopped(control, stop)
        if "evaluation" in self.identity:
            if self._admit is None:
                raise StateError("an evaluated run only takes results through ManagedRun")
            self._admit(fixture, content)
        event = {"fixture": fixture.to_record(), "result": content, "stop": stop}
        if telemetry is not None:
            event["telemetry"] = telemetry
        return self._publish(
            kind="result",
            event_id=result_event(self.branch, fixture),
            content=event,
            control=control,
            fixture=fixture,
            result=result,
        )

    def stop(self, reason: str) -> Published:
        """Publish that the run must not go on."""
        return self._decide("stop", reason, _stopped(self.head.control, reason))

    def clear_stop(self, reason: str) -> Published:
        """Publish that a stopped run may go on. The decision to stop stays in the history."""
        control = self.head.control
        if control.stop is None:
            raise ControlError("the run is not stopped")
        return self._decide("clear", reason, Control(control.pending, None, control.pins))

    def pin(self, snapshot: str, reason: str | None) -> Published:
        """Keep a snapshot as long as it is pinned. ``None`` removes the pin."""
        control = self.head.control
        pins = {name: text for name, text in control.pins.items() if name != snapshot}
        if reason is not None:
            known = [one.snapshot for one in self._history if one.snapshot.id == snapshot]
            if not known:
                raise ControlError(f"{snapshot} was never published")
            check_bundle(self.snapshot(known[0]), known[0])
            pins[snapshot] = reason
        elif snapshot not in control.pins:
            raise ControlError(f"{snapshot} is not pinned")
        text = "unpinned" if reason is None else reason
        return self._decide("pin", text, Control(control.pending, control.stop, pins))

    def _decide(self, kind: str, reason: str, control: Control) -> Published:
        self.require_writer()
        if not reason:
            raise ControlError("a decision needs a reason")
        return self._publish(
            kind=kind,
            event_id=f"{self.branch}/{kind}/{self.head.sequence + 1}",
            content={"reason": reason, "control": control.to_record()},
            control=control,
        )

    @property
    def branch(self) -> str:
        """The name of this directory of the run, which a copy does not share."""
        name: str = self.identity["branch"]
        return name

    # Afterwards

    def retained(self) -> dict[str, list[str]]:
        """Return which snapshots must be kept, and why."""
        control = self.head.control
        return retained(self._history, control.pins, (one.snapshot for one in control.pending))

    def tidy(self, *, has_reports: bool = True) -> list[str]:
        """Do what can be done again at any time. Failures are warnings, not errors.

        Without ``has_reports``, the summary is left as it is.
        """
        warnings = []
        tasks: list[tuple[str, Callable[[], list[str] | None]]] = [("old snapshots", self.prune)]
        if has_reports:
            tasks.insert(0, ("the summary", self.write_summary))
        for name, task in tasks:
            try:
                warnings += [f"{name}: {text}" for text in task() or ()]
            except (OSError, StateError, BusyError) as error:
                warnings.append(f"{name}: {error}")
        return warnings

    def write_summary(self) -> None:
        """Bring ``generations.jsonl`` up to date: one line for each generation of this run.

        Usually one line is appended. If anything else than the last lines is missing, or a line
        is damaged, the file is made again from the events.
        """
        wanted = [one for one in self._history if one.event.kind == "generation"]
        path = self.directory / SUMMARY
        done = _summarized(path)
        names = [one.event.id for one in wanted]
        is_prefix = done is not None and done == names[: len(done)]
        first = len(done) if done is not None and is_prefix else 0
        lines = [self._summary_line(commit) for commit in wanted[first:]]
        if is_prefix:
            if lines:
                with path.open("ab") as file:
                    file.write(b"".join(lines))
            return
        staged = self.directory / "staging" / f"summary-{secrets.token_hex(6)}"
        write_new(staged, lines)
        os.replace(staged, path)
        self._step("projected")

    def _summary_line(self, commit: Commit) -> bytes:
        report = self.event(commit)["report"]["document"]
        text = {"event": commit.event.id, "commit": commit.id, **json.loads(report)}
        return json.dumps(text, allow_nan=False).encode() + b"\n"

    def prune(self) -> list[str]:
        """Remove published snapshots that no rule keeps, and return warnings.

        Nothing is removed while somebody reads the run, and nothing that this run did not
        publish. A directory first loses its name, so nobody finds a part of a snapshot.
        """
        self.require_writer()
        known = {one.snapshot.id: one.snapshot for one in self._history}
        keep = self.retained()
        place, staging = self.directory / "snapshots", self.directory / "staging"
        present = names_in(place)
        doomed = [one for name, one in known.items() if name in present and name not in keep]
        remains = [
            name
            for name in names_in(staging)
            if name.startswith("pruned-") and name.removeprefix("pruned-") in known
        ]
        if not doomed and not remains:
            return []
        head = self.head.snapshot
        read_manifest(self.snapshot(head), head)  # Never without a current one.
        try:
            lock = Lock(place, shared=False, message="somebody reads the snapshots")
        except BusyError as error:
            return [f"{error}, so {len(doomed)} old ones are kept for now"]
        warnings = []
        try:
            for one in doomed:
                try:
                    read_manifest(place / one.id, one)
                except StateError as error:
                    warnings.append(f"{one.id} is not what was published and is kept: {error}")
                    continue
                os.rename(place / one.id, staging / f"pruned-{one.id}")
                self._step("prune renamed")
                remains.append(f"pruned-{one.id}")
            sync_directory(place)
            for name in remains:
                shutil.rmtree(staging / name)
            self._step("pruned")
        finally:
            lock.release()
        return warnings


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _result_digest(content: Any, stop: str | None) -> str:
    return _digest(dumps({"result": content, "stop": stop}))


def _stopped(control: Control, reason: str) -> Control:
    if not reason:
        raise ControlError("a decision needs a reason")
    if control.stop is not None:
        raise ControlError(f"the run was stopped already: {control.stop}")
    return Control(control.pending, reason, control.pins)


def _summarized(path: Path) -> list[str] | None:
    """Return the events of a summary, or ``None`` if a line of it is damaged."""
    if not os.path.lexists(path):
        return []
    found = []
    try:
        with path.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    return None
                found.append(json.loads(line)["event"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return found


def _writer_lock(directory: Path) -> Lock:
    return Lock(directory, shared=False, message=f"another process writes to {directory}")


def reader_lock(directory: Path) -> Lock:
    """Keep the snapshots of a run, which may be damaged, from being removed."""
    message = f"old snapshots of {directory} are being removed; try again"
    return Lock(directory / "snapshots", shared=True, message=message)


def require_run(directory: Path) -> None:
    """Raise ``StateError`` with an explanation unless a directory looks like a run."""
    if directory.is_file():
        raise StateError(
            f"{directory} is a file. An exported agent has no optimizer, target network, replay "
            "memory, or random numbers, so training cannot go on from it. Name the directory of a "
            "run"
        )
    if not directory.is_dir():
        raise StateError(f"there is no run in {directory}")
    if links := [name for name in _DIRECTORIES if (directory / name).is_symlink()]:
        raise StateError(f"{links} of {directory} are links, and a run must be in one place")
    if any(os.path.lexists(directory / name) for name in (IDENTITY, HEAD, "commits")):
        return
    if any(directory.glob("*.pt")) or os.path.lexists(directory / SUMMARY):
        raise StateError(
            f"{directory} contains exported agents or reports, but no state of a run: training "
            "cannot go on from it. population_run.py writes such directories"
        )
    raise StateError(f"{directory} is no run: it has no {IDENTITY}")


def read_identity(directory: Path) -> tuple[dict[str, Any], str]:
    """Return ``run.json`` and its hash. Raises ``StateError``."""
    data = read_file(directory / IDENTITY, SMALL)
    found = loads(data, IDENTITY)
    if type(found) is not dict or any(type(found.get(n)) is not str for n in ("run", "branch")):
        raise StateError(f"{IDENTITY} names no run")
    return found, _digest(data)


def read_commit(directory: Path, reference: Reference) -> Commit:
    """Return a commit whose hash is known. Raises ``StateError``."""
    data = read_file(directory / "commits" / f"{reference.id}.json", SMALL)
    if _digest(data) != reference.sha256:
        raise StateError(f"the checksum of {reference.id} is wrong")
    commit = Commit.from_bytes(data)
    if commit.id != reference.id:
        raise StateError(f"{reference.id} contains {commit.id}")
    return commit


def read_event(directory: Path, commit: Commit) -> Any:
    """Return the content of the event of a commit. Raises ``StateError``."""
    expected = FileInfo("", commit.event.bytes, commit.event.sha256)
    path = directory / "events" / f"{commit.id}.json"
    return loads(read_file(path, EVENT_LIMIT, expected), path.name)


def inherited_results(content: Any) -> dict[Fixture, str]:
    """Return the results that a recovered run knows from its source."""
    rows = items(content.get("results"), "inherited results", dict)
    found = {}
    for row in rows:
        record(row, "an inherited result", fixture=dict, sha256=str)
        found[Fixture.from_record(row["fixture"])] = row["sha256"]
    return found


def read_history(directory: Path) -> tuple[dict[str, Any], str, list[Commit]]:
    """Follow ``HEAD`` to the first commit. Raises ``StateError`` for any gap or damage."""
    identity, digest = read_identity(directory)
    if not os.path.lexists(directory / HEAD):
        raise StateError("there is no HEAD, so it is unknown what was published last")
    reference: Reference | None = parse_head(read_file(directory / HEAD, SMALL))
    found: list[Commit] = []
    while reference is not None:
        commit = read_commit(directory, reference)
        if (commit.run, commit.identity) != (identity["run"], digest):
            raise StateError(f"{commit.id} belongs to another run")
        if found:
            follows(found[-1], commit)
        found.append(commit)
        reference = commit.parent
    if found[-1].event.kind not in INITIAL:
        raise StateError("the first commit does not begin a run")
    names = [one.event.id for one in found]
    if len(set(names)) != len(names):
        raise StateError("an event was published twice")
    return identity, digest, found[::-1]


@dataclass(frozen=True, slots=True)
class Candidate:
    """A snapshot from which a run could be recovered, and what speaks for it."""

    commit: Commit
    evidence: str
    """``published`` if ``HEAD`` or a later commit names it, or else ``ambiguous``."""
    problem: str | None
    """Why the snapshot cannot be used, or ``None`` if all of its checksums are right."""


@dataclass(frozen=True, slots=True)
class Survey:
    """Everything that can be said about a run without trusting any part of it."""

    problem: str | None
    """Why the run cannot simply go on, or ``None``."""
    candidates: Sequence[Candidate]
    """The last commit of each snapshot, from the oldest one on."""
    unpublished: Sequence[str]
    """Snapshots that no commit names. They mean nothing."""
    unfinished: Sequence[str]
    """What is left in ``staging``."""


def survey(directory: Path) -> Survey:
    """Look at all commits of a run, also if ``HEAD`` is damaged. Changes nothing.

    A commit was certainly published if ``HEAD`` leads to it or if another valid commit has its
    hash, because nothing is prepared before the step before it is published. Any other one may
    have been prepared only.
    """
    require_run(directory)
    if not (directory / "snapshots").is_dir():
        return Survey("there are no snapshots", (), (), ())
    with reader_lock(directory):
        return _survey(directory)


def _survey(directory: Path) -> Survey:
    problem = None
    published: set[Reference] = set()
    try:
        _, _, history = read_history(directory)
        published = {one.reference() for one in history}
        check_bundle(directory / "snapshots" / history[-1].snapshot.id, history[-1].snapshot)
    except StateError as error:
        problem = str(error)
    commits: dict[str, Commit] = {}
    if (directory / "commits").is_dir():
        for name in sorted(names_in(directory / "commits")):
            try:
                commit = Commit.from_bytes(read_file(directory / "commits" / name, SMALL))
            except StateError:
                continue
            if name == f"{commit.id}.json":
                commits[commit.id] = commit
    published |= {one.parent for one in commits.values() if one.parent is not None}
    last: dict[tuple[str, bool], Commit] = {}
    for commit in sorted(commits.values(), key=lambda one: one.sequence):
        last[commit.snapshot.id, commit.reference() in published] = commit
    candidates = []
    for (_, is_published), commit in last.items():
        flaw = None
        try:
            check_bundle(directory / "snapshots" / commit.snapshot.id, commit.snapshot)
        except StateError as error:
            is_there = os.path.lexists(directory / "snapshots" / commit.snapshot.id)
            flaw = str(error) if is_there else "it was removed by the rules of retention"
        evidence = "published" if is_published else "ambiguous"
        candidates.append(Candidate(commit, evidence, flaw))
    named = {one.snapshot.id for one in commits.values()}
    present = names_in(directory / "snapshots")
    staged = names_in(directory / "staging") if (directory / "staging").is_dir() else set()
    return Survey(problem, candidates, sorted(present - named), sorted(staged))
