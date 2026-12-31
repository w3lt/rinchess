"""The small immutable records that say what was published."""

import json
import re
from dataclasses import dataclass
from typing import Any

from rinchess_rl.checkpoint.control import Control, Fixture
from rinchess_rl.checkpoint.files import sha256_of
from rinchess_rl.strict import StateError, dumps, loads, record, versions

COMMIT_FORMAT = "rinchess-run-commit"
COMMIT_VERSION = 1
HEAD_FORMAT = "rinchess-run-head"
HEAD_VERSION = 1

IDENTIFIER = re.compile(r"[sce]\d{8}-[0-9a-f]{12}")
"""The kind, a number for people, and random digits. So a new attempt never meets an old file."""
_DIGEST = re.compile(r"[0-9a-f]{64}")
KINDS = ("new", "fork", "recovery", "generation", "result", "stop", "clear", "pin")
"""What a commit can be about. The first three begin a run."""
INITIAL = KINDS[:3]


@dataclass(frozen=True, slots=True)
class Reference:
    """Something immutable, by its name and the hash of its record."""

    id: str
    sha256: str

    def __post_init__(self) -> None:
        """Reject names that could be paths."""
        if not IDENTIFIER.fullmatch(self.id) or not _DIGEST.fullmatch(self.sha256):
            raise StateError(f"{self.id!r} is no reference"[:200])

    def to_record(self) -> dict[str, str]:
        """Return plain data for ``from_record``."""
        return {"id": self.id, "sha256": self.sha256}

    @classmethod
    def from_record(cls, value: Any) -> "Reference":
        """Read the result of ``to_record``. Raises ``StateError``."""
        return cls(**record(value, "a reference", id=str, sha256=str))


@dataclass(frozen=True, slots=True)
class Event:
    """What happened. The rest of it is in a file with the name of the commit."""

    id: str
    """The same for every attempt to do the same thing."""
    kind: str
    sha256: str
    """Of the file."""
    bytes: int
    fixture: Fixture | None = None
    """What a result is about."""
    result: str | None = None
    """The hash of the result alone, to compare it with that of another attempt."""


@dataclass(frozen=True, slots=True)
class Commit:
    """One published step of a run. It names everything that is valid after it."""

    id: str
    sequence: int
    parent: Reference | None
    run: str
    identity: str
    """The hash of ``run.json``."""
    completed: int
    """The number of completed generations, which is also the number of the next one."""
    snapshot: Reference
    export: Reference | None
    """The agents that were exported at this boundary."""
    event: Event
    control: Control
    created: str

    @property
    def snapshot_id(self) -> str:
        """The name of the snapshot."""
        return self.snapshot.id

    @property
    def generation(self) -> int | None:
        """The last completed generation, by its internal number."""
        return self.completed - 1 if self.completed else None

    def to_bytes(self) -> bytes:
        """Return the content of the file."""
        event = self.event
        return dumps(
            {
                "format": COMMIT_FORMAT,
                "version": COMMIT_VERSION,
                "id": self.id,
                "sequence": self.sequence,
                "parent": None if self.parent is None else self.parent.to_record(),
                "run": self.run,
                "identity": self.identity,
                "completed": self.completed,
                "generation": self.generation,
                "snapshot": self.snapshot.to_record(),
                "export": None if self.export is None else self.export.to_record(),
                "event": {
                    "id": event.id,
                    "kind": event.kind,
                    "sha256": event.sha256,
                    "bytes": event.bytes,
                    "fixture": None if event.fixture is None else event.fixture.to_record(),
                    "result": event.result,
                },
                "control": self.control.to_record(),
                "created": self.created,
            }
        )

    def reference(self) -> Reference:
        """Return the name and the hash of the file."""
        return Reference(self.id, sha256_of(self.to_bytes()))

    @classmethod
    def from_bytes(cls, data: bytes) -> "Commit":
        """Read the result of ``to_bytes``. Raises ``StateError`` for anything else."""
        optional = (dict, type(None))
        found = record(
            loads(data, "a commit"),
            "a commit",
            **dict.fromkeys(("format", "id", "run", "identity", "created"), str),
            **dict.fromkeys(("version", "sequence", "completed"), int),
            **dict.fromkeys(("snapshot", "event", "control"), dict),
            parent=optional,
            export=optional,
            generation=(int, type(None)),
        )
        versions(found, "a commit", format=COMMIT_FORMAT, version=COMMIT_VERSION)
        event = record(
            found["event"],
            "an event",
            id=str,
            kind=str,
            sha256=str,
            bytes=int,
            fixture=optional,
            result=(str, type(None)),
        )
        commit = cls(
            id=found["id"],
            sequence=found["sequence"],
            parent=None if found["parent"] is None else Reference.from_record(found["parent"]),
            run=found["run"],
            identity=found["identity"],
            completed=found["completed"],
            snapshot=Reference.from_record(found["snapshot"]),
            export=None if found["export"] is None else Reference.from_record(found["export"]),
            event=Event(
                id=event["id"],
                kind=event["kind"],
                sha256=event["sha256"],
                bytes=event["bytes"],
                fixture=None if event["fixture"] is None else Fixture.from_record(event["fixture"]),
                result=event["result"],
            ),
            control=Control.from_record(found["control"]),
            created=found["created"],
        )
        commit._check()
        if commit.to_bytes() != data:
            raise StateError(f"{commit.id} is not written in the usual way")
        return commit

    def _check(self) -> None:
        event = self.event
        is_first = self.sequence == 0
        rules = {
            "its name": IDENTIFIER.fullmatch(self.id) is not None and self.id[0] == "c",
            "its counts": min(self.sequence, self.completed, event.bytes) >= 0,
            "its parent": is_first == (self.parent is None) == (event.kind in INITIAL),
            "its event": event.kind in KINDS and _DIGEST.fullmatch(event.sha256) is not None,
            "its result": (event.kind == "result")
            == (event.fixture is not None)
            == (event.result is not None),
            "its hashes": _DIGEST.fullmatch(self.identity) is not None,
        }
        if wrong := [name for name, is_right in rules.items() if not is_right]:
            raise StateError(f"the commit {self.id!r} is impossible: {wrong}"[:300])


def result_event(branch: str, fixture: Fixture) -> str:
    """Return the name of the event with the result of a fixture.

    It is compact ASCII JSON like the keys of random numbers, because the evaluation chooses the
    parts and may use any separator in them. Different fixtures never get the same name.
    """
    parts = (branch, "result", fixture.snapshot, fixture.definition, fixture.fixture)
    return json.dumps(parts, separators=(",", ":"))


def follows(child: Commit, parent: Commit) -> None:
    """Raise ``StateError`` unless a commit can come right after another one."""
    is_generation = child.event.kind == "generation"
    rules = {
        "sequence": child.sequence == parent.sequence + 1,
        "run": (child.run, child.identity) == (parent.run, parent.identity),
        "count": child.completed == parent.completed + is_generation,
        "snapshot": is_generation or child.snapshot == parent.snapshot,
        "export": is_generation or child.export is None,
    }
    if wrong := [name for name, is_right in rules.items() if not is_right]:
        raise StateError(f"{child.id} does not follow {parent.id}: {wrong}")


def head_bytes(commit: Reference) -> bytes:
    """Return the content of ``HEAD``."""
    return dumps({"format": HEAD_FORMAT, "version": HEAD_VERSION, **commit.to_record()})


def parse_head(data: bytes) -> Reference:
    """Read ``HEAD``. Raises ``StateError``."""
    found = record(loads(data, "HEAD"), "HEAD", format=str, version=int, id=str, sha256=str)
    versions(found, "HEAD", format=HEAD_FORMAT, version=HEAD_VERSION)
    return Reference(found["id"], found["sha256"])
