"""What a run has published, read from its directory without an open store.

Every function here only reads, and raises ``StateError`` for anything that is damaged. ``store``
describes the directory.
"""

import os
from pathlib import Path
from typing import Any

from rinchess_rl.checkpoint.control import Fixture
from rinchess_rl.checkpoint.files import (
    FileInfo,
    Lock,
    read_file,
    sha256_of,
)
from rinchess_rl.checkpoint.records import (
    INITIAL,
    Commit,
    Reference,
    follows,
    parse_head,
)
from rinchess_rl.strict import StateError, items, loads, record

SMALL = 4 << 20
"""The largest commit, identity, or ``HEAD``."""
EVENT_LIMIT = 64 << 20
"""The largest event."""

IDENTITY = "run.json"
HEAD = "HEAD"
SUMMARY = "generations.jsonl"
DIRECTORIES = ("commits", "events", "snapshots", "exports", "staging")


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
    if links := [name for name in DIRECTORIES if (directory / name).is_symlink()]:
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
    return found, sha256_of(data)


def read_commit(directory: Path, reference: Reference) -> Commit:
    """Return a commit whose hash is known. Raises ``StateError``."""
    data = read_file(directory / "commits" / f"{reference.id}.json", SMALL)
    if sha256_of(data) != reference.sha256:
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
