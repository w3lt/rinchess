"""The snapshots from which a run could go on, also if ``HEAD`` is damaged."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rinchess_rl.checkpoint.bundle import check_bundle
from rinchess_rl.checkpoint.files import names_in, read_file
from rinchess_rl.checkpoint.history import SMALL, read_history, reader_lock, require_run
from rinchess_rl.checkpoint.records import Commit, Reference
from rinchess_rl.strict import StateError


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
