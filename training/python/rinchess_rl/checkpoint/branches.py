"""New directories that begin with a boundary of another run, and looking at runs.

``recover`` goes back to an earlier boundary of the same run, for example because a later one is
damaged. ``fork`` begins another run with everything that its parent had learned. Both leave the
source as it is, and what they write does not depend on it any more.
"""

import copy
import hashlib
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rinchess_rl.checkpoint.bundle import (
    MANIFEST,
    MANIFEST_LIMIT,
    Draft,
    check_bundle,
    read_bundle,
    read_manifest,
)
from rinchess_rl.checkpoint.control import Control, ControlError
from rinchess_rl.checkpoint.evaluations import (
    carried_results,
    damaged_reports,
    needed_exports,
    reports_in,
    require_exports,
    verify_rounds,
)
from rinchess_rl.checkpoint.exports import draft_export
from rinchess_rl.checkpoint.files import read_file
from rinchess_rl.checkpoint.records import Commit, Reference
from rinchess_rl.checkpoint.retention import is_historical
from rinchess_rl.checkpoint.session import (
    check_identity,
    checked_draft,
    evaluated_content,
    evaluation_of,
    identity_document,
)
from rinchess_rl.checkpoint.snapshot import Snapshot, read_snapshot
from rinchess_rl.checkpoint.store import (
    CARRIED,
    Candidate,
    Published,
    RunStore,
    inherited_results,
    new_id,
    read_commit,
    read_event,
    read_identity,
    reader_lock,
    survey,
)
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.runner import Population
from rinchess_rl.population.state import Ancestor
from rinchess_rl.population.variants import VARIANTS
from rinchess_rl.replay.state import renamed
from rinchess_rl.strict import StateError

RESETS: tuple[str, ...] = ()
"""What a fork sets back. This version cannot set anything back."""


def verify_snapshot(directory: Path, reference: Reference) -> tuple[Snapshot, Population]:
    """Check everything about a snapshot, and return it with a population on the CPU.

    All retained games are played again, and all networks and optimizers are built and compared.
    Uses and changes no global random numbers. Raises ``StateError``.
    """
    snapshot = read_snapshot(directory, reference)
    return snapshot, Population.restored(snapshot.state, "cpu", probes=False)


def _require_apart(source: Path, target: Path) -> None:
    one, two = source.resolve(), target.resolve()
    if one == two or one in two.parents or two in one.parents:
        raise StateError("the new directory and its source must not contain each other")
    if os.path.lexists(target) and (not target.is_dir() or any(target.iterdir())):
        raise StateError(f"{target} is not empty, and a new run needs a new place")


def find(candidates: list[Candidate], selector: str) -> Candidate:
    """Return the candidate that somebody has named, by its snapshot or its commit.

    The name of a snapshot means its last published commit. A commit that may never have been
    published can only be chosen by its own name.
    """
    for one in candidates:
        if one.commit.id == selector:
            return one
    known = [one for one in candidates if one.commit.snapshot.id == selector]
    published = [one for one in known if one.evidence == "published"]
    if published:
        return max(published, key=lambda one: one.commit.sequence)
    if known:
        names = [one.commit.id for one in known]
        raise StateError(
            f"it is uncertain whether {selector} was ever published. If you want it "
            f"nevertheless, name its commit: {names}"
        )
    usable = [one.commit.snapshot.id for one in candidates if one.problem is None]
    raise StateError(f"there is no published snapshot {selector!r}; there are {usable}")


def recover(source: Path, target: Path, selector: str, reason: str, **options: Any) -> Published:
    """Begin another branch of the same run at an earlier boundary, in an empty place.

    ``selector`` names a snapshot, or a commit if it is uncertain whether that was published.
    Pending work, a decision to stop, and the results of the source up to there stay valid. Of
    the pins, only one of this snapshot does, because the others are not copied.
    """
    if not reason:
        raise ControlError("a recovery needs a reason")
    _require_apart(source, target)
    found = survey(source)
    with reader_lock(source):
        chosen = find(list(found.candidates), selector)
        commit = chosen.commit
        if chosen.problem is not None:
            raise StateError(f"{commit.snapshot.id} cannot be used: {chosen.problem}")
        place = source / "snapshots" / commit.snapshot.id
        manifest, files = read_bundle(place, commit.snapshot)
        snapshot, population = verify_snapshot(place, commit.snapshot)
        config = snapshot.state.config
        if config.run != commit.run or snapshot.state.boundary.completed != commit.completed:
            raise StateError(f"{commit.id} contradicts {commit.snapshot.id}")
        results, gap = _results_until(source, commit)
        evaluation = _evaluation_until(source, commit)
        content = evaluated_content(evaluation)
        carried: list[Draft] = []
        found_by_manifest: dict[int, Reference] = {}
        if evaluation is not None:
            known = _view_until(source, commit)
            runs = {config.run, *(one.run for one in snapshot.state.ancestry)}
            exported = known.exported()
            if gap is not None:
                needed = needed_exports(evaluation, commit.completed)
                found_by_manifest = _exports_by_manifest(source, set(needed) - set(exported), runs)
                exported |= found_by_manifest
            carried, exports = _copied_exports(known, exported, evaluation, commit.completed, runs)
            found_results = carried_results(known, evaluation, commit.completed)
            content[CARRIED] = {"exports": exports, "results": found_results}
        receipt: dict[str, Any] = {
            "reason": reason,
            "run": commit.run,
            "commit": commit.reference().to_record(),
            "snapshot": commit.snapshot.to_record(),
            "completed": commit.completed,
            "evidence": chosen.evidence,
            "problem_of_source": found.problem,
            "history_gap": gap,
            "dropped_pins": sorted(commit.control.pins.keys() - {commit.snapshot.id}),
            "overrides": _overrides_of(source),
        }
        if found_by_manifest:
            receipt["exports_by_manifest"] = {
                str(count): one.to_record() for count, one in sorted(found_by_manifest.items())
            }
        control = replace(
            commit.control,
            pins={n: text for n, text in commit.control.pins.items() if n == commit.snapshot.id},
        )
        head = {name: value for name, value in manifest.items() if name != "files"}
        order = [row["path"] for row in manifest["files"]]

        def check(directory: Path, reference: Reference) -> None:
            if reference != commit.snapshot:
                raise StateError("the copied snapshot has another checksum")
            check_bundle(directory, reference)

        draft = Draft(commit.snapshot.id, head, {name: [files[name]] for name in order}, check)
    identity = identity_document(config, "recovery", receipt=receipt, evaluation=evaluation)
    export = None
    if evaluation is None and is_historical(commit.completed):
        export = draft_export(
            new_id("e", commit.completed),
            population,
            commit.snapshot.id,
            identity["branch"],
            snapshot.state.ancestry,
            receipt["overrides"],
        )
    with RunStore.create(target, identity, **options) as store:
        return store._publish(
            kind="recovery",
            event_id=f"{store.branch}/recovery",
            content={"receipt": receipt, "results": results, **content},
            control=control,
            completed=commit.completed,
            snapshot=draft,
            export=export,
            carried=carried,
        )


def _results_until(source: Path, last: Commit) -> tuple[list[dict[str, Any]], str | None]:
    """Return the results up to a commit, and what is missing if older commits are damaged.

    A lost result cannot count twice: its fixture is not pending any more.
    """
    found: dict[Any, str] = {}
    gap = None
    commit = last
    while True:
        event = commit.event
        try:
            if event.fixture is not None and event.result is not None:
                found.setdefault(event.fixture, event.result)
            elif event.kind == "recovery":
                found = inherited_results(read_event(source, commit)) | found
            if commit.parent is None:
                break
            commit = read_commit(source, commit.parent)
        except StateError as error:
            gap = f"nothing is known before {commit.id}: {error}"
            break
    rows = [{"fixture": one.to_record(), "sha256": found[one]} for one in sorted(found)]
    return rows, gap


def _view_until(source: Path, last: Commit) -> RunStore:
    """Return the readable history that ends with a commit, to look at. It holds no lock."""
    history = [last]
    while history[-1].parent is not None:
        try:
            history.append(read_commit(source, history[-1].parent))
        except StateError:
            break  # The receipt names the gap.
    if len(history) > 1 and history[-1].event.kind in ("recovery", "fork"):
        try:
            read_event(source, history[-1])
        except StateError:
            history.pop()  # What it carried is unknown too.
    return RunStore(source, {}, "", history[::-1], [], is_writer=False)


def _evaluation_until(source: Path, last: Commit) -> RunEvaluation | None:
    """Return the evaluation of a run, whose ``run.json`` may be damaged.

    Raises ``StateError`` if there was one and nothing says what it was: a run must never go on
    without its evaluation just because a file was lost.
    """
    try:
        identity, digest = read_identity(source)
        check_identity(identity)
        if digest == last.identity:
            return evaluation_of(identity)
    except StateError:
        pass
    view = _view_until(source, last)
    first = view.history[0]
    if first.parent is None:
        try:
            content = view.event(first)
        except StateError:
            pass
        else:
            return evaluation_of(content)
    work = [one.event.fixture for one in view.history] + [*last.control.pending]
    has_traces = any(one is not None and one.definition.startswith("evaluation-") for one in work)
    has_traces |= any(one.export and not is_historical(one.completed) for one in view.history)
    if has_traces or any((source / "exports").glob("e00000000-*")):
        raise StateError(
            "the run has an evaluation, but run.json and the first event are both damaged, so "
            "nobody knows which one"
        )
    return None


def _copied_exports(
    store: RunStore,
    exported: Mapping[int, Reference],
    evaluation: RunEvaluation,
    completed: int,
    runs: set[str],
) -> tuple[list[Draft], list[dict[str, Any]]]:
    """Return byte for byte copies of the exports that a new directory needs, and their names."""
    needed = needed_exports(evaluation, completed)
    require_exports(store.directory, exported, needed)
    drafts, rows = [], []
    for count in needed:
        reference = exported[count]
        manifest, files = read_bundle(store.export(reference), reference)
        if manifest.get("completed") != count or manifest.get("run") not in runs:
            raise StateError(f"{reference.id} is no export of C = {count} of this run or a parent")
        drafts.append(_copy(reference, manifest, files))
        rows.append({"completed": count, "export": reference.to_record()})
    return drafts, rows


def _exports_by_manifest(
    source: Path, needed: Collection[int], runs: set[str]
) -> dict[int, Reference]:
    """Return exports that only commits before a gap in the history could name.

    A set says itself which run and boundary it is from, and its manifest has the checksums of all
    of its files. Whoever recovers finds in the receipt which ones were identified like this.
    Raises ``StateError`` if two sets could be meant.
    """
    found: dict[int, list[Reference]] = {}
    for place in sorted((source / "exports").iterdir()):
        try:
            data = read_file(place / MANIFEST, MANIFEST_LIMIT)
            reference = Reference(place.name, hashlib.sha256(data).hexdigest())
            manifest = read_manifest(place, reference)
        except (OSError, StateError):
            continue
        if manifest.get("completed") in needed and manifest.get("run") in runs:
            found.setdefault(manifest["completed"], []).append(reference)
    for count, references in found.items():
        if len(references) > 1:
            names = [one.id for one in references]
            raise StateError(f"it is uncertain which of {names} is the export of C = {count}")
    return {count: one for count, (one,) in found.items()}


def _copy(reference: Reference, manifest: Mapping[str, Any], files: Mapping[str, bytes]) -> Draft:
    def check(directory: Path, found: Reference) -> None:
        if found != reference:
            raise StateError(f"the copy of {reference.id} has another checksum")
        check_bundle(directory, reference)

    head = {name: value for name, value in manifest.items() if name != "files"}
    order = [row["path"] for row in manifest["files"]]
    return Draft(reference.id, head, {name: [files[name]] for name in order}, check)


def _overrides_of(source: Path) -> dict[str, Any]:
    """Return how the run differs from its parent, as far as its directory still says so."""
    try:
        identity, _ = read_identity(source)
        check_identity(identity)
    except StateError:
        return {}
    receipt = identity["receipt"] or {}
    found: dict[str, Any] = receipt.get("overrides", {})
    return found


def changed_config(
    config: PopulationConfig, run: str, schedules: Mapping[str, str]
) -> tuple[PopulationConfig, dict[str, Any]]:
    """Return the configuration of a fork, and what it changes on purpose.

    ``schedules`` names a variant for an agent. Only its exploration can be another one: the
    network must compute the same as before. Raises ``StateError`` for everything else.
    """
    variants, changes = dict(config.variants), {}
    for agent, name in schedules.items():
        if agent not in variants:
            raise StateError(f"there is no agent {agent!r}, only {list(variants)}")
        if name not in VARIANTS:
            raise StateError(f"there is no variant {name!r}, only {list(VARIANTS)}")
        before, after = variants[agent], VARIANTS[name]
        if before == after:
            raise StateError(f"{agent} has the variant {name} already, so nothing would change")
        if not before.can_become(after):
            raise StateError(
                f"{agent} cannot change from {before.name} to {name}: that is another network, "
                "and there is no migration"
            )
        variants[agent] = after
        changes[agent] = {"variant": {"from": before.to_dict(), "to": after.to_dict()}}
    return replace(config, run=run, variants=variants), changes


def fork(
    source: Path,
    target: Path,
    run: str,
    reason: str,
    *,
    selector: str | None = None,
    schedules: Mapping[str, str] | None = None,
    limit: int | None = None,
    **options: Any,
) -> Published:
    """Begin another run with the complete state of a parent, in an empty place.

    The evaluation of the parent goes on with the same definition and the original weights of
    all earlier selves that it needs. ``limit`` gives the child another number of generations at
    which it is complete.

    ``selector`` names a published snapshot of the parent, or the current one if it is ``None``.
    Nothing is set back: all weights, moments, memories, counters, and random streams stay as
    they are, and none of them depends on the name of the run. Reports of earlier generations
    remain those of the parent.
    """
    if not reason:
        raise ControlError("a fork needs a reason")
    _require_apart(source, target)
    with RunStore.read(source) as parent:
        config = check_identity(parent.identity)
        evaluation, inherited = evaluation_of(parent.identity), None
        commit = _settled(parent, selector)
        if limit is not None:
            if evaluation is None:
                raise StateError("only a run with an evaluation has a limit")
            if type(limit) is not int or limit <= commit.completed:
                raise StateError(f"the limit must exceed {commit.completed}, not {limit!r}")
            inherited, evaluation = evaluation.limit, replace(evaluation, limit=limit)
        snapshot, _ = verify_snapshot(parent.snapshot(commit.snapshot), commit.snapshot)
        state = snapshot.state
        if state.config.to_record() != config.to_record():
            raise StateError("the snapshot has another configuration than its run")
        used = {config.run, *(one.run for one in state.ancestry)}
        if run in used:
            raise StateError(f"the new run needs another name than {sorted(used)}")
        changed, overrides = changed_config(config, run, schedules or {})
        # Reports name the digest of the configuration with which they were made.
        ancestry = (*state.ancestry, Ancestor(config.run, config.digest(), commit.completed))
        child = replace(
            snapshot,
            state=replace(
                state,
                config=changed,
                memory=renamed(state.memory, run),
                ancestry=ancestry,
            ),
        )
        content = evaluated_content(evaluation)
        carried: list[Draft] = []
        if evaluation is not None:
            carried, exports = _copied_exports(
                parent, parent.exported(), evaluation, commit.completed, {*used, config.run}
            )
            content[CARRIED] = {"exports": exports}
        receipt: dict[str, Any] = {
            "reason": reason,
            "parent": {
                "run": config.run,
                "branch": parent.branch,
                "commit": commit.reference().to_record(),
                "snapshot": commit.snapshot.to_record(),
                "completed": commit.completed,
                "configuration_sha256": config.identity(),
            },
            "overrides": overrides,
            "resets": list(RESETS),
            "games": {
                "from": config.run,
                "to": run,
                "rule": "the run in the name of a game changed, and nothing else",
            },
        }
        if inherited is not None:
            receipt["limit"] = {"from": inherited, "to": limit}
        Population.restored(child.state, "cpu", probes=False)  # Plays all games again.
        draft = checked_draft(new_id("s", commit.completed), child, None)
    identity = identity_document(changed, "fork", receipt=receipt, evaluation=evaluation)
    with RunStore.create(target, identity, **options) as store:
        return store._publish(
            kind="fork",
            event_id=f"{store.branch}/fork",
            content={"receipt": copy.deepcopy(receipt), **content},
            control=Control(),
            completed=commit.completed,
            snapshot=draft,
            carried=carried,
        )


def _settled(parent: RunStore, selector: str | None) -> Commit:
    """Return the last commit of a snapshot, if nothing is pending there and nothing stopped."""
    history = parent.history
    name = parent.head.snapshot.id if selector is None else selector
    known = [one for one in history if name in (one.id, one.snapshot.id)]
    if not known:
        raise StateError(f"{name!r} was not published by this run")
    commit = [one for one in history if one.snapshot == known[-1].snapshot][-1]
    if not parent.snapshot(commit.snapshot).is_dir():
        raise StateError(f"{commit.snapshot.id} was removed by the rules of retention")
    control = commit.control
    if control.pending or control.stop is not None:
        raise ControlError(
            f"{commit.snapshot.id} is not settled: {len(control.pending)} fixtures are pending, "
            f"and the decision to stop is {control.stop!r}"
        )
    return commit


@dataclass(frozen=True, slots=True)
class Verified:
    """What a complete check has found."""

    commits: int
    snapshots: tuple[str, ...]
    exports: tuple[str, ...]
    games: int
    """Retained games of the current snapshot, all of which were played again."""
    evaluated: int = 0
    """Pairs of games of the evaluation, all of which were played again too."""
    reports_to_make: tuple[str, ...] = ()
    """Reports of finished rounds that are missing or damaged. ``evaluate`` writes them again."""


def verify(directory: Path) -> Verified:
    """Check a whole run without changing it, and raise ``StateError`` at the first problem.

    The current snapshot is restored completely. Of the other ones, of exports, and of events,
    the files and their checksums are checked.
    """
    with RunStore.read(directory) as store:
        config = check_identity(store.identity)
        references = {one.snapshot.id: one.snapshot for one in store.history}
        checked = []
        for name in store.retained():
            check_bundle(store.snapshot(references[name]), references[name])
            checked.append(name)
        exports = list(store.exported().values())
        for one in exports:
            check_bundle(store.export(one), one)
        for commit in store.history:
            store.event(commit)
        head = store.head
        snapshot, population = verify_snapshot(store.snapshot(head.snapshot), head.snapshot)
        if snapshot.state.config.to_record() != config.to_record():
            raise StateError("the snapshot has another configuration than its run")
        if snapshot.state.boundary.completed != head.completed:
            raise StateError(f"{head.id} contradicts {head.snapshot.id}")
        games = population.capture().memory.games()
        evaluation = evaluation_of(store.identity)
        return Verified(
            len(store.history),
            tuple(checked),
            tuple(one.id for one in exports),
            len(games),
            0 if evaluation is None else verify_rounds(store, config, evaluation),
            () if evaluation is None else tuple(damaged_reports(store, config, evaluation)),
        )


def inspect(directory: Path) -> dict[str, Any]:
    """Describe a run by its small files only. Payloads are neither read nor checked."""
    with RunStore.read(directory) as store:
        identity, head = store.identity, store.head
        rows = []
        present = store.retained()
        for commit in {one.snapshot.id: one for one in store.history}.values():
            place = store.snapshot(commit.snapshot)
            if not (place / MANIFEST).exists():
                continue
            files = read_manifest(place, commit.snapshot)["files"]
            rows.append(
                {
                    "snapshot": commit.snapshot.id,
                    "completed": commit.completed,
                    "bytes": sum(one["bytes"] for one in files),
                    "kept_as": present.get(commit.snapshot.id, []),
                }
            )
        evaluation, extra = evaluation_of(identity), {}
        if evaluation is not None:
            pending, is_last = head.control.pending, head.completed >= evaluation.limit
            state = "stopped" if head.control.stop is not None else "training"
            state = "complete" if is_last else state
            extra["evaluation"] = {
                "definition": evaluation.definition.name,
                "limit": evaluation.limit,
                "state": "evaluating" if pending else state,
                "pending_pairs": len(pending),
                "reports": reports_in(directory),
            }
        return {
            **extra,
            "run": identity["run"],
            "branch": identity["branch"],
            "kind": identity["kind"],
            "label": identity["configuration"]["label"],
            "configuration": identity["configuration_sha256"],
            "receipt": identity["receipt"],
            "completed": head.completed,
            "last_generation": head.generation,
            "next_generation": head.completed,
            "head": head.reference().to_record(),
            "control": head.control.to_record(),
            "results": len(store.results()),
            "snapshots": rows,
            "leftovers": store.leftovers(),
            "exports": [
                {"export": one.id, "completed": completed}
                for completed, one in store.exported().items()
            ],
        }
