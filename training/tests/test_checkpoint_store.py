"""Publication, retention, and control of runs whose snapshots are a few bytes."""

import errno
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from mutants import mutant
from rinchess_rl.checkpoint import files, history, store
from rinchess_rl.checkpoint.branches import find
from rinchess_rl.checkpoint.bundle import Draft
from rinchess_rl.checkpoint.candidates import survey
from rinchess_rl.checkpoint.control import (
    ConflictError,
    Control,
    ControlError,
    Fixture,
)
from rinchess_rl.checkpoint.files import BusyError
from rinchess_rl.checkpoint.records import Commit, follows, parse_head
from rinchess_rl.checkpoint.retention import is_historical, retained
from rinchess_rl.checkpoint.store import (
    NoSpaceError,
    PublicationError,
    RunStore,
    UncertainPublicationError,
    new_id,
)
from rinchess_rl.strict import StateError, dumps

IDENTITY = {"run": "r", "branch": "b"}
BEFORE = (
    "begin",
    "payload state.bin",
    "payloads written",
    "payloads verified",
    "manifest",
    "snapshots verified",
    "snapshots renamed",
    "event",
    "commit",
    "head written",
)
"""All steps of a publication before ``HEAD`` is replaced."""


def bundle(kind: str, completed: int, size: int = 8) -> Draft:
    parts = {"state.bin": [bytes([completed % 251]) * size]}
    return Draft(name := new_id(kind, completed), {"id": name, "completed": completed}, parts)


def advance(run: RunStore, completed: int | None = None, control: Control | None = None) -> Commit:
    """Publish another boundary, with an export where one is due."""
    if not run.history:
        first = bundle("s", completed or 0)
        return run._publish(
            kind="new",
            event_id="b/new",
            content={},
            control=control or Control(),
            completed=completed or 0,
            snapshot=first,
        ).commit
    count = run.head.completed + 1
    published = run._publish(
        kind="generation",
        event_id=f"b/generation/{count - 1}",
        content={"report": {"document": json.dumps({"generation": count - 1})}},
        control=control or run.head.control,
        completed=count,
        snapshot=bundle("s", count),
        export=bundle("e", count) if is_historical(count) else None,
    )
    assert published.warnings == ()
    return published.commit


def new(directory: Path, count: int = 0, start: int = 0, **options: Any) -> RunStore:
    run = RunStore.create(directory, IDENTITY, reserve=0, **options)
    advance(run, start)
    for _ in range(count):
        advance(run)
    return run


def content(directory: Path) -> dict[str, bytes]:
    """Return all files of a directory."""
    return {
        str(one.relative_to(directory)): one.read_bytes()
        for one in sorted(directory.rglob("*"))
        if one.is_file()
    }


def snapshots(directory: Path) -> list[int]:
    return sorted(int(one.name[1:9]) for one in (directory / "snapshots").iterdir())


# Publication


def test_a_run_is_what_was_published(tmp_path: Path) -> None:
    with new(tmp_path / "a", 2) as run:
        written = run.history
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert again.history == written
        assert again.identity == IDENTITY
        assert [one.completed for one in written] == [0, 1, 2]
        assert [one.generation for one in written] == [None, 0, 1]
        assert advance(again).sequence == 3
    lines = (tmp_path / "a" / "generations.jsonl").read_text().splitlines()
    assert [json.loads(one)["generation"] for one in lines] == [0, 1, 2]
    assert not list((tmp_path / "a" / "staging").iterdir())


def test_a_commit_that_nobody_could_read_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = new(tmp_path / "a", 1)
    old = run.head
    monkeypatch.setattr(store, "SMALL", 4096)
    pending = tuple(Fixture(old.snapshot.id, "d", f"{number:03d}") for number in range(100))
    with pytest.raises(PublicationError, match=r"more than 4096.*is still valid"):
        advance(run, control=Control(pending))
    run.close()
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert again.head == old


@pytest.mark.parametrize("step", BEFORE)
@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "full"), KeyboardInterrupt()])
def test_a_failure_before_the_head_leaves_the_old_boundary(
    tmp_path: Path, step: str, error: BaseException
) -> None:
    run = new(tmp_path / "a", 1)
    old = run.head

    def fail(name: str) -> None:
        if name == step:
            raise error

    run._step = fail
    expected = KeyboardInterrupt if isinstance(error, KeyboardInterrupt) else PublicationError
    with pytest.raises(expected) as caught:
        advance(run)
    assert not isinstance(caught.value, UncertainPublicationError)
    run._step = lambda _: None
    with pytest.raises(PublicationError, match="session has ended"):
        advance(run)
    run.close()
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert again.head == old
        after = advance(again)  # Nothing that was left over is in the way.
        assert (after.completed, after.parent) == (2, old.reference())
        assert len((tmp_path / "a" / "generations.jsonl").read_text().splitlines()) == 2


def test_a_failure_after_the_head_is_uncertain(tmp_path: Path) -> None:
    run = new(tmp_path / "a", 1)

    def fail(name: str) -> None:
        if name == "head replaced":
            raise OSError(errno.EIO, "no answer")

    run._step = fail
    with pytest.raises(UncertainPublicationError, match="HEAD names c00000002"):
        advance(run)
    with pytest.raises(PublicationError, match="session has ended"):
        advance(run)
    run.close()
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert again.head.completed == 2
        again.tidy()
        again.tidy()
    lines = (tmp_path / "a" / "generations.jsonl").read_text().splitlines()
    assert [json.loads(one)["generation"] for one in lines] == [0, 1]


def test_a_head_that_cannot_be_replaced_is_the_old_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = new(tmp_path / "a", 1)

    def refuse(*_: Any) -> None:
        raise PermissionError(errno.EACCES, "no")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PublicationError) as caught:
        advance(run)
    assert not isinstance(caught.value, UncertainPublicationError)
    monkeypatch.undo()
    run.close()
    with RunStore.read(tmp_path / "a") as again:
        assert again.head.completed == 1


def test_a_failure_afterwards_is_only_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = new(tmp_path / "a", 3)

    def refuse(*_: Any, **__: Any) -> None:
        raise PermissionError(errno.EACCES, "no")

    with monkeypatch.context() as patched:
        patched.setattr(shutil, "rmtree", refuse)
        published = run._publish(
            kind="generation",
            event_id="b/generation/3",
            content={"report": {"document": "{}"}},
            control=Control(),
            completed=4,
            snapshot=bundle("s", 4),
        )
    assert [one.split(":")[0] for one in published.warnings] == ["old snapshots"]
    assert snapshots(tmp_path / "a") == [2, 3, 4]
    assert len(list((tmp_path / "a" / "staging").iterdir())) == 1
    run.close()
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert again.tidy() == []
        assert not list((tmp_path / "a" / "staging").iterdir())


def test_the_same_step_is_never_published_twice(tmp_path: Path) -> None:
    with new(tmp_path / "a", 1) as run, pytest.raises(ControlError, match="already published"):
        run._publish(
            kind="generation", event_id="b/generation/0", content={}, control=Control(), completed=2
        )


def test_a_full_disk_is_noticed_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = new(tmp_path / "a", 1)
    before = content(tmp_path / "a")
    free = shutil.disk_usage(tmp_path).free
    run.reserve = 2 * free
    with pytest.raises(NoSpaceError, match="Nothing was written or removed"):
        advance(run)
    assert content(tmp_path / "a") == before
    run.reserve = 0
    monkeypatch.setattr(files, "sync", lambda _: (_ for _ in ()).throw(OSError(28, "full")))
    with pytest.raises(PublicationError, match="full"):
        advance(run)
    monkeypatch.undo()
    run.close()
    with RunStore.read(tmp_path / "a") as again:
        assert again.head.completed == 1


def test_a_directory_without_permission(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root may do everything")
    run = new(tmp_path / "a", 1)
    place = tmp_path / "a" / "commits"
    place.chmod(0o500)
    try:
        with pytest.raises(PublicationError, match="still valid"):
            advance(run)
    finally:
        place.chmod(0o700)
    run.close()
    with RunStore.open(tmp_path / "a", reserve=0) as again:
        assert advance(again).completed == 2


# Locks


def test_there_is_one_writer(tmp_path: Path) -> None:
    run = new(tmp_path / "a", 1)
    with pytest.raises(BusyError, match="another process writes"):
        RunStore.open(tmp_path / "a")
    with pytest.raises(BusyError):
        RunStore.create(tmp_path / "a", IDENTITY)
    code = "import sys; from pathlib import Path; from rinchess_rl.checkpoint.store import *\n"
    code += "try: RunStore.open(Path(sys.argv[1]))\nexcept BusyError: sys.exit(7)"
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "a")], check=False)
    assert done.returncode == 7
    run.close()
    RunStore.open(tmp_path / "a").close()


def test_a_reader_keeps_what_it_reads(tmp_path: Path) -> None:
    with new(tmp_path / "a", 2) as run:
        reader = RunStore.read(tmp_path / "a")
        with pytest.raises(StateError, match="opened for reading"):
            advance(reader)
        published = run._publish(
            kind="generation",
            event_id="b/generation/2",
            content={"report": {"document": "{}"}},
            control=Control(),
            completed=3,
            snapshot=bundle("s", 3),
        )
        assert "somebody reads" in published.warnings[0]
        assert snapshots(tmp_path / "a") == [0, 1, 2, 3]
        assert reader.head.completed == 2  # What it saw stays valid.
        reader.close()
        assert run.tidy() == []
        assert snapshots(tmp_path / "a") == [1, 2, 3]


def test_reading_changes_nothing(tmp_path: Path) -> None:
    new(tmp_path / "a", 2).close()
    before = content(tmp_path / "a")
    with RunStore.read(tmp_path / "a") as run:
        run.event(run.head)
    survey(tmp_path / "a")
    assert content(tmp_path / "a") == before


# Retention


def test_retention_at_103(tmp_path: Path) -> None:
    with new(tmp_path / "a", 103) as run:
        assert snapshots(tmp_path / "a") == [100, 101, 102, 103]
        found = sorted(int(one.name[1:9]) for one in (tmp_path / "a" / "exports").iterdir())
        assert found == list(range(10, 101, 10))
        assert len(run.history) == 104
        reasons = {int(name[1:9]): why for name, why in run.retained().items()}
        assert reasons[100] == ["milestone"]


@pytest.mark.parametrize(
    ("last", "kept"),
    [
        (0, [0]),
        (2, [0, 1, 2]),
        (9, [7, 8, 9]),
        (10, [8, 9, 10]),
        (99, [97, 98, 99]),
        (100, [98, 99, 100]),
        (102, [100, 101, 102]),
        (103, [100, 101, 102, 103]),
        (203, [100, 200, 201, 202, 203]),
    ],
)
def test_the_rules_of_retention(last: int, kept: list[int]) -> None:
    class One:
        def __init__(self, completed: int) -> None:
            self.completed = completed
            self.snapshot_id = f"s{completed}"

    # Two commits for each snapshot, as if each had an evaluation.
    history = [One(count) for count in range(last + 1) for _ in range(2)]
    assert [int(name[1:]) for name in retained(history, {})] == kept
    reasons = retained(history, {f"s{last}": "why"}, [f"s{last}"])[f"s{last}"]
    assert reasons[0] == "recovery"
    assert reasons[-2:] == ["pin: why", "pending work"]


def test_a_pin_and_control_steps(tmp_path: Path) -> None:
    with new(tmp_path / "a", 1) as run:
        first = run.history[0].snapshot.id
        run.pin(first, "to compare")
        for _ in range(4):
            advance(run)
        assert snapshots(tmp_path / "a") == [0, 3, 4, 5]
        for _ in range(5):
            run.stop("a test")
            run.clear_stop("a test")
        assert snapshots(tmp_path / "a") == [0, 3, 4, 5]
        run.pin(first, None)
        assert snapshots(tmp_path / "a") == [3, 4, 5]
        with pytest.raises(StateError, match="cannot be read"):
            run.pin(first, "too late")
        for wrong in ("s00000009-000000000000", "../x"):
            with pytest.raises(ControlError, match="never published"):
                run.pin(wrong, "x")


def test_nothing_unknown_is_removed(tmp_path: Path) -> None:
    with new(tmp_path / "a", 2) as run:
        place = tmp_path / "a" / "snapshots"
        orphan = place / "s00000001-aaaaaaaaaaaa"
        orphan.mkdir()
        (tmp_path / "a" / "staging" / "mine").mkdir()
        damaged = run.history[0].snapshot.id
        (place / damaged / "manifest.json").write_bytes(b"{}")
        published = run._publish(
            kind="generation",
            event_id="b/generation/2",
            content={"report": {"document": "{}"}},
            control=Control(),
            completed=3,
            snapshot=bundle("s", 3),
        )
        assert "is not what was published" in published.warnings[0]
        assert orphan.is_dir()
        assert (place / damaged).is_dir()
        assert (tmp_path / "a" / "staging" / "mine").is_dir()
    found = survey(tmp_path / "a")
    assert found.unpublished == [orphan.name]
    assert found.unfinished == ["mine"]


# Damage


def rewrite(path: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    document = json.loads(path.read_bytes())
    change(document)
    path.write_bytes(dumps(document))


def test_the_newest_directory_means_nothing(tmp_path: Path) -> None:
    """All of a boundary is there apart from its ``HEAD``, as after a crash at the last moment."""
    run = new(tmp_path / "a", 1)

    def fail(name: str) -> None:
        if name == "head written":
            raise OSError("crash")

    run._step = fail
    with pytest.raises(PublicationError):
        advance(run)
    run.close()
    assert snapshots(tmp_path / "a") == [0, 1, 2]
    with RunStore.read(tmp_path / "a") as again:
        assert again.head.completed == 1
    found = survey(tmp_path / "a")
    assert found.problem is None
    evidence = {one.commit.completed: one.evidence for one in found.candidates}
    assert evidence == {0: "published", 1: "published", 2: "ambiguous"}
    prepared = found.candidates[-1].commit
    with pytest.raises(StateError, match="uncertain whether"):
        find(list(found.candidates), prepared.snapshot.id)
    assert find(list(found.candidates), prepared.id).commit == prepared


@pytest.mark.parametrize("what", ["missing", "empty", "broken", "digest", "other", "link"])
def test_a_damaged_head_is_an_error_with_candidates(tmp_path: Path, what: str) -> None:
    run = new(tmp_path / "a", 3)
    parent = run.history[-2].reference()
    run.close()
    head = tmp_path / "a" / "HEAD"
    data = head.read_bytes()
    if what == "missing":
        head.unlink()
    elif what == "empty":
        head.write_bytes(b"")
    elif what == "broken":
        head.write_bytes(data[:-5])
    elif what == "digest":
        rewrite(head, lambda d: d.update(sha256="0" * 64))
    elif what == "other":
        rewrite(head, lambda d: d.update(id=parent.id))
    else:
        head.rename(tmp_path / "x")
        head.symlink_to(tmp_path / "x")
    before = content(tmp_path / "a")
    for use in (RunStore.open, RunStore.read):
        with pytest.raises(StateError):
            use(tmp_path / "a")
    found = survey(tmp_path / "a")
    assert found.problem
    evidence = {one.commit.completed: (one.evidence, one.problem) for one in found.candidates}
    # The last commit was published, but nothing except HEAD can prove it.
    assert evidence[3] == ("ambiguous", None)
    assert evidence[2] == evidence[1] == ("published", None)
    assert evidence[0][1] == "it was removed by the rules of retention"
    assert content(tmp_path / "a") == before


@pytest.mark.parametrize(
    "change",
    [
        lambda run, last: rewrite(run / "run.json", lambda d: d.update(run="other")),
        lambda run, last: (run / "commits" / f"{last}.json").unlink(),
        lambda run, last: rewrite(
            run / "commits" / f"{last}.json", lambda d: d.update(completed=7, generation=6)
        ),
        lambda run, last: (run / "commits" / f"{last}.json").write_bytes(b"[1]"),
    ],
)
def test_a_damaged_record_is_an_error(tmp_path: Path, change: Callable[[Path, str], Any]) -> None:
    run = new(tmp_path / "a", 2)
    last = run.history[1].id
    run.close()
    change(tmp_path / "a", last)
    with pytest.raises(StateError):
        RunStore.open(tmp_path / "a")
    assert survey(tmp_path / "a").problem


def test_an_older_commit_may_not_lead_to_another_run(tmp_path: Path) -> None:
    one, two = new(tmp_path / "a", 1), new(tmp_path / "b", 2)
    with pytest.raises(StateError, match="does not follow"):
        follows(two.head, one.history[0])
    one.close()
    two.close()
    head = parse_head((tmp_path / "b" / "HEAD").read_bytes())
    shutil.copy(tmp_path / "b" / "HEAD", tmp_path / "a" / "HEAD")
    shutil.copy(tmp_path / "b" / "commits" / f"{head.id}.json", tmp_path / "a" / "commits")
    with pytest.raises(StateError):
        RunStore.read(tmp_path / "a")


def test_a_damaged_summary_is_made_again(tmp_path: Path) -> None:
    run = new(tmp_path / "a", 3)
    path = tmp_path / "a" / "generations.jsonl"
    good = path.read_bytes()
    lines = good.splitlines(keepends=True)
    for wrong in (b"", lines[0], good[:-3], lines[1], b"x\n" + good, good + lines[-1], b"[]\n"):
        path.write_bytes(wrong)
        run.write_summary()
        assert path.read_bytes() == good
    path.unlink()
    run.write_summary()
    assert path.read_bytes() == good
    run.close()


@pytest.mark.parametrize("kind", ["file", "export", "summary", "absent", "other", "links"])
def test_what_is_no_run_is_explained(tmp_path: Path, kind: str) -> None:
    place, message = tmp_path / "a", "is no run"
    if kind == "file":
        place.write_bytes(b"")
        message = "no optimizer, target network, replay"
    elif kind == "absent":
        message = "there is no run"
    else:
        place.mkdir()
        if kind == "export":
            (place / "alpha.pt").touch()
            message = "training cannot go on"
        elif kind == "summary":
            (place / "generations.jsonl").touch()
            message = "population_run.py"
        elif kind == "links":
            (place / "snapshots").symlink_to(tmp_path)
            message = "are links"
    for use in (RunStore.open, RunStore.read, survey):
        with pytest.raises(StateError, match=message):
            use(place)


def test_a_new_run_needs_an_empty_place(tmp_path: Path) -> None:
    (tmp_path / "x").touch()
    with pytest.raises(StateError, match="not empty"):
        RunStore.create(tmp_path, IDENTITY)
    assert os.listdir(tmp_path) == ["x"]
    RunStore.create(tmp_path / "a", IDENTITY).close()
    with pytest.raises(StateError, match="no HEAD"):
        RunStore.open(tmp_path / "a")


# Control


def with_work(directory: Path, count: int = 3) -> tuple[RunStore, list[Fixture]]:
    run = new(directory, 1)
    draft = bundle("s", 2)
    work = [Fixture(draft.id, "fake/1", str(number)) for number in range(count)]
    run._publish(
        kind="generation",
        event_id="b/generation/1",
        content={"report": {"document": "{}"}},
        control=Control().scheduled(tuple(work)),
        completed=2,
        snapshot=draft,
    )
    return run, work


def test_an_evaluation_that_is_interrupted(tmp_path: Path) -> None:
    run, work = with_work(tmp_path / "a")
    with pytest.raises(ControlError, match="3 fixtures are pending"):
        run.head.control.require_ready()
    first = run.record_result(work[1], {"score": 1})
    assert first is not None
    assert first.commit.snapshot == run.history[-2].snapshot
    assert first.commit.completed == 2
    run.close()

    # Another process goes on. It does not know that the result was already published.
    run = RunStore.open(tmp_path / "a", reserve=0)
    assert run.record_result(work[1], {"score": 1}) is None
    with pytest.raises(ConflictError):
        run.record_result(work[1], {"score": 2})
    with pytest.raises(ConflictError):  # A decision must not get lost.
        run.record_result(work[1], {"score": 1}, stop="enough")
    with pytest.raises(ControlError, match="not pending"):
        run.record_result(Fixture(work[0].snapshot, "fake/2", "0"), {})
    run.record_result(work[0], {"score": 3})
    count = len(run.history)

    def fail(name: str) -> None:
        if name == "head written":
            raise OSError("crash")

    run._step = fail
    with pytest.raises(PublicationError):
        run.record_result(work[2], {"score": 4}, stop="it is good enough")
    run.close()
    run = RunStore.open(tmp_path / "a", reserve=0)
    assert run.head.control.pending == (work[2],)
    assert run.head.control.stop is None
    assert len(run.history) == count

    # Doing it again can give another result, because only published ones count.
    run.record_result(work[2], {"score": 5}, stop="it is good enough")
    assert not run.head.control.pending
    with pytest.raises(ControlError, match="good enough"):
        run.head.control.require_ready()
    with pytest.raises(ControlError, match="stopped already"):
        run.stop("again")
    run.clear_stop("the owner wants more")
    run.head.control.require_ready()
    assert set(run.results()) == set(work)
    assert [one.event.kind for one in run.history[-2:]] == ["result", "clear"]
    assert run.event(run.history[-2])["stop"] == "it is good enough"
    run.close()


LOOK_ALIKE = (
    (("a/b", "c"), ("a", "b/c")),
    (("a", "b//c"), ("a/", "b/c"), ("a//b", "c"), ("a/b", "/c"), ("a/b/", "c")),
    (('a","b', "c"), ("a", 'b","c')),
    (("a\\", "b"), ("a", "\\b"), ("a\\\\", "b")),
    (("é", "x"), ("e\u0301", "x"), ("\\u00e9", "x")),
    (("1", "2/3"), ("1/2", "3"), ("[1", "2]")),
)
"""Definitions and fixtures that differ, but not if somebody only joins or escapes them badly."""


@pytest.mark.parametrize("names", LOOK_ALIKE)
def test_fixtures_that_look_alike_are_different(
    tmp_path: Path, names: tuple[tuple[str, str], ...]
) -> None:
    run = new(tmp_path / "a", 1)
    draft = bundle("s", 2)
    work = [Fixture(draft.id, *one) for one in names]
    run._publish(
        kind="generation",
        event_id="b/generation/1",
        content={"report": {"document": "{}"}},
        control=Control().scheduled(tuple(work)),
        completed=2,
        snapshot=draft,
    )
    for number, one in enumerate(work):
        done = run.record_result(one, {"score": number})
        assert done is not None
        assert done.commit.event.fixture == one
        assert one not in done.commit.control.pending
        assert len(done.commit.control.pending) == len(work) - number - 1
    run.head.control.require_ready()
    run.close()

    run = RunStore.open(tmp_path / "a", reserve=0)
    count = len(run.history)
    for number, one in enumerate(work):  # Each of them has its own result, also afterwards.
        assert run.record_result(one, {"score": number}) is None
        with pytest.raises(ConflictError):
            run.record_result(one, {"score": number + 1})
    assert len(run.history) == count
    assert set(run.results()) == set(work)
    assert len({one.event.id for one in run.history}) == count
    advance(run)
    run.close()


def test_pending_work_keeps_its_snapshot(tmp_path: Path) -> None:
    run, work = with_work(tmp_path / "a", 1)
    for _ in range(4):
        advance(run)  # The store alone does not forbid this, but a managed run does.
    assert snapshots(tmp_path / "a") == [2, 4, 5, 6]
    run.record_result(work[0], {})
    assert snapshots(tmp_path / "a") == [4, 5, 6]
    run.close()


def test_impossible_control_is_an_error() -> None:
    one = Fixture("s", "d", "f")
    for wrong in ("", "x" * 201, "a\nb", 1):
        with pytest.raises(StateError):
            Fixture("s", "d", wrong)  # type: ignore[arg-type]
    with pytest.raises(StateError, match="once"):
        Control((one, one))
    with pytest.raises(StateError):
        Control().scheduled((one, one))
    assert Control.from_record(Control((one,), "x", {"s": "y"}).to_record()).pending == (one,)


# Tests of the tests


def test_trusting_the_newest_directory_would_be_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = "parse_head(read_file(directory / HEAD, SMALL))\n    found: list"
    new_text = (
        "max((Commit.from_bytes(one.read_bytes()) for one in (directory / 'commits').iterdir()), "
        "key=lambda one: one.sequence).reference()\n    found: list"
    )
    broken = mutant(history, old, new_text)
    monkeypatch.setattr(store, "read_history", broken.read_history)
    with pytest.raises(AssertionError):
        test_the_newest_directory_means_nothing(tmp_path)
