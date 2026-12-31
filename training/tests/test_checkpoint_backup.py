"""Backups survive interruptions, damage, and other sessions, and restore exactly the same run."""

import io
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import seed_everything  # noqa: E402
from eight_cases import small8  # noqa: E402
from evaluation_child import CHANGES, protocol  # noqa: E402
from population_cases import different, without_times  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    BackupError,
    Backups,
    BusyError,
    ForeignBackupError,
    Lease,
    LeaseLostError,
    ManagedRun,
    RunStore,
    backup,
    verify,
)
from rinchess_rl.checkpoint.backup import KEEP, Pack, Receipt  # noqa: E402
from rinchess_rl.checkpoint.files import sha256_of  # noqa: E402
from rinchess_rl.evaluation import Cadence  # noqa: E402
from rinchess_rl.strict import StateError, dumps  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

OPTIONS: dict[str, Any] = {"reserve": 0, "workers": 1}
FEW_GAMES = Cadence(league=4, history=2, major=8)
"""Games against earlier selves after two and four generations, and a league after four."""
LAST = 5


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[int, Path]:
    """Return copies of one evaluated run after each of its generations."""
    place = tmp_path_factory.mktemp("runs")
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    seed_everything()
    found = {}
    with ManagedRun.create(
        place / "run",
        small8(**CHANGES),
        probes=False,
        evaluation=protocol(LAST + 1, cadence=FEW_GAMES),
        **OPTIONS,
    ) as run:
        for completed in range(LAST + 1):
            if completed:
                run.run_generation()
                run.evaluate()
            found[completed] = place / f"C{completed}"
            shutil.copytree(place / "run", found[completed])
    torch.set_num_threads(count)
    return found


def files_of(directory: Path) -> dict[str, bytes]:
    """Return the content of all files, without the summary that is made again when it is needed."""
    return {
        str(one.relative_to(directory)): one.read_bytes()
        for one in sorted(directory.rglob("*"))
        if one.is_file() and one.name != "generations.jsonl"
    }


def save(run: Path, place: Path, **options: Any) -> backup.Saved | None:
    """Continue the backups in a new session."""
    with RunStore.open(run, reserve=0) as store:
        backups = Backups(place, **options)
        backups.attach(store)
        return backups.save(store)


def saved(run: Path, place: Path) -> backup.Saved:
    found = save(run, place)
    assert found is not None
    return found


@pytest.fixture
def two(runs: dict[int, Path], tmp_path: Path) -> Path:
    """Return a place with backups of C = 2 and C = 3."""
    place = tmp_path / "backups"
    saved(runs[2], place)
    saved(runs[3], place)
    return place


# What a backup contains


@pytest.mark.parametrize("completed", [0, 1, 4])
def test_a_restored_run_is_the_same(runs: dict[int, Path], tmp_path: Path, completed: int) -> None:
    saved(runs[completed], tmp_path / "backups")
    found = Backups(tmp_path / "backups").restore(tmp_path / "again")
    assert (found.receipt.completed, found.skipped) == (completed, {})
    assert files_of(tmp_path / "again") == files_of(runs[completed])
    verify(tmp_path / "again")
    assert [one.name for one in tmp_path.iterdir() if one.name.startswith(".")] == []


def test_a_restored_run_goes_on_as_the_original(runs: dict[int, Path], tmp_path: Path) -> None:
    """Also if every backup in between was made by another session that was restored itself."""
    place, run = tmp_path / "backups", tmp_path / "session-1"
    shutil.copytree(runs[1], run)
    saved(run, place)
    for number in range(2, LAST + 1):
        run = tmp_path / f"session-{number}"
        backups = Backups(place)
        backups.restore(run)
        with ManagedRun.resume(run, **OPTIONS) as again:
            report = again.run_generation().report
            again.evaluate()
            assert backups.save(again.store) is not None
            state = again.population.capture()
        with ManagedRun.resume(runs[number], **OPTIONS) as usual:
            last = usual.boundary.report
            assert last is not None
            assert without_times(report) == without_times(last)
            assert different(state, usual.population.capture()) == []
    verify(run)


def test_a_backup_contains_only_what_is_new(runs: dict[int, Path], tmp_path: Path) -> None:
    place = tmp_path / "backups"
    seen: dict[str, bytes] = {}
    for completed in range(LAST + 1):
        found = saved(runs[completed], place)
        states = [one.snapshot for one in found.receipt.packs if one.snapshot]
        assert len(set(states)) == len(states) == min(completed + 1, 3)
        new = {name: data for name, data in files_of(place / "packs").items() if name not in seen}
        assert len(new) == 2  # A snapshot, and everything else.
        assert found.bytes == sum(map(len, new.values())) + size_of_receipt(place, found.receipt)
        seen |= new
        assert save(runs[completed], place) is None  # Nothing is new now.
    names: list[str] = []
    for pack in saved_packs(place):
        with tarfile.open(pack) as archive:
            for member in archive:
                names.append(member.name)
                assert (member.uid, member.gid, member.uname, member.gname, member.mtime) == (
                    (0, 0, "", "", 0)
                )
    assert len(set(names)) == len(names)


def size_of_receipt(place: Path, receipt: Receipt) -> int:
    return (place / "receipts" / f"{receipt.id}.json").stat().st_size


def saved_packs(place: Path) -> list[Path]:
    return sorted((place / "packs").iterdir())


def test_results_after_a_generation_are_saved_too(runs: dict[int, Path], tmp_path: Path) -> None:
    """The first backup protects the generation, and the second one the games after it."""
    run, place = tmp_path / "run", tmp_path / "backups"
    shutil.copytree(runs[1], run)
    with ManagedRun.resume(run, **OPTIONS) as again:
        backups = Backups(place)
        backups.attach(again.store)
        again.run_generation()
        assert again.control.pending
        one = backups.save(again.store)
        again.evaluate()
        two = backups.save(again.store)
    assert one is not None and two is not None  # noqa: PT018
    assert two.receipt.completed == one.receipt.completed == 2
    assert two.bytes < one.bytes / 5  # No snapshot is written again.
    assert two.receipt.reports.keys() > one.receipt.reports.keys()
    Backups(place).restore(tmp_path / "again")
    assert files_of(tmp_path / "again") == files_of(run)


def test_the_number_of_backups_is_limited(runs: dict[int, Path], tmp_path: Path) -> None:
    place = tmp_path / "backups"
    for completed in range(LAST + 1):
        found = saved(runs[completed], place)
        assert found.warnings == ()
    receipts, damaged = Backups(place).scan()
    assert [one.completed for one in receipts] == [LAST, LAST - 1, LAST - 2]
    assert len(receipts) == KEEP
    assert damaged == {}
    needed = {pack.name for one in receipts for pack in one.packs}
    assert needed == {one.name for one in saved_packs(place)}
    for receipt in receipts:  # All of them can be used, not only the last one.
        target = tmp_path / receipt.id
        Backups(place).restore(target, receipt.id)
        assert files_of(target) == files_of(runs[receipt.completed])


def test_a_proven_backup_stays_until_a_later_one_is_proven(
    runs: dict[int, Path], tmp_path: Path
) -> None:
    """One pack never arrives, and the session that wrote it cannot see that."""
    place = tmp_path / "backups"
    saved(runs[0], place)
    session = Backups(place)
    proven = session.restore(tmp_path / "again").receipt.id
    lost = ""
    for completed in range(1, LAST + 1):
        with RunStore.open(runs[completed], reserve=0) as store:
            done = session.save(store)
        assert done is not None
        assert done.receipt.proven == proven
        lost = lost or next(pack.name for pack in done.receipt.packs if pack.sequence > 0)
    receipts = Backups(place).scan()[0]
    assert [one.completed for one in receipts] == [LAST, LAST - 1, LAST - 2, 0]
    # Another session on the same machine does not forget it.
    with RunStore.open(runs[LAST], reserve=0) as store:
        again = Backups(place)
        again.attach(store)
        assert again._proven == proven

    copy = tmp_path / "copy"
    shutil.copytree(place, copy)
    (copy / "packs" / lost).unlink()
    found = Backups(copy).restore(tmp_path / "rescued")
    assert (found.receipt.id, len(found.skipped)) == (proven, 3)

    session = Backups(place)
    assert session.restore(tmp_path / "later").receipt.completed == LAST
    with ManagedRun.resume(tmp_path / "later", **OPTIONS) as run:
        run.run_generation()
        session.save(run.store)
    assert proven not in {one.id for one in Backups(place).scan()[0]}


def test_nothing_is_overwritten(runs: dict[int, Path], tmp_path: Path) -> None:
    place = tmp_path / "backups"
    before: dict[str, bytes] = {}
    for completed in range(LAST + 1):
        saved(runs[completed], place)
        after = files_of(place)
        assert all(after[name] == data for name, data in before.items() if name in after)
        before = after


# Interruptions


STEPS = ("member", "state", "log", "receipt", "receipts pruned", "packs pruned")


@pytest.mark.parametrize("step", STEPS)
def test_a_failure_leaves_a_usable_backup(
    runs: dict[int, Path], two: Path, tmp_path: Path, step: str
) -> None:
    def fail(name: str) -> None:
        if name == step:
            raise OSError("the storage has no space")

    before = files_of(two)
    with pytest.raises(BackupError, match="no space"):
        save(runs[4], two, step=fail)
    assert all(files_of(two)[name] == data for name, data in before.items())
    found = Backups(two).restore(tmp_path / "again")
    assert found.receipt.completed == (3 if STEPS.index(step) < 3 else 4)
    assert files_of(tmp_path / "again") == files_of(runs[found.receipt.completed])
    # The same place works again, and what the failure left is removed.
    saved(runs[5], two)
    needed = {pack.name for one in Backups(two).scan()[0] for pack in one.packs}
    assert needed == {one.name for one in saved_packs(two)}


@pytest.mark.parametrize(
    ("step", "count"), [("member", 1), ("member", 30), ("state", 1), ("log", 1), ("receipt", 1)]
)
def test_a_killed_process_leaves_a_usable_backup(
    runs: dict[int, Path], two: Path, tmp_path: Path, step: str, count: int
) -> None:
    script = Path(__file__).with_name("backup_child.py")
    command = [sys.executable, str(script), str(runs[4]), str(two), step, str(count)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == -signal.SIGKILL, done.stderr
    found = Backups(two).restore(tmp_path / "again")
    assert found.receipt.completed == (4 if step == "receipt" else 3)
    verify(tmp_path / "again")
    saved(runs[5], two)
    Backups(two).restore(tmp_path / "later")
    assert files_of(tmp_path / "later") == files_of(runs[5])


def test_a_failure_does_not_end_the_session(
    runs: dict[int, Path], two: Path, tmp_path: Path
) -> None:
    is_broken = True

    def fail(name: str) -> None:
        if is_broken and name == "log":
            raise OSError("the storage does not answer")

    with RunStore.open(runs[4], reserve=0) as store:
        backups = Backups(two, step=fail)
        backups.attach(store)
        for _ in range(2):
            with pytest.raises(BackupError, match="does not answer"):
                backups.save(store)
        is_broken = False
        assert backups.save(store) is not None
    Backups(two).restore(tmp_path / "again")
    assert files_of(tmp_path / "again") == files_of(runs[4])


# Damage


def cut(path: Path) -> None:
    os.truncate(path, path.stat().st_size // 2)


def flip(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)


def empty(path: Path) -> None:
    os.truncate(path, 0)


DAMAGE: dict[str, Callable[[Path], None]] = {
    "cut": cut,
    "flipped": flip,
    "empty": empty,
    "missing": Path.unlink,
}


@pytest.mark.parametrize("how", DAMAGE)
@pytest.mark.parametrize("kind", ["receipt", "log", "state"])
def test_a_damaged_backup_is_skipped_and_reported(
    runs: dict[int, Path], two: Path, tmp_path: Path, kind: str, how: str
) -> None:
    newest, before = Backups(two).scan()[0]
    if kind == "receipt":
        path = two / "receipts" / f"{newest.id}.json"
    else:
        own = {pack.name for pack in newest.packs} - {pack.name for pack in before.packs}
        (name,) = (one for one in own if one.split(".")[1] == kind)
        path = two / "packs" / name
    DAMAGE[how](path)
    found = Backups(two).restore(tmp_path / "again")
    assert found.receipt == before
    # A receipt that never arrived cannot be reported. Everything else is.
    assert set(found.skipped) == (set() if (kind, how) == ("receipt", "missing") else {newest.id})
    assert files_of(tmp_path / "again") == files_of(runs[2])


def test_what_was_skipped_is_replaced_later(
    runs: dict[int, Path], two: Path, tmp_path: Path
) -> None:
    """A damaged backup is no second history, and it disappears after enough good ones."""
    newest = Backups(two).scan()[0][0]
    flip(two / "packs" / newest.packs[-1].name)
    backups = Backups(two)
    backups.restore(tmp_path / "again")
    with ManagedRun.resume(tmp_path / "again", **OPTIONS) as run:
        for number in range(3):
            run.run_generation()
            run.evaluate()
            found = backups.save(run.store)
            assert found is not None
            assert newest.id in found.receipt.superseded
            names = {one.id for one in Backups(two).scan()[0]}
            assert (newest.id in names) == (number < 2)
    needed = {pack.name for one in Backups(two).scan()[0] for pack in one.packs}
    assert needed == {one.name for one in saved_packs(two)}


def test_without_a_usable_backup_nothing_appears(two: Path, tmp_path: Path) -> None:
    for path in saved_packs(two):
        flip(path)
    with pytest.raises(BackupError, match="can be used") as error:
        Backups(two).restore(tmp_path / "again")
    assert str(error.value).count("checksum") == 2
    with pytest.raises(BackupError, match="there is none"):
        Backups(tmp_path / "nothing").restore(tmp_path / "again")
    assert not (tmp_path / "again").exists()
    assert sorted(one.name for one in tmp_path.iterdir()) == ["backups"]


def test_a_backup_replaces_no_directory(two: Path, tmp_path: Path) -> None:
    (tmp_path / "again").mkdir()
    with pytest.raises(BackupError, match="exists already"):
        Backups(two).restore(tmp_path / "again")


def test_files_of_others_do_not_matter(runs: dict[int, Path], two: Path, tmp_path: Path) -> None:
    for name in (".DS_Store", "desktop.ini", "receipts/copy of r.json", "packs/notes.txt"):
        (two / name).write_text("?")
    Backups(two).restore(tmp_path / "again")
    saved(runs[4], two)
    assert (two / "packs/notes.txt").exists()


# Two sessions


def test_a_session_does_not_continue_the_history_of_another_one(
    runs: dict[int, Path], two: Path, tmp_path: Path
) -> None:
    one, other = Backups(two), Backups(two)
    one.restore(tmp_path / "one")
    other.restore(tmp_path / "other")
    with ManagedRun.resume(tmp_path / "one", **OPTIONS) as run:
        run.run_generation()
        assert one.save(run.store) is not None
    before = files_of(two)
    with ManagedRun.resume(tmp_path / "other", **OPTIONS) as run:
        run.run_generation()
        with pytest.raises(ForeignBackupError, match="written by somebody else"):
            other.save(run.store)
    assert files_of(two) == before
    with (
        RunStore.open(tmp_path / "other", reserve=0) as store,
        pytest.raises(ForeignBackupError, match="not a part of the history"),
    ):
        Backups(two).attach(store)


def test_two_histories_need_a_decision(runs: dict[int, Path], two: Path, tmp_path: Path) -> None:
    """Both sessions saw only their own backups, as storage that is late can show it."""
    late = tmp_path / "late"
    shutil.copytree(two, late)
    for name, place in (("one", two), ("other", late)):
        backups = Backups(place)
        backups.restore(tmp_path / name)
        with ManagedRun.resume(tmp_path / name, **OPTIONS) as run:
            run.run_generation()
            backups.save(run.store)
    shutil.copytree(late, two, dirs_exist_ok=True)
    first, second = Backups(two).scan()[0][:2]
    assert first.completed == second.completed == 4
    with pytest.raises(ForeignBackupError, match="two histories") as error:
        Backups(two).restore(tmp_path / "again")
    assert first.id in str(error.value)
    assert second.id in str(error.value)

    backups = Backups(two)
    assert backups.restore(tmp_path / "again", second.id).receipt == second
    with ManagedRun.resume(tmp_path / "again", **OPTIONS) as run:
        run.evaluate()
        run.run_generation()
        found = backups.save(run.store)
    assert found is not None
    assert first.id in found.receipt.superseded
    # The decision is stored, so nobody has to make it again.
    assert Backups(two).restore(tmp_path / "later").receipt == found.receipt
    with pytest.raises(BackupError, match="there is no backup"):
        Backups(two).restore(tmp_path / "nothing", "r00000000-000000000000")


def test_another_run_needs_another_place(two: Path, tmp_path: Path) -> None:
    config = small8(**CHANGES, seed=1)
    with ManagedRun.create(tmp_path / "other", config, probes=False, **OPTIONS) as run:
        with pytest.raises(ForeignBackupError, match="another run"):
            Backups(two).attach(run.store)
        with pytest.raises(ForeignBackupError):  # Also if somebody forgot to ask.
            Backups(two).save(run.store)


# Names and contents that nobody should trust


@pytest.mark.parametrize(
    "name", ["../HEAD", "/etc/passwd", "HEAD", "commits/../run.json", "staging/x", "commits", "a/b"]
)
def test_a_pack_cannot_write_elsewhere(two: Path, tmp_path: Path, name: str) -> None:
    newest = Backups(two).scan()[0][0]
    pack = [one for one in newest.packs if one.snapshot][-1]  # Only the newest backup needs it.
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as archive:
        info = tarfile.TarInfo(name)
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    content = data.getvalue()
    (two / "packs" / pack.name).write_bytes(content)
    forged = replace(pack, bytes=len(content), sha256=sha256_of(content))
    packs = tuple(forged if one == pack else one for one in newest.packs)
    path = two / "receipts" / f"{newest.id}.json"
    path.write_bytes(replace(newest, packs=packs).to_bytes())
    found = Backups(two).restore(tmp_path / "again")
    assert "cannot contain" in found.skipped[newest.id]


@pytest.mark.parametrize("name", ["../x", "p1", "p00000001-0123456789ab.log.tgz/x", ""])
def test_a_receipt_cannot_name_other_files(name: str) -> None:
    with pytest.raises(StateError, match="no pack"):
        Pack(name, 1, "0" * 64)


def test_a_receipt_is_read_exactly(two: Path) -> None:
    receipt = Backups(two).scan()[0][0]
    assert Receipt.from_bytes(receipt.to_bytes()) == receipt
    with pytest.raises(StateError, match="checksum"):
        Receipt.from_bytes(receipt.to_bytes().replace(b'"completed":3', b'"completed":4'))
    with pytest.raises(StateError):
        Receipt.from_bytes(dumps({"receipt": {}, "sha256": sha256_of(b"{}")}))


# The lease


class Clock:
    """A time that only changes when a test says so."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        """Return the time."""
        return self.now


def lease(place: Path, clock: Clock, **options: Any) -> Lease:
    return Lease(place, clock=clock, **{"every": 1000, "stale": 60, **options})


def test_a_second_session_waits_until_the_first_one_is_gone(tmp_path: Path) -> None:
    clock = Clock()
    one, two = lease(tmp_path, clock), lease(tmp_path, clock)
    one.acquire(settle=0)
    clock.now += 59
    with pytest.raises(BusyError, match=one.session):
        two.acquire(settle=0)
    one.require()
    clock.now += 2
    two.acquire(settle=0)
    with pytest.raises(LeaseLostError, match=two.session):
        one.require()
    one.release()  # Changes nothing, because it is not the writer any more.
    two.require()
    two.release()
    lease(tmp_path, clock).acquire(settle=0)


def test_somebody_can_take_over(tmp_path: Path) -> None:
    clock = Clock()
    one, two = lease(tmp_path, clock), lease(tmp_path, clock)
    one.acquire(settle=0)
    two.acquire(take_over=True, settle=0)
    two.require()
    with pytest.raises(LeaseLostError):
        one.require()


def test_a_damaged_lease_is_not_ignored(tmp_path: Path) -> None:
    (tmp_path / "lease.json").write_bytes(b"{")
    clock = Clock()
    clock.now = (tmp_path / "lease.json").stat().st_mtime + 10
    with pytest.raises(BusyError, match="unknown"):
        lease(tmp_path, clock).acquire(settle=0)
    clock.now += 60
    own = lease(tmp_path, clock)
    own.acquire(settle=0)
    (tmp_path / "lease.json").write_bytes(b"")
    with pytest.raises(OSError, match="cannot be read"):
        own.require()


def test_a_session_shows_that_it_lives(tmp_path: Path) -> None:
    clock, beats = Clock(), threading.Semaphore(0)

    def counted() -> float:
        beats.release()
        return clock()

    own = Lease(tmp_path, clock=counted, every=0.001, stale=60)
    with own:
        own.acquire(settle=0)
        clock.now += 1000
        while beats.acquire(timeout=0):
            pass
        for _ in range(6):  # Each sign reads the clock twice.
            assert beats.acquire(timeout=30)
        with pytest.raises(BusyError, match="0 s ago"):
            lease(tmp_path, clock).acquire(settle=0)
    lease(tmp_path, clock).acquire(settle=0)
