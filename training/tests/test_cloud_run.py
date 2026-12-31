"""A session on a machine that can disappear continues one run, within its limits, and only once."""

import argparse
import json
import os
import shutil
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import cloud_run  # noqa: E402
from checkpoint_child import SMALL  # noqa: E402
from cloud_run import Clock, Limits, compare_reference  # noqa: E402
from evaluation_child import protocol  # noqa: E402
from rinchess_rl.checkpoint import Backups, Lease, ManagedRun, inspect, verify  # noqa: E402
from rinchess_rl.checkpoint.identity import identity_document  # noqa: E402
from rinchess_rl.evaluation import Cadence, RunEvaluation, pilot_evaluation  # noqa: E402
from rinchess_rl.population import pilot8_config, smoke8_config  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")


# Limits


def test_the_first_limit_ends_a_session() -> None:
    limits = Limits(target=200, hours=8, units=6, units_per_hour=2, used=30, margin=10)
    assert limits.seconds == 2.5 * 3600  # Three hours are paid, and half an hour is over.
    assert Limits(target=200, hours=1, units=6, units_per_hour=2).seconds == 3600
    assert limits.estimated_units(1800) == pytest.approx(2)
    assert Limits(target=200, hours=1).estimated_units(3600) is None
    assert limits.end(10, 10, 1000) == 200
    assert limits.end(10, 10, 100) == 100
    assert Limits(target=200, hours=1, generations=5).end(10, 10, 1000) == 15
    assert limits.end(300, 300, 1000) == 300


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"units": 5}, "units-per-hour"),
        ({"margin": 60}, "nothing could begin"),
        ({"used": 55}, "nothing could begin"),
        ({"units": 0.1, "units_per_hour": 2}, "nothing could begin"),
    ],
)
def test_limits_that_leave_nothing(changes: dict[str, float], message: str) -> None:
    values: dict[str, Any] = {"target": 200, "hours": 1} | changes
    with pytest.raises(ValueError, match=message):
        Limits(**values)


def test_no_generation_begins_that_would_not_end() -> None:
    time = [1000.0]
    clock = Clock(Limits(target=9, hours=1, margin=10), None, lambda: time[0])
    assert clock.has_time()  # Nobody knows how long the first one takes.
    clock.add(600)
    clock.add(400)
    assert clock.needed() == 750
    time[0] += 3000 - 750
    assert clock.has_time()
    time[0] += 1
    assert not clock.has_time()
    assert not clock.is_over
    time[0] += 750
    assert clock.is_over
    for _ in range(3):
        clock.add(80)
    assert clock.needed() == 100  # Only the last three count.
    known = Clock(Limits(target=9, hours=1, margin=10), 2500.0, lambda: time[0])
    assert not known.has_time()


# The reference


def a_reference(seed: int = 0, **changes: Any) -> dict[str, Any]:
    """Return the run.json of an earlier run on another device."""
    evaluation = RunEvaluation(pilot_evaluation(seed=1, device="mps"), 1000)
    return identity_document(pilot8_config(seed=seed, **changes), "new", evaluation=evaluation)


def test_only_seed_and_device_may_differ() -> None:
    evaluation = RunEvaluation(pilot_evaluation(seed=1, device="cuda"), 1000)
    config = pilot8_config(seed=2)
    assert compare_reference(a_reference(), config, evaluation) == []
    (found,) = compare_reference(a_reference(batch_size=128), config, evaluation)
    assert "batch_size" in found
    other = RunEvaluation(pilot_evaluation(seed=0, device="cuda"), 500)
    wrong = compare_reference(a_reference(), config, other)
    places = {one.partition(":")[0].rpartition(".")[2] for one in wrong}
    assert places == {"limit", "name", "seed"}
    without = identity_document(pilot8_config(seed=0), "new")
    assert "no evaluation" in compare_reference(without, config, evaluation)[-1]


# Whole sessions


def few_games(*, seed: int, device: str) -> Any:
    """Return an evaluation with games after two and four generations."""
    return protocol(9, cadence=Cadence(league=4, history=2, major=8)).definition


@pytest.fixture
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Use very small networks, a clean revision, and no waiting."""

    def make(**options: Any) -> Any:
        return smoke8_config(model=SMALL, **options)

    monkeypatch.setitem(cloud_run.CONFIGURATIONS, "smoke8", (make, few_games))
    monkeypatch.setattr(cloud_run, "LIMIT", 9)
    use_revision(monkeypatch, "aaa")
    acquire = Lease.acquire
    monkeypatch.setattr(Lease, "acquire", lambda self, **one: acquire(self, settle=0, **one))
    return tmp_path


def use_revision(monkeypatch: pytest.MonkeyPatch, name: str, *, is_dirty: bool = False) -> None:
    source = {"source": {"tested": name, "is_dirty": is_dirty}}
    monkeypatch.setattr(cloud_run, "source_versions", lambda: source)


def program(place: Path, command: str, *options: str, run: str = "run") -> int:
    """Run the program, and return its status. A message is printed as the interpreter does."""
    arguments = [command, str(place / "backups")]
    if command in ("start", "resume"):
        paths = [str(place / run), str(place / "backups")]
        arguments = [command, *paths, "--device", "cpu", "--hours", "5", "--workers", "1"]
        if "--target" not in options:
            arguments += ["--target", "2"]
    if command == "start":
        arguments += ["--config", "smoke8", "--seed", "2"]
        if "--reference" not in options:
            arguments.append("--without-reference")
    usual = sys.argv
    sys.argv = ["cloud_run.py", *arguments, *options]
    try:
        cloud_run.main()
    except SystemExit as end:
        if isinstance(end.code, int):
            return end.code
        print(end.code)
        return 1
    finally:
        sys.argv = usual
    return 0


def completed(place: Path) -> int:
    """Return how far the newest backup is."""
    return Backups(place / "backups").scan()[0][0].completed


def test_a_run_survives_its_machine(place: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert program(place, "start") == 0
    text = capsys.readouterr().out
    assert "NOT COMPARED" in text
    assert "the target of 2 generations is reached" in text
    assert completed(place) == 2
    shutil.rmtree(place / "run")  # The machine is gone.
    assert program(place, "resume", "--target", "3") == 0
    assert "restored G2" in capsys.readouterr().out
    assert completed(place) == 3
    verify(place / "run")
    assert (place / "backups/reports").is_dir()
    assert len(list((place / "backups/logs").iterdir())) == 2
    assert program(place, "status", "--check") == 0
    assert "complete" in capsys.readouterr().out


def test_two_machines_make_the_same_run_as_one(place: Path) -> None:
    assert program(place, "start", "--target", "3") == 0
    shutil.move(place / "backups", place / "first")
    assert program(place, "start", "--target", "1", run="other") == 0
    shutil.rmtree(place / "other")
    assert program(place, "resume", "--target", "3", run="other") == 0
    states = []
    for name in ("run", "other"):
        with ManagedRun.resume(place / name, "cpu", workers=1, reserve=0) as run:
            learners = run.population.capture().learners
            states.append(
                {
                    f"{one}/{part}": tensor
                    for one in learners
                    for part, tensor in learners[one].tensors()
                }
            )
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(tensor, states[1][name]) for name, tensor in states[0].items())


def test_repeating_a_command_changes_nothing(
    place: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert program(place, "start", "--target", "1") == 0
    head = inspect(place / "run")["head"]
    assert program(place, "start", "--target", "1") == 1
    assert "there is a run in" in capsys.readouterr().out
    assert program(place, "start", "--target", "1", run="second") == 1
    assert "there are backups in" in capsys.readouterr().out
    assert not (place / "second").exists()
    for _ in range(2):
        assert program(place, "resume", "--target", "1") == 0
    assert inspect(place / "run")["head"] == head
    assert completed(place) == 1


def test_resume_never_begins_a_run(place: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert program(place, "resume") == 1
    assert "neither a run" in capsys.readouterr().out
    assert not (place / "run").exists()


def test_additional_generations_and_the_limit(
    place: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud_run, "LIMIT", 2)
    assert program(place, "start", "--target", "9", "--generations", "1") == 0
    assert "has made its 1 generations" in capsys.readouterr().out
    assert completed(place) == 1
    assert program(place, "resume", "--target", "9") == 0
    assert "complete after 2 generations" in capsys.readouterr().out
    assert completed(place) == 2


def test_other_code_needs_a_decision(
    place: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_revision(monkeypatch, "aaa", is_dirty=True)
    assert program(place, "start") == 1
    assert "uncommitted changes" in capsys.readouterr().out
    use_revision(monkeypatch, "aaa")
    assert program(place, "start", "--target", "1") == 0
    use_revision(monkeypatch, "bbb")
    assert program(place, "resume") == 1
    assert "made with the revision aaa" in capsys.readouterr().out
    assert completed(place) == 1
    assert program(place, "resume", "--accept-revision") == 0
    assert completed(place) == 2


def test_a_wrong_reference_begins_nothing(place: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = place / "run.json"
    path.write_text(json.dumps(a_reference()))
    assert program(place, "start", "--reference", str(path)) == 1
    assert "another experiment" in capsys.readouterr().out
    assert not (place / "run").exists()
    assert not (place / "backups").exists()


@pytest.mark.parametrize("text", ["{", "[]", "3", '{"a": NaN}'])
def test_a_damaged_reference_begins_nothing(
    place: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    path = place / "run.json"
    path.write_text(text)
    assert program(place, "start", "--reference", str(path)) == 1
    assert "run.json" in capsys.readouterr().out
    assert not (place / "run").exists()


def test_a_request_ends_a_session(
    place: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    usual = ManagedRun.run_generation

    def requested(run: ManagedRun) -> Any:
        found = usual(run)
        assert program(place, "stop") == 0
        return found

    monkeypatch.setattr(ManagedRun, "run_generation", requested)
    assert program(place, "start", "--target", "5") == 0
    assert "somebody asked for the end" in capsys.readouterr().out
    assert completed(place) == 1
    # The request was for that session only.
    monkeypatch.setattr(ManagedRun, "run_generation", usual)
    assert program(place, "resume", "--target", "2") == 0
    assert completed(place) == 2


def test_an_interruption_waits_and_a_second_one_does_not(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usual, times = ManagedRun.run_generation, 1

    def interrupted(run: ManagedRun) -> Any:
        for _ in range(times):
            os.kill(os.getpid(), signal.SIGINT)
        return usual(run)

    monkeypatch.setattr(ManagedRun, "run_generation", interrupted)
    before = signal.getsignal(signal.SIGINT)
    assert program(place, "start", "--target", "5") == 0
    assert completed(place) == 1
    times = 2
    assert program(place, "resume", "--target", "5") == 130
    assert signal.getsignal(signal.SIGINT) is before
    assert completed(place) == 1
    monkeypatch.setattr(ManagedRun, "run_generation", usual)
    assert program(place, "resume", "--target", "2") == 0


def test_a_session_ends_if_nothing_can_be_saved(
    place: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert program(place, "start", "--target", "1") == 0
    usual = Backups._write_pack

    def broken(*_: Any, **__: Any) -> Any:
        raise OSError("the storage is full")

    monkeypatch.setattr(Backups, "_write_pack", broken)
    assert program(place, "resume", "--target", "8", "--unsaved", "2") == 1
    text = capsys.readouterr().out
    assert "2 generations are only on this machine" in text
    assert "no backup of G2: the backup was not made: OSError: the storage is full" in text
    assert "no backup of G3" in text
    assert completed(place) == 1
    # Everything is still here, so nothing is played again.
    monkeypatch.setattr(Backups, "_write_pack", usual)
    assert program(place, "resume", "--target", "3") == 0
    assert completed(place) == 3


def test_another_session_is_not_disturbed(place: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert program(place, "start", "--target", "1") == 0
    other = Lease(place / "backups")
    other.acquire()
    try:
        assert program(place, "resume") == 1
        assert f"the session {other.session}" in capsys.readouterr().out
        assert program(place, "resume", run="elsewhere") == 1
        assert not (place / "elsewhere").exists()
    finally:
        other.release()
    assert program(place, "resume") == 0


def test_a_session_of_this_machine_that_died_does_not_block(place: Path) -> None:
    assert program(place, "start", "--target", "1") == 0
    dead = Lease(place / "backups")
    dead._write(is_active=True)
    options = argparse.Namespace(run=place / "run")
    cloud_run.session_file(options).write_text(dead.session)
    assert program(place, "resume") == 0
    assert completed(place) == 2


def test_a_session_that_was_replaced_stops(
    place: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    usual = ManagedRun.run_generation

    def replaced(run: ManagedRun) -> Any:
        found = usual(run)
        Lease(place / "backups")._write(is_active=True)
        return found

    monkeypatch.setattr(ManagedRun, "run_generation", replaced)
    assert program(place, "start", "--target", "5") == 1
    assert "LeaseLostError" in capsys.readouterr().out
    assert completed(place) == 0
    assert inspect(place / "run")["completed"] == 1


def test_directories_must_differ(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert program(tmp_path, "resume", run="backups/run") == 2
    assert "different directories" in capsys.readouterr().err
