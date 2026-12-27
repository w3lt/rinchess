"""Recoveries and forks of a small run."""

import json
import shutil
from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import SMALL, fake_schedule  # noqa: E402
from mutants import mutant  # noqa: E402
from population_cases import EVERYTHING, different, smoke, without_times  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    ControlError,
    ManagedRun,
    StateError,
    branches,
    fork,
    inspect,
    recover,
    survey,
    verify,
)
from rinchess_rl.checkpoint.snapshot import Snapshot, read_snapshot  # noqa: E402
from rinchess_rl.checkpoint.store import RunStore  # noqa: E402
from rinchess_rl.population import action_probabilities, load_exported  # noqa: E402
from rinchess_rl.population.variants import EXPLORATORY, FREE  # noqa: E402
from rinchess_rl.replay.identity import Source  # noqa: E402
from rinchess_rl.replay.state import renamed  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

OPTIONS: dict[str, Any] = {"probes": False, "reserve": 0}
CHANGES: dict[str, Any] = {**EVERYTHING, "model": SMALL}


def files_of(directory: Path) -> dict[str, bytes]:
    return {
        str(one.relative_to(directory)): one.read_bytes()
        for one in directory.rglob("*")
        if one.is_file()
    }


@pytest.fixture(scope="module")
def original(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("parent") / "a"
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    with ManagedRun.create(directory, smoke(**CHANGES).config, **OPTIONS) as run:
        for _ in range(3):
            run.run_generation()
    torch.set_num_threads(count)
    return directory


@pytest.fixture
def parent(original: Path) -> Iterator[Path]:
    """Return the run of all tests, which none of them may change."""
    before = files_of(original)
    yield original
    assert files_of(original) == before


def snapshot_of(directory: Path, completed: int | None = None) -> Snapshot:
    with RunStore.read(directory) as store:
        count = store.head.completed if completed is None else completed
        (reference, *_) = [one.snapshot for one in store.history if one.completed == count]
        return read_snapshot(store.snapshot(reference), reference)


def names(directory: Path) -> dict[int, str]:
    return {one["completed"]: one["snapshot"] for one in inspect(directory)["snapshots"]}


# Forks


def test_a_matched_fork_does_the_same(parent: Path, tmp_path: Path) -> None:
    fork(parent, tmp_path / "b", "child/1", "a control", reserve=0)
    shutil.copytree(parent, tmp_path / "a")
    one, two = snapshot_of(parent), snapshot_of(tmp_path / "b")
    assert two.randomness.differences(one.randomness) == []
    assert different(back(two), one.state) == []

    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        first, source = run.run_generation().report, run.population.capture()
    shutil.rmtree(tmp_path / "a")  # The child does not need its parent.
    with ManagedRun.resume(tmp_path / "b", **OPTIONS) as run:
        second = run.run_generation().report
        child = run.population.capture()
        assert run.boundary.first_mate == one.state.boundary.first_mate
        digest = run.config.digest()
    expected, found = without_times(first), without_times(second)
    assert found.pop("run") == "child/1"
    assert found.pop("configuration") == digest != expected.pop("configuration")
    assert expected.pop("run") == "smoke"
    text = json.dumps(found, sort_keys=True).replace("child/1/", "smoke/")
    assert text == json.dumps(expected, sort_keys=True)
    child = replace(child, memory=renamed(child.memory, "smoke"))
    assert [
        n for n in different(child, source) if n not in ("config", "ancestry", "boundary")
    ] == []
    assert child.boundary.carry == source.boundary.carry

    # The new games came from inherited ones, and all of them belong to the child now.
    games = snapshot_of(tmp_path / "b").state.memory.games().values()
    derived = [one.start for one in games if one.id.generation == 3 and one.start.lineage]
    assert derived
    assert {one.realized for one in derived} == {Source.ALTERNATIVE}
    assert all(one.run == "child/1" == one.lineage.parent.run for one in derived if one.lineage)
    assert verify(tmp_path / "b").commits == 2


def back(snapshot: Snapshot) -> Any:
    """Return the state of a child as if it was that of its parent."""
    state = snapshot.state
    config = replace(state.config, run="smoke")
    return replace(state, config=config, memory=renamed(state.memory, "smoke"), ancestry=())


def test_what_a_fork_says_about_itself(parent: Path, tmp_path: Path) -> None:
    fork(parent, tmp_path / "b", "b", "less noise", schedules={"delta": "free"}, reserve=0)
    fork(tmp_path / "b", tmp_path / "c", "c", "a control of it", reserve=0)
    found = inspect(tmp_path / "b")
    receipt = found["receipt"]
    source = inspect(parent)
    assert (found["run"], found["kind"], found["completed"]) == ("b", "fork", 3)
    assert found["label"] == "smoke"
    assert receipt["parent"]["commit"] == source["head"]
    assert receipt["parent"]["configuration_sha256"] == source["configuration"]
    assert (receipt["reason"], receipt["resets"]) == ("less noise", [])
    assert receipt["overrides"] == {
        "delta": {"variant": {"from": EXPLORATORY.to_dict(), "to": FREE.to_dict()}}
    }
    state = snapshot_of(tmp_path / "c").state
    assert [(one.run, one.until) for one in state.ancestry] == [("smoke", 3), ("b", 3)]
    assert state.boundary.report == snapshot_of(parent).state.boundary.report
    assert not (tmp_path / "b" / "generations.jsonl").exists()  # No work of its own yet.
    for wrong in ("smoke", "b", "c"):
        with pytest.raises(StateError, match="another name"):
            fork(tmp_path / "c", tmp_path / "d", wrong, "x")
    assert not (tmp_path / "d").exists()


def test_only_the_exploration_changes(tmp_path: Path) -> None:
    """After some updates, both schedules have different temperatures."""
    changes = {**CHANGES, "warmup": 0, "batch_size": 1, "replay_ratio": Fraction(1, 4)}
    with ManagedRun.create(tmp_path / "a", smoke(**changes).config, **OPTIONS) as run:
        run.run_generation()
        updates = run.boundary.updates
    one, two = (schedule.at(updates) for schedule in (EXPLORATORY.schedule, FREE.schedule))
    assert one.epsilon == two.epsilon < 1
    assert one.temperature != two.temperature
    q, legal = np.array([[0.0, 1.0, -1.0]]), np.ones((1, 3), bool)
    assert (action_probabilities(q, legal, [one]) != action_probabilities(q, legal, [two])).all()

    fork(tmp_path / "a", tmp_path / "b", "b", "x", schedules={"delta": "free"}, reserve=0)
    before, after = snapshot_of(tmp_path / "a"), snapshot_of(tmp_path / "b")
    assert different(back(after), before.state) == ["config"]
    reports = []
    for name in ("a", "b"):
        with ManagedRun.resume(tmp_path / name, **OPTIONS) as run:
            reports.append(run.run_generation().report.to_dict())
            assert run.boundary.updates > updates
    policies = [
        {agent: found["policy"]["temperature"] for agent, found in report["agents"].items()}
        for report in reports
    ]
    assert policies[0]["delta"] == one.temperature
    assert policies[1] == dict.fromkeys(policies[1], two.temperature)


def test_a_fork_is_exported_with_what_it_changed(parent: Path, tmp_path: Path) -> None:
    fork(parent, tmp_path / "b", "b", "x", schedules={"delta": "free"}, reserve=0)
    with ManagedRun.resume(tmp_path / "b", **OPTIONS) as run:
        for _ in range(7):
            done = run.run_generation()
        assert done.published.commit.export is not None
        place = run.store.export(done.published.commit.export)
    found = json.loads((place / "set.json").read_bytes())
    assert found["overrides"]["delta"]["variant"]["to"]["name"] == "free"
    assert found["ancestry"][0]["run"] == "smoke"
    assert load_exported(place / "delta.pt").variant == FREE


@pytest.mark.parametrize(
    ("schedules", "message"),
    [
        ({"delta": "relational"}, "another network"),
        ({"beta": "free"}, "another network"),
        ({"delta": "exploratory"}, "nothing would change"),
        ({"delta": "unknown"}, "no variant"),
        ({"epsilon": "free"}, "no agent"),
    ],
)
def test_other_changes_are_refused(
    parent: Path, tmp_path: Path, schedules: dict[str, str], message: str
) -> None:
    with pytest.raises(StateError, match=message):
        fork(parent, tmp_path / "b", "b", "x", schedules=schedules)
    assert not (tmp_path / "b").exists()


def test_places_and_reasons_are_checked(parent: Path, tmp_path: Path) -> None:
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").touch()
    name = names(parent)[3]
    for target in (tmp_path / "full", parent, parent / "b", parent.parent):
        with pytest.raises(StateError):
            fork(parent, target, "b", "x")
        with pytest.raises(StateError):
            recover(parent, target, name, "x")
    with pytest.raises(ControlError, match="needs a reason"):
        fork(parent, tmp_path / "b", "b", "")
    with pytest.raises(ControlError, match="needs a reason"):
        recover(parent, tmp_path / "b", name, "")
    with pytest.raises(StateError, match="not published by this run"):
        fork(parent, tmp_path / "b", "b", "x", selector="s00000003-000000000000")
    with RunStore.read(parent) as store:
        first = store.history[0].snapshot.id
    with pytest.raises(StateError, match="removed by the rules of retention"):
        fork(parent, tmp_path / "b", "b", "x", selector=first)
    with pytest.raises(StateError, match="removed by the rules of retention"):
        recover(parent, tmp_path / "b", first, "x")
    assert not (tmp_path / "b").exists()


# Recoveries


def test_a_recovery_goes_back(parent: Path, tmp_path: Path) -> None:
    published = recover(parent, tmp_path / "b", names(parent)[2], "a test", reserve=0)
    assert published.commit.snapshot.id == names(parent)[2]
    found = inspect(tmp_path / "b")
    assert (found["run"], found["kind"], found["completed"]) == ("smoke", "recovery", 2)
    assert found["branch"] != inspect(parent)["branch"]
    assert found["receipt"]["evidence"] == "published"
    with ManagedRun.resume(tmp_path / "b", **OPTIONS) as run:
        run.run_generation()
        again = run.population.capture()
    assert different(again, snapshot_of(parent).state) == []


def test_a_damaged_run_is_recovered_by_choice_only(parent: Path, tmp_path: Path) -> None:
    source = tmp_path / "a"
    shutil.copytree(parent, source)
    last = names(source)[3]
    (source / "snapshots" / last / "replay.bin").write_bytes(b"")
    before = files_of(source)
    with pytest.raises(StateError):
        ManagedRun.resume(source, **OPTIONS)
    found = survey(source)
    assert found.problem
    usable = [one.commit.completed for one in found.candidates if one.problem is None]
    assert usable == [1, 2]
    with pytest.raises(StateError, match="cannot be used"):
        recover(source, tmp_path / "b", last, "x")
    assert not (tmp_path / "b").exists()
    recover(source, tmp_path / "b", names(parent)[2], "a damaged memory", reserve=0)
    assert inspect(tmp_path / "b")["receipt"]["problem_of_source"] == found.problem
    after = files_of(source)
    assert {n: d for n, d in after.items() if n != "generations.jsonl"} == {
        n: d for n, d in before.items() if n != "generations.jsonl"
    }
    (source / "HEAD").unlink()
    (source / "run.json").write_bytes(b"{")
    recover(source, tmp_path / "c", names(parent)[2], "everything is damaged", reserve=0)
    with ManagedRun.resume(tmp_path / "c", **OPTIONS) as run:
        run.run_generation()


def test_a_recovery_keeps_the_control(tmp_path: Path) -> None:
    options: dict[str, Any] = OPTIONS | {"schedule": fake_schedule}
    with ManagedRun.create(tmp_path / "a", smoke(**CHANGES).config, **options) as run:
        for _ in range(3):
            run.run_generation()
        one, two = run.control.pending
        run.record_result(one, {"score": 1})
        name = run.store.head.snapshot.id
    with pytest.raises(ControlError, match="not settled"):
        fork(tmp_path / "a", tmp_path / "x", "x", "x")
    recover(tmp_path / "a", tmp_path / "b", name, "x", reserve=0)
    with ManagedRun.resume(tmp_path / "b", **options) as run:
        assert run.control.pending == (two,)
        assert run.record_result(one, {"score": 1}) is None
        run.record_result(two, {"score": 1}, stop="enough")
    with pytest.raises(ControlError, match="not settled"):
        fork(tmp_path / "b", tmp_path / "x", "x", "x")
    recover(tmp_path / "b", tmp_path / "c", name, "x", reserve=0)
    with ManagedRun.resume(tmp_path / "c", **options) as run:
        assert run.record_result(one, {"score": 1}) is None
        assert run.record_result(two, {"score": 1}, stop="enough") is None
        with pytest.raises(ControlError, match="enough"):
            run.run_generation()
    assert not (tmp_path / "x").exists()


# Tests of the tests


def test_changing_the_identity_of_the_parent_would_be_noticed(parent: Path, tmp_path: Path) -> None:
    shutil.copytree(parent, tmp_path / "a")
    before = files_of(tmp_path / "a")
    broken = mutant(
        branches,
        "    identity = identity_document(changed, ",
        "    (source / 'run.json').write_bytes(b'{}')\n    identity = identity_document(changed, ",
    )
    broken.fork(tmp_path / "a", tmp_path / "b", "b", "x", reserve=0)
    assert files_of(tmp_path / "a") != before
    with pytest.raises(StateError):
        verify(tmp_path / "a")
