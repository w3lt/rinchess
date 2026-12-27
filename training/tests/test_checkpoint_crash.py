"""Processes that end anywhere, and fresh processes that go on.

A kill shows what a process leaves behind. It does not show what a loss of power does, because
the system still writes everything that it was given.
"""

import json
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from population_cases import different
from rinchess_rl.checkpoint import RunStore, inspect, survey, verify
from rinchess_rl.checkpoint.snapshot import Snapshot, read_snapshot

CHILD = Path(__file__).with_name("checkpoint_child.py")


def child(*tasks: dict[str, Any]) -> int:
    command = [sys.executable, str(CHILD), *(json.dumps(one) for one in tasks)]
    done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
    assert done.returncode in (0, -signal.SIGKILL), done.stderr
    return done.returncode


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two generations, and an uninterrupted control with four, each by its own process."""
    place = tmp_path_factory.mktemp("runs")
    for name, count in (("two", 2), ("four", 4)):
        assert (
            child({"action": "create", "directory": str(place / name), "generations": count}) == 0
        )
    return place


def boundaries(directory: Path) -> dict[int, Snapshot]:
    with RunStore.read(directory) as store:
        return {
            one.completed: read_snapshot(store.snapshot(one.snapshot), one.snapshot)
            for one in store.history
            if store.snapshot(one.snapshot).is_dir()
        }


def reports(directory: Path) -> list[dict[str, Any]]:
    """Return all reports by the authoritative history, without times."""
    found = []
    with RunStore.read(directory) as store:
        for commit in store.history:
            if commit.event.kind == "generation":
                report = json.loads(store.event(commit)["report"]["document"])
                for name in ("seconds", "plies_per_second_of_collection", "memory"):
                    del report[name]
                for agent in report["agents"].values():
                    agent.pop("seconds", None)  # Only a tournament has them.
                found.append(report)
    return found


def assert_same_run(one: Path, two: Path) -> None:
    """Compare all boundaries that both have, all reports, and the summaries."""
    first, second = boundaries(one), boundaries(two)
    assert first.keys() == second.keys()
    for count, snapshot in first.items():
        assert different(snapshot.state, second[count].state) == [], count
        assert snapshot.randomness.differences(second[count].randomness) == []
    assert reports(one) == reports(two)
    lines = (one / "generations.jsonl").read_text().splitlines()
    assert [json.loads(line)["generation"] for line in lines] == list(range(len(reports(one))))


def test_a_fresh_process_continues_bit_for_bit(runs: Path, tmp_path: Path) -> None:
    shutil.copytree(runs / "two", tmp_path / "a")
    assert child({"action": "resume", "directory": str(tmp_path / "a"), "generations": 1}) == 0
    assert child({"action": "resume", "directory": str(tmp_path / "a"), "generations": 1}) == 0
    assert_same_run(tmp_path / "a", runs / "four")
    state = boundaries(tmp_path / "a")[4].state
    assert state.boundary.carry > 0
    assert all(one.replacements for one in state.memory.members.values())
    assert verify(tmp_path / "a").games == len(state.memory.games())


KILLS = {
    "learning gamma": 2,
    "payload learner-beta.bin": 2,
    "manifest": 2,
    "snapshots renamed": 2,
    "commit": 2,
    "head written": 2,
    "head replaced": 3,
    "published": 3,
    "prune renamed": 3,
}
"""Where a process is killed in its third generation, and which boundary is valid then."""


@pytest.fixture(scope="module")
def killed(runs: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Kill one process at each step, then let fresh processes finish all of the runs."""
    place = tmp_path_factory.mktemp("killed")

    def kill(name: str) -> None:
        shutil.copytree(runs / "two", directory := place / name)
        task = {"action": "resume", "directory": str(directory), "generations": 1, "kill": name}
        assert child(task) == -signal.SIGKILL
        shutil.copytree(directory, place / f"{name}, as it was")
        assert inspect(directory)["completed"] == KILLS[name]

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(kill, KILLS))
    tasks = [
        {"action": "resume", "directory": str(place / name), "generations": 4 - valid}
        for name, valid in KILLS.items()
    ]
    with ThreadPoolExecutor(3) as pool:
        assert list(pool.map(lambda n: child(*tasks[n::3]), range(3))) == [0, 0, 0]
    return place


@pytest.mark.parametrize("name", KILLS)
def test_a_killed_process_loses_and_repeats_nothing_published(
    runs: Path, killed: Path, name: str
) -> None:
    before = killed / f"{name}, as it was"
    found = survey(before)
    assert found.problem is None
    assert [one.commit.completed for one in found.candidates if one.evidence == "published"] == (
        list(range(KILLS[name] + 1))
    )
    assert verify(before).commits == KILLS[name] + 1
    if KILLS[name] == 2:
        assert_same_boundary(boundaries(before)[2], boundaries(runs / "two")[2])
    # What was left over is shown, and is still there after another process went on.
    leftovers = set(inspect(before)["leftovers"])
    assert bool(leftovers) == (name not in ("learning gamma", "head replaced", "published"))
    kept = {one for one in leftovers if "pruned-" not in one}
    assert set(inspect(killed / name)["leftovers"]) == kept
    assert_same_run(killed / name, runs / "four")


def assert_same_boundary(one: Snapshot, two: Snapshot) -> None:
    assert different(one.state, two.state) == []
    assert one.state.boundary == two.state.boundary


@pytest.mark.parametrize(("kill", "is_published"), [("commit", False), ("head replaced", True)])
def test_a_killed_evaluation_counts_once(
    runs: Path, tmp_path: Path, kill: str, is_published: bool
) -> None:
    shutil.copytree(runs / "two", tmp_path / "a")
    task = {"action": "resume", "directory": str(tmp_path / "a"), "has_evaluation": True}
    assert child(task | {"generations": 1, "kill": kill}) == -signal.SIGKILL
    found = inspect(tmp_path / "a")
    assert (found["completed"], found["results"]) == (3, 1 + is_published)
    assert len(found["control"]["pending"]) == 1 - is_published
    assert child(task | {"generations": 1}) == 0
    with RunStore.read(tmp_path / "a") as store:
        kinds = [one.event.kind for one in store.history]
        assert kinds == ["new", *["generation"] * 3, "result", "result", "generation"]
        assert len(store.results()) == 2
    # The evaluation has changed nothing in the training.
    assert_same_run(tmp_path / "a", runs / "four")


def test_a_killed_schedule_leaves_no_trace(runs: Path, tmp_path: Path) -> None:
    """Global random numbers of an evaluation do not matter, wherever the process ends."""
    shutil.copytree(runs / "two", tmp_path / "a")
    task = {"action": "resume", "directory": str(tmp_path / "a"), "is_greedy": True}
    assert child(task | {"generations": 1, "kill": "schedule"}) == -signal.SIGKILL
    found = inspect(tmp_path / "a")
    assert (found["completed"], found["control"]["pending"]) == (2, [])
    assert child(task | {"generations": 1}) == 0
    assert child(task | {"generations": 1}) == 0
    assert_same_run(tmp_path / "a", runs / "four")


def test_an_evaluation_in_one_process_leaves_no_trace(runs: Path, tmp_path: Path) -> None:
    shutil.copytree(runs / "two", tmp_path / "a")
    task = {"action": "resume", "directory": str(tmp_path / "a"), "is_greedy": True}
    assert child(task | {"generations": 2}) == 0
    assert_same_run(tmp_path / "a", runs / "four")
