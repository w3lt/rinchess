"""Agents that learn at the same time learn the same, and leave nothing behind if they fail."""

import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import parallel_child  # noqa: E402
from checkpoint_child import SMALL  # noqa: E402
from eight_cases import IDS, small8  # noqa: E402
from population_cases import EVERYTHING, different, without_times  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    Population,
    PopulationConfig,
    PopulationInvalidError,
    parallel,
    smoke_config,
)
from rinchess_rl.population.parallel import LearningError  # noqa: E402
from rinchess_rl.population.weights import fingerprint  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

PAID = smoke_config(model=SMALL, warmup=0, replay_ratio=Fraction(2, 3))
"""Two updates of each of the four agents in every generation."""


def population(config: PopulationConfig, learners: int = 1) -> Population:
    return Population(config, probes=False, workers=1, learners=learners)


def assert_equal(one: Population, two: Population) -> None:
    """Compare everything that later generations depend on, and what others get."""
    assert different(one.capture(), two.capture()) == []
    for name in one.config.variants:
        first, second = one.exported(name), two.exported(name)
        assert (first.updates, first.generation) == (second.updates, second.generation)
        assert fingerprint(first.agent) == fingerprint(second.agent)
        assert fingerprint(two.learner(name).online) == fingerprint(second.agent)


def assert_no_process(marks: Path | None = None) -> None:
    assert multiprocessing.active_children() == []
    for path in [] if marks is None else marks.glob("process *"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)


@pytest.fixture
def marks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Let processes misbehave as ``MISBEHAVIOR`` says. None of them is alive afterwards."""
    monkeypatch.setenv("MARKS", str(tmp_path))
    monkeypatch.setattr(parallel, "work", parallel_child.work)
    # A shell can start this process without Ctrl-C.
    usual = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield tmp_path
    signal.signal(signal.SIGINT, usual)
    assert_no_process(tmp_path)


# The same results


EVENTS = PopulationConfig(run="events", seed=0, label="test", **{**EVERYTHING, "model": SMALL})
"""Its third generation has full tiers, derived starts, and a carry."""


@pytest.mark.parametrize("learners", [2, 3])
def test_several_learners_change_nothing(learners: int) -> None:
    one, two = population(EVENTS), population(EVENTS, learners)
    for _ in range(4):
        first, second = one.run_generation(), two.run_generation()
        assert without_times(first) == without_times(second)
        assert_equal(one, two)  # The next games depend on it.
    assert one.boundary.updates > 0
    assert one.boundary.carry > 0
    assert_no_process()
    # The next batches are the same too.
    for name in AGENTS:
        assert one.memory.draw(name, 16).ids == two.memory.draw(name, 16).ids


def test_all_eight_at_the_same_time_change_nothing() -> None:
    config = small8(warmup=0, replay_ratio=Fraction(1, 2))
    one, two = population(config), population(config, 8)
    for _ in range(2):
        first, second = one.run_generation(), two.run_generation()
        assert without_times(first) == without_times(second)
        assert_equal(one, two)
    assert one.boundary.updates == 7
    found = second.to_dict()
    assert found["learners"]["count"] == len(found["learners"]["processes"]) == 8
    assert list(found["learners"]["agents"]) == list(IDS)
    assert all(one["seconds"]["learning"] > 0 for one in found["agents"].values())


def test_who_finishes_first_changes_nothing(marks: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISBEHAVIOR", "reverse")
    monkeypatch.setenv("ORDER", " ".join(AGENTS))
    one, two = population(PAID), population(PAID, 4)
    first, second = one.run_generation(), two.run_generation()
    times = {name: (marks / f"done {name}").stat().st_mtime_ns for name in AGENTS}
    assert sorted(AGENTS, key=times.__getitem__) == list(AGENTS)[::-1]
    assert without_times(first) == without_times(second)
    assert_equal(one, two)
    # And the order in which they begin.
    three = population(PAID, 2)
    monkeypatch.setattr(parallel, "work", USUAL_WORK)
    three.run_generation(order=AGENTS[::-1])
    assert_equal(one, three)


USUAL_WORK = parallel.work


def test_a_restored_run_can_use_another_number() -> None:
    one, two = population(EVENTS), population(EVENTS)
    for learners in (1, 3, 1, 4):
        two = Population.restored(two.capture(), probes=False, workers=1, learners=learners)
        assert without_times(one.run_generation()) == without_times(two.run_generation())
        assert_equal(one, two)


def test_without_updates_no_process_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any) -> None:
        raise AssertionError("a process was started")

    monkeypatch.setattr(parallel, "_start", refuse)
    one = population(smoke_config(model=SMALL), 4)
    report = one.run_generation().to_dict()
    assert report["budget"]["completed_steps_per_learner"] == 0
    assert "learners" not in report
    with pytest.raises(AssertionError, match="was started"):  # The second one learns.
        one.run_generation()


def test_the_networks_stay_the_same_objects() -> None:
    one = population(PAID, 4)
    learners = {name: one.learner(name) for name in AGENTS}
    networks = {name: (each.online, each.target) for name, each in learners.items()}
    for _ in range(2):
        one.run_generation()
    for name in AGENTS:
        assert one.learner(name) is learners[name]
        assert (one.learner(name).online, one.learner(name).target) == networks[name]
        assert one._agents[name] is networks[name][0]


@pytest.mark.parametrize("learners", [0, 5, -1, True, 2.0])
def test_impossible_numbers_of_learners(learners: Any) -> None:
    with pytest.raises(ValueError, match="1 to 4 agents"):
        population(PAID, learners)


def test_the_times_of_processes_are_apart() -> None:
    one = population(PAID, 3)
    found = one.run_generation().to_dict()
    seconds, learners = found["seconds"], found["learners"]
    assert sum(value for name, value in seconds.items() if name != "all") <= seconds["all"]
    assert learners["count"] == 3
    for name in AGENTS:
        parts = learners["agents"][name]
        assert set(parts) == {"restoring", "replay to ready inputs", "learning", "sending"}
        assert all(0 < part < seconds["learning"] for part in parts.values())
        assert len(one.update_times[name]) == 2
        assert sum(one.update_times[name]) / 1e3 == pytest.approx(parts["learning"])
    for each in learners["processes"]:
        assert 0 < each["start_seconds"] < seconds["learning"]
        assert each["memory"]["process_peak_resident"] > 0


# Failures


def assert_lost(
    one: Population, error: type[BaseException], message: str | None, marks: Path
) -> None:
    """Expect the next generation to fail as a whole, although everything is fine later."""
    first, saved = one.boundary, one.capture()
    online, target = one.learner("alpha").online, one.learner("gamma").target
    with pytest.raises(error, match=message):
        one.run_generation()
    assert one.boundary is first
    assert one.problem is not None
    with pytest.raises(PopulationInvalidError):
        one.capture()
    for network in (online, target):  # Also whoever still has a network.
        with pytest.raises(Exception, match="not completed"):
            network.state_dict()
    assert_no_process(marks)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel, "work", USUAL_WORK)
        again = Population.restored(saved, probes=False, workers=1, learners=2)
        usual = Population.restored(saved, probes=False, workers=1)
        assert without_times(again.run_generation()) == without_times(usual.run_generation())
        assert_equal(again, usual)


@pytest.mark.parametrize(
    ("behavior", "message"),
    [
        ("wrong agent=beta", "alpha got a result of something else"),
        ("wrong generation=7", "something else"),
        ("wrong run=other", "something else"),
        ("wrong before=1", "something else"),
        ("wrong start=0", "something else"),
        ("wrong steps=3", "something else"),
        ("wrong updates=1", "something else"),
        ("die_first", "did not learn: its process ended with the exit code -9"),
        ("die_learning gamma", "gamma did not learn: its process ended with the exit code -9"),
        ("die_with_a_message receiving", "alpha did not learn: its process ended"),
        ("die_with_a_message sending", "did not learn: its process ended"),
    ],
)
def test_a_wrong_result_or_a_death_loses_the_generation(
    marks: Path, monkeypatch: pytest.MonkeyPatch, behavior: str, message: str
) -> None:
    monkeypatch.setenv("MISBEHAVIOR", behavior)
    # With two at the same time, the others wait when something happens to alpha.
    assert_lost(population(PAID, 2), LearningError, message, marks)


def test_an_error_after_another_agent_has_returned_loses_everything(
    marks: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MISBEHAVIOR", "fail beta")
    take, returned = parallel._take, []

    def took(one: Any) -> Any:
        result = take(one)
        returned.append(result.ticket.agent)
        parallel_child.mark("returned")
        return result

    monkeypatch.setattr(parallel, "_take", took)
    one = population(PAID, 2)
    before = one.capture()
    with pytest.raises(LearningError, match="beta did not learn: ValueError: broken") as caught:
        one.run_generation()
    assert "alpha" in returned
    assert "in perform" in caught.value.__notes__[0]  # Where it happened.
    # Not even the learner whose result was there has changed.
    assert one._learners["alpha"].updates == before.learners["alpha"].updates == 0
    assert_no_process(marks)


# Interruptions


def interrupt() -> None:
    """Do what Ctrl-C does. The system chooses the thread that gets it."""
    os.kill(os.getpid(), signal.SIGINT)


@pytest.fixture
def other_thread() -> Iterator[None]:
    """Have another thread, as PyTorch does, that gets Ctrl-C while the main one blocks it."""
    is_over = threading.Event()
    thread = threading.Thread(target=is_over.wait, daemon=True)
    thread.start()
    yield
    is_over.set()
    thread.join()


@pytest.mark.usefixtures("marks", "other_thread")
def test_ctrl_c_waits_whichever_thread_gets_it() -> None:
    usual, steps = signal.getsignal(signal.SIGINT), []

    def block() -> None:
        with parallel._uninterrupted():
            for _ in range(2):
                interrupt()
                time.sleep(0.05)
            steps.append("whole block")
        steps.append("too late")

    with pytest.raises(KeyboardInterrupt):
        block()
    assert steps == ["whole block"]
    assert signal.getsignal(signal.SIGINT) is usual
    assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())


@pytest.mark.usefixtures("marks", "other_thread")
def test_ctrl_c_reaches_the_handler_of_the_program_later() -> None:
    seen: list[int] = []
    signal.signal(signal.SIGINT, lambda number, _: seen.append(number))
    with parallel._uninterrupted():
        interrupt()
        time.sleep(0.05)
        assert seen == []
    assert seen == [signal.SIGINT]


def test_blocks_without_interruptions_work_in_any_thread() -> None:
    usual, done = signal.getsignal(signal.SIGINT), []

    def block() -> None:
        with parallel._uninterrupted():
            done.append(signal.getsignal(signal.SIGINT) is usual)

    thread = threading.Thread(target=block)
    thread.start()
    thread.join()
    assert done == [True]


def interrupt_after(marks: Path, *names: str) -> threading.Thread:
    """Interrupt once for each of these marks."""

    def wait() -> None:
        for name in names:
            parallel_child.wait_for(name, marks)
            interrupt()

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    return thread


@pytest.mark.usefixtures("other_thread")
def test_ctrl_c_while_processes_start(marks: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISBEHAVIOR", "hang")
    start, started = parallel._start, []

    def interrupted(device: Any) -> Any:
        started.append(start(device))
        if len(started) == 1:
            interrupt()
            time.sleep(0.05)  # If it were not blocked, it would come here.
        return started[-1]

    monkeypatch.setattr(parallel, "_start", interrupted)
    assert_lost(population(PAID, 2), KeyboardInterrupt, None, marks)
    assert len(started) == 4  # Two of the lost generation, and two of the one afterwards.


@pytest.mark.usefixtures("other_thread")
def test_ctrl_c_while_agents_learn(marks: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISBEHAVIOR", "hang")
    thread = interrupt_after(marks, "learning alpha")
    assert_lost(population(PAID, 2), KeyboardInterrupt, None, marks)
    thread.join()


@pytest.mark.usefixtures("other_thread")
def test_ctrl_c_twice_while_processes_end(marks: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISBEHAVIOR", "stubborn")
    monkeypatch.setattr(parallel, "PATIENCE", 0.5)
    end = parallel._end
    threads: list[threading.Thread] = []

    def interrupted(*arguments: Any) -> None:
        if not threads:  # Once now, and again when a process should have ended.
            interrupt()
            threads.append(interrupt_after(marks, "stubborn"))
        end(*arguments)

    monkeypatch.setattr(parallel, "_end", interrupted)
    assert_lost(population(PAID, 2), KeyboardInterrupt, None, marks)
    assert (marks / "stubborn").exists()


def test_processes_end_without_the_main_process(tmp_path: Path) -> None:
    folder = Path(__file__).parent
    paths = [str(folder), str(folder.parent / "examples"), str(folder.parent / "benchmarks")]
    environment = {**os.environ, "MARKS": str(tmp_path), "MISBEHAVIOR": "slow"}
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    main = subprocess.Popen(
        [sys.executable, str(folder / "parallel_child.py")],
        env=environment,
        stderr=subprocess.DEVNULL,
    )
    try:
        limit = time.monotonic() + 60
        while len(found := list(tmp_path.glob("learning *[0-9]"))) < 2:
            assert main.poll() is None
            assert time.monotonic() < limit
            time.sleep(0.02)
    finally:
        main.kill()
        main.wait()
    processes, limit = [int(path.read_text()) for path in found], time.monotonic() + 20
    while any(is_alive(one) for one in processes):
        assert time.monotonic() < limit, "a process was left behind"
        time.sleep(0.05)
    assert not (tmp_path / "finished").exists()  # They noticed it between two updates.


def is_alive(process: int) -> bool:
    try:
        os.kill(process, 0)
    except ProcessLookupError:
        return False
    return True
