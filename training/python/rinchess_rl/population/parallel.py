"""Several learners at the same time, each in a process of its own.

A process gets everything that all updates of one agent need: the state of its learner, and
the rows that were drawn for it, with their games. It sends back the new state. Nothing in the
main process changes here, and nobody but the main process draws, so it does not matter which
process is done first.

No process is ever left behind, and a process ends by itself if the main process is gone.
"""

import multiprocessing
import signal
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Connection, wait
from multiprocessing.context import SpawnProcess
from typing import Any

import torch
from torch import Tensor

from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.learner import Learner, LearnerConfig
from rinchess_rl.learning.state import LearnerState, state_hash
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.network import build_model
from rinchess_rl.population.telemetry import UpdateLog, device_peaks, memory_report
from rinchess_rl.precision import use_full_precision
from rinchess_rl.replay.episodes import Episode, rebuild

PATIENCE = 5.0
"""How many seconds a process gets to end by itself, and again after it was asked to."""

type Rows = Sequence[tuple[Episode, int]]
"""The game and the ply of each row of a batch."""


class LearningError(RuntimeError):
    """An agent did not learn, because something went wrong in its process."""


@dataclass(frozen=True, slots=True)
class Ticket:
    """Whose updates these are. Agents can have equal networks, so a state alone cannot tell."""

    run: str
    generation: int
    agent: str
    before: int
    """The number of updates before this generation."""
    steps: int
    start: str
    """See ``state_hash``: the state before the first of these updates."""


@dataclass(frozen=True, slots=True, eq=False)
class Task:
    """All updates of one agent in a generation."""

    ticket: Ticket
    model: ModelConfig
    learner: LearnerConfig
    batches: Sequence[Rows]
    state: LearnerState


@dataclass(frozen=True, slots=True, eq=False)
class Result:
    """What the updates of one agent led to."""

    ticket: Ticket
    """That of the task, with the state that the process really began with."""
    state: LearnerState
    summary: dict[str, Any]
    """See ``UpdateLog``."""
    seconds: dict[str, float]
    """Parts of the time in the process. Those of different agents overlap."""
    update_ms: list[float]
    """The time of each update."""


@dataclass(frozen=True, slots=True)
class Learned:
    """The results of all agents by their names, and what each process needed."""

    results: Mapping[str, Result]
    processes: Sequence[dict[str, Any]]


@dataclass(frozen=True, slots=True, eq=False)
class _Answer:
    result: Result
    ready: float
    """When the process could begin. ``time.monotonic`` is the same clock in all processes."""
    sent: float
    """When it began to read the new state from the device."""
    memory: dict[str, int | None]


@dataclass(frozen=True, slots=True)
class _Failure:
    reason: str
    trace: str


@dataclass(slots=True, eq=False)
class _Worker:
    process: SpawnProcess
    pipe: Connection
    started: float
    ticket: Ticket | None = None
    """What it is doing."""
    report: dict[str, Any] = field(default_factory=dict)


def _converted(state: LearnerState, change: Callable[[Any], Any]) -> LearnerState:
    """Change every tensor of a state."""

    def every(tensors: Mapping[str, Any]) -> dict[str, Any]:
        return {name: change(one) for name, one in tensors.items()}

    optimizer = state.optimizer
    return replace(
        state,
        online=replace(state.online, tensors=every(state.online.tensors)),
        target=replace(state.target, tensors=every(state.target.tensors)),
        optimizer=replace(
            optimizer,
            steps=every(optimizer.steps),
            first=every(optimizer.first),
            second=every(optimizer.second),
        ),
    )


def as_arrays(state: LearnerState) -> LearnerState:
    """Return a state for a pipe.

    The tensors of a captured state are parts of a few large ones. ``pickle`` would write all of
    the large one for each of them, but only its own numbers for an array.
    """
    return _converted(state, Tensor.numpy)


def as_tensors(state: LearnerState) -> LearnerState:
    """Undo ``as_arrays``."""
    return _converted(state, torch.from_numpy)


# In a process


def perform(task: Task, device: torch.device, require_main: Callable[[], None]) -> Result:
    """Make all updates of a task, as the main process would.

    ``require_main`` is called before each update, and raises an exception to stop.
    """
    begin = time.monotonic()
    network = build_model(task.model, seed=0)  # All of its numbers are replaced.
    learner: Learner[ModelInputs] = Learner(Agent(network).to(device), task.learner)
    state = as_tensors(task.state)
    learner.restore(state)
    start = state_hash(state)
    agent = learner.online
    assert isinstance(agent, Agent)
    log, update_ms = UpdateLog(task.learner.gradient_limit), []
    restored, preparing = time.monotonic(), 0.0
    for rows in task.batches:
        require_main()
        first = time.monotonic()
        transitions = rebuild(rows, 1)
        batch = transitions.encode(agent)
        second = time.monotonic()
        report = learner.update(batch)
        log.add(report, live=int((~transitions.terminated).sum()))
        update_ms.append((time.monotonic() - second) * 1e3)
        preparing += second - first
    seconds = {
        "restoring": restored - begin,
        "replay to ready inputs": preparing,
        "learning": sum(update_ms) / 1e3,
    }
    ticket = replace(task.ticket, start=start)
    return Result(ticket, learner.capture(), log.summary(), seconds, update_ms)


def work(pipe: Connection, name: str) -> None:
    """Perform one task after another, until the main process closes the pipe or is gone."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Only the main process decides what ends.
    torch.set_num_threads(1)
    device, main = torch.device(name), multiprocessing.parent_process()
    if device.type == "cuda":
        use_full_precision()
    ready = time.monotonic()

    def require_main() -> None:
        if main is not None and not main.is_alive():
            raise SystemExit(1)

    try:
        while True:
            task = pipe.recv()
            answer: _Answer | _Failure
            try:
                result = perform(task, device, require_main)
                sent = time.monotonic()
                result = replace(result, state=as_arrays(result.state))
                answer = _Answer(result, ready, sent, memory_report(device) | device_peaks(device))
            except Exception as error:
                answer = _Failure(f"{type(error).__name__}: {error}", traceback.format_exc())
            pipe.send(answer)
    except (EOFError, OSError):
        return  # The other end is closed.


# In the main process


@contextmanager
def _uninterrupted() -> Iterator[None]:
    """Let Ctrl-C wait until the block has ended. New processes never see it at all.

    They inherit that this thread blocks it. Here that is not enough: PyTorch has other threads, one
    of them gets the signal instead, and Python still calls the handler in the main thread. So
    the handler waits too. Only the main thread can replace it, and only that one is interrupted.
    """
    usual, seen = signal.getsignal(signal.SIGINT), []
    is_replaced = callable(usual) and threading.current_thread() is threading.main_thread()
    if is_replaced:
        signal.signal(signal.SIGINT, lambda *one: seen.append(one))
    before = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, before)
        if is_replaced:
            signal.signal(signal.SIGINT, usual)
            if seen:  # Several of them count once.
                assert callable(usual)
                usual(*seen[0])


def _start(device: torch.device) -> _Worker:
    context = multiprocessing.get_context("spawn")
    pipe, other = context.Pipe()
    process = context.Process(target=work, args=(other, str(device)), daemon=True)
    started = time.monotonic()
    try:
        process.start()
    finally:
        other.close()  # Otherwise nobody would notice when the process ends.
    return _Worker(process, pipe, started)


def _end(team: Sequence[_Worker], patience: float) -> None:
    """End all processes, after so many seconds to do that by themselves."""
    for one in team:
        one.pipe.close()
    limit = time.monotonic() + patience
    for one in team:
        one.process.join(max(limit - time.monotonic(), 0))
    for one in team:
        one.process.terminate()
    limit = time.monotonic() + PATIENCE
    for one in team:
        one.process.join(max(limit - time.monotonic(), 0))
    for one in team:
        if one.process.is_alive():
            one.process.kill()
        one.process.join()
        one.process.close()


def _died(one: _Worker) -> LearningError:
    assert one.ticket is not None
    one.process.join(PATIENCE)
    code = one.process.exitcode
    how = "closed its pipe" if code is None else f"ended with the exit code {code}"
    return LearningError(f"{one.ticket.agent} did not learn: its process {how}")


def _give(one: _Worker, task: Task) -> None:
    one.ticket = task.ticket
    try:
        one.pipe.send(replace(task, state=as_arrays(task.state)))
    except OSError:
        raise _died(one) from None


def _take(one: _Worker) -> Result:
    """Receive a result, and check that it is the one that this process was asked for."""
    assert one.ticket is not None
    ticket = one.ticket
    try:
        answer = one.pipe.recv()
    except (EOFError, OSError):
        raise _died(one) from None
    if isinstance(answer, _Failure):
        error = LearningError(f"{ticket.agent} did not learn: {answer.reason}")
        error.add_note(f"In its process:\n{answer.trace}")
        raise error
    result: Result = answer.result
    found = result.ticket, result.state.updates, result.summary["steps"], len(result.update_ms)
    if found != (ticket, ticket.before + ticket.steps, ticket.steps, ticket.steps):
        raise LearningError(f"{ticket.agent} got a result of something else: {result.ticket}")
    result.seconds["sending"] = time.monotonic() - answer.sent
    one.report = {"start_seconds": answer.ready - one.started, "memory": answer.memory}
    one.ticket = None
    return replace(result, state=as_tensors(result.state))


def learn_together(tasks: Sequence[Task], count: int, device: torch.device) -> Learned:
    """Perform all tasks, at most ``count`` at the same time, and return when all are done.

    Tasks begin in their order. Raises ``LearningError`` as soon as one of them fails. Whatever
    happens, all processes have ended afterwards.
    """
    waiting, results = deque(tasks), {}
    team: list[_Worker] = []
    is_done = False
    try:
        with _uninterrupted():
            for _ in range(min(count, len(tasks))):
                team.append(_start(device))
        for one in team:
            _give(one, waiting.popleft())
        while busy := [one for one in team if one.ticket is not None]:
            ready = wait([part for one in busy for part in (one.pipe, one.process.sentinel)])
            for one in busy:
                # What a process sent before it ended still counts.
                if one.pipe in ready:
                    result = _take(one)
                    results[result.ticket.agent] = result
                    if waiting:
                        _give(one, waiting.popleft())
                elif one.process.sentinel in ready:
                    raise _died(one)
        is_done = True
    finally:
        with _uninterrupted():
            _end(team, PATIENCE if is_done else 0)
    return Learned(results, [one.report for one in team])
