"""The benchmark of the networks measures what it says, and reports failures."""

import json
import signal
import subprocess
import sys
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import model_bench  # noqa: E402
from model_bench import Failure  # noqa: E402
from rinchess_rl import _native  # noqa: E402


@pytest.mark.parametrize("count", [False, True])
def test_a_measurement_is_complete(count: bool) -> None:
    found = model_bench.run("cpu", "tiny", {}, "mixed", 2, 0.01, count=count)
    assert isinstance(found, dict), found
    for name in ("adapter", "inference", "training"):
        assert len(found[name]) >= model_bench.MINIMUM
        assert min(found[name]) > 0
    assert ("operations" in found) == count
    assert len(model_bench.cells(found, 2)) == len(model_bench.TIMES)
    assert model_bench.used(found) >= 0


@pytest.fixture(autouse=True)
def failures(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Give every test an empty list of failures."""
    found: list[str] = []
    monkeypatch.setattr(model_bench, "FAILURES", found)
    return found


def test_failures_are_not_forgotten(failures: list[str]) -> None:
    found = model_bench.run("cpu", "tiny", {"blocks": 0}, "opening", 1, 0.01)
    assert isinstance(found, Failure)
    assert "positive" in found.message
    assert not found.is_out_of_memory
    assert len(failures) == 1
    assert found.message in failures[0]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MemoryError(), True),
        (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"), True),
        (RuntimeError("MPS backend out of memory (MPS allocated: 5 GB)"), True),
        (RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried ..."), True),
        (RuntimeError("DefaultCPUAllocator: not enough memory: you tried ..."), True),
        (RuntimeError("mat1 and mat2 must have the same dtype"), False),
        (ValueError("out of memory"), False),
    ],
)
def test_errors_of_memory_are_recognized(error: Exception, expected: bool) -> None:
    assert model_bench.is_out_of_memory(error) == expected


def test_a_real_lack_of_memory_is_recognized() -> None:
    # No machine has 2^60 bytes, so this fails at once and allocates nothing.
    with pytest.raises(RuntimeError) as caught:
        torch.empty(2**60, dtype=torch.uint8)
    assert model_bench.is_out_of_memory(caught.value)


def test_a_child_reports_its_complete_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = "MPS out of memory. " + "x" * 200 + "\nsecond | line"

    def fail(_: object) -> None:
        raise torch.OutOfMemoryError(message)

    monkeypatch.setattr(model_bench, "child", fail)
    with pytest.raises(SystemExit) as end:
        model_bench.child_main({})
    assert end.value.code == 1
    printed = capsys.readouterr()
    assert "Traceback" in printed.err
    done = subprocess.CompletedProcess([], 1, printed.out, printed.err)
    found = model_bench.failure_of(done)
    assert found == Failure(f"OutOfMemoryError: {message}", True)
    assert len(found.summary) == 120


def test_a_child_that_cannot_report_is_a_failure() -> None:
    def failure(code: int, output: str = "", error: str = "") -> Failure:
        return model_bench.failure_of(subprocess.CompletedProcess([], code, output, error))

    assert failure(-signal.SIGKILL).is_out_of_memory
    assert failure(-signal.SIGSEGV) == Failure("exit code -11", False)
    assert failure(1, error="first\nlast\n") == Failure("last", False)
    assert failure(1, output="no JSON\n", error="last") == Failure("last", False)


type Call = tuple[str, str, int]


def sizes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    broken: dict[Call, Failure],
    limit: float = 1000.0,
) -> tuple[list[Call], dict[Call, str]]:
    """Run ``sizes`` without measuring. Returns what was run, and the rows of the table."""
    calls: list[Call] = []

    def child(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        task = json.loads(command[-1])
        call = task["preset"], task["boards"], task["batch"]
        calls.append(call)
        if call in broken:
            found: dict[str, Any] = {
                "error": broken[call].message,
                "is_out_of_memory": broken[call].is_out_of_memory,
            }
            return subprocess.CompletedProcess(command, 1, json.dumps(found), "")
        found = {"pieces": 32, "actions": 50, "resident_before": 0, "resident_peak": 2**30}
        # As many times as `measure` returns at least. Quartiles need more than one.
        times = [1.0 + 0.1 * n for n in range(model_bench.MINIMUM)]
        found |= {name: times for name in ("adapter", "inference", "training")}
        found["retained"] = task["batch"] * 2**20
        return subprocess.CompletedProcess(command, 0, json.dumps(found), "")

    monkeypatch.setattr(subprocess, "run", child)
    model_bench.sizes("cpu", 0.01, limit)
    rows = {}
    for line in capsys.readouterr().out.splitlines():
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) > 3 and cells[2].isdigit():
            rows[cells[0], cells[1], int(cells[2])] = cells[3]
    return calls, rows


def test_larger_batches_are_skipped_after_a_lack_of_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failures: list[str]
) -> None:
    complete, _ = sizes(monkeypatch, capsys, {})
    lack = Failure("OutOfMemoryError: the original message", True)
    calls, rows = sizes(monkeypatch, capsys, {("tiny", "mixed", 64): lack})
    skipped = {("tiny", "mixed", 128), ("tiny", "mixed", 256)}
    # Smaller batches, other presets, and other boards of this preset are still measured.
    assert calls == [call for call in complete if call not in skipped]
    assert rows["tiny", "mixed", 64] == "failed: OutOfMemoryError: the original message"
    for call in skipped:
        assert rows[call] == "skipped, B = 64 ran out of memory"
    assert rows.keys() == set(complete)
    assert len(failures) == 1
    assert failures[0].endswith("mixed, B = 64: OutOfMemoryError: the original message")


def test_other_failures_do_not_skip_anything(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failures: list[str]
) -> None:
    complete, _ = sizes(monkeypatch, capsys, {})
    other = Failure("ValueError: something else", False)
    calls, _ = sizes(monkeypatch, capsys, {("tiny", "mixed", 64): other})
    assert calls == complete
    assert len(failures) == 1


def test_the_limit_is_a_prediction(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failures: list[str]
) -> None:
    # Each board takes 1 MiB here, so B = 128 needs 0.125 GiB.
    calls, rows = sizes(monkeypatch, capsys, {}, limit=0.1)
    assert ("small", "mixed", 64) in calls
    assert ("small", "mixed", 128) not in calls
    assert rows["small", "mixed", 128] == "skipped, about 0.1 GiB expected"
    assert not failures  # Nothing went wrong.
    # The first batch has no prediction and runs, whatever the limit is.
    calls, _ = sizes(monkeypatch, capsys, {}, limit=0.0)
    assert {("tiny", "mixed", 1), ("small", "mixed", 1), ("base", "mixed", 1)} <= set(calls)


def test_the_program_fails_after_a_lack_of_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: list[str] = []

    def run(_device: str, _name: str, changes: dict[str, Any], *_: Any, **__: Any) -> Failure:
        ran.append(str(changes))
        model_bench.FAILURES.append("the original message")
        return Failure("OutOfMemoryError", True)

    monkeypatch.setattr(model_bench, "run", run)
    monkeypatch.setattr(_native, "IS_RELEASE_BUILD", True)
    monkeypatch.setattr(sys, "argv", ["model_bench.py", "--only", "memory"])
    with pytest.raises(SystemExit, match="the original message"):
        model_bench.main()
    # The variants have equal batches and are independent of each other.
    assert len(ran) == len(model_bench.MEMORY_OPTIONS)
    assert capsys.readouterr().out.count("failed: OutOfMemoryError") == len(ran)


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("cpu", []),
        ("mps", ["mps"]),
        ("mps:0", ["mps"]),
        ("cuda", [torch.device("cuda")]),
        ("cuda:0", [torch.device("cuda:0")]),
        ("cuda:1", [torch.device("cuda:1")]),
    ],
)
def test_the_device_that_was_used_is_synchronized(
    device: str, expected: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the hardware: only which function is called, and with which device.
    waited: list[object] = []
    monkeypatch.setattr(torch.mps, "synchronize", lambda: waited.append("mps"))
    monkeypatch.setattr(torch.cuda, "synchronize", waited.append)
    model_bench.finish(device)
    assert waited == expected
    waited.clear()
    monkeypatch.setattr(model_bench, "WARMUP", 1)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    model_bench.measure(lambda: waited.append("work"), device, 0)
    assert waited == ["work", *expected, *(["work", *expected] * 2)]
