"""The benchmark of learners that work at the same time."""

import json
import multiprocessing
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import parallel_bench  # noqa: E402
from parallel_bench import Layout, LayoutError, learning_seconds, run_processes  # noqa: E402
from update_fixtures import make_batches, save  # noqa: E402

GIB = 1 << 30


@pytest.mark.parametrize(("text", "gpu", "cpu"), [("2g", 2, 0), ("4c", 0, 4), ("2g+6c", 2, 6)])
def test_names_of_layouts(text: str, gpu: int, cpu: int) -> None:
    found = Layout.parse(text)
    assert (found.gpu, found.cpu, str(found)) == (gpu, cpu, text)


@pytest.mark.parametrize("text", ["", "g", "2", "+4c", "2g4c", "2g+", "4c+2g", "0g", "9c", "4g+5c"])
def test_impossible_layouts(text: str) -> None:
    with pytest.raises(ValueError, match="a layout"):
        Layout.parse(text)


def test_all_usual_layouts_can_be_read() -> None:
    assert [str(Layout.parse(one)) for one in parallel_bench.LAYOUTS] == [*parallel_bench.LAYOUTS]


def test_layouts_that_would_overload_the_machine_are_skipped() -> None:
    assert Layout(0, 8).problem(16 * GIB, 12) is None
    assert "memory" in (Layout(0, 8).problem(8 * GIB, 12) or "")
    assert "cores" in (Layout(2, 6).problem(64 * GIB, 7) or "")


def test_every_agent_stays_in_one_process() -> None:
    assert learning_seconds([2.0], 100) == pytest.approx(400)
    assert learning_seconds([1.0] * 8, 100) == pytest.approx(100)
    # Three agents each on the fast ones, and one each on the slow ones.
    assert learning_seconds([3.0, 3.0, 1.0, 1.0], 300) == pytest.approx(300)
    # Five equal processes are no better than four: somebody has two agents.
    assert learning_seconds([1.0] * 5, 100) == learning_seconds([1.0] * 4, 100)


def test_a_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "found.json"
    arguments = ["--device", "cpu", "--seconds", "0.1", "--layouts", "2c", "--json", str(path)]
    monkeypatch.setattr(sys, "argv", ["parallel_bench.py", *arguments])
    monkeypatch.setattr(Layout, "problem", lambda *_: None)
    parallel_bench.main()
    found = json.loads(path.read_text())
    assert [one["layout"] for one in found["results"]] == ["today", "2c", "today"]
    both = found["results"][1]
    assert both["status"] == "measured"
    assert len(both["processes"]) == 2
    assert all(one["updates"] >= 1 for one in both["processes"])
    rates = [one["updates_per_second"] for one in both["processes"]]
    assert both["updates_per_second"] == pytest.approx(sum(rates))
    assert "| 2c |" in capsys.readouterr().out


def test_a_process_that_fails_ends_its_layout(tmp_path: Path) -> None:
    path = tmp_path / "batches.npz"
    save(make_batches(1), path)
    # The first one can begin, and would wait for the second one.
    with pytest.raises(LayoutError, match="nowhere"):
        run_processes([("cpu", 1), ("nowhere", 1)], path, 0.1)
    assert not multiprocessing.active_children()


def test_layouts_need_their_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["x", "--device", "cpu", "--layouts", "1g"])
    with pytest.raises(SystemExit, match="need --device"):
        parallel_bench.main()
