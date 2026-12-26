"""The benchmark of the learner measures every part of an update."""

import sys

import pytest

torch = pytest.importorskip("torch")

import learner_bench  # noqa: E402
import learner_check  # noqa: E402
import model_bench  # noqa: E402
from rinchess_rl import END_REASONS  # noqa: E402


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> None:
    monkeypatch.setattr(model_bench, "WARMUP", 0)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    monkeypatch.setattr(sys, "argv", ["learner_bench.py", "--seconds", "0", *arguments])
    learner_bench.main()


@pytest.mark.parametrize("size", ["1", "2", "4"])
def test_every_part_is_measured(
    size: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch, "--batch", size)
    text = capsys.readouterr().out
    for part in learner_bench.PARTS:
        assert f"| {part} | {size} |" in text


@pytest.mark.parametrize("size", ["0", "-1", "many"])
def test_impossible_batches_are_clear_errors(
    size: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, f"--batch={size}")
    assert error.value.code == 2
    assert f"must be a positive integer, not '{size}'" in capsys.readouterr().err


@pytest.mark.parametrize("size", [1, 2, 3, 4, 64])
def test_every_batch_measures_successors_too(size: int) -> None:
    found = learner_check.example_transitions(size)
    assert len(found.action) == size
    assert not found.terminated.all()
    if size > 2:
        assert END_REASONS[found.reason[0]] == "checkmate"
        assert END_REASONS[found.reason[1]] == "threefold-repetition"
