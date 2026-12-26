"""The benchmark of the learner measures every part of an update."""

import sys

import pytest

torch = pytest.importorskip("torch")

import learner_bench  # noqa: E402
import model_bench  # noqa: E402


def test_every_part_is_measured(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(model_bench, "WARMUP", 0)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    monkeypatch.setattr(sys, "argv", ["learner_bench.py", "--seconds", "0", "--batch", "4"])
    learner_bench.main()
    text = capsys.readouterr().out
    for part in learner_bench.PARTS:
        assert f"| {part} |" in text
    assert "| 4 |" in text
