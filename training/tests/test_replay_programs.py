"""The example and the benchmark of the replay memory run, and say what they measured."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import model_bench  # noqa: E402
import replay_bench  # noqa: E402
import replay_check  # noqa: E402
from rinchess_rl.replay import PILOT_RULES, ReplayConfig  # noqa: E402


def run(monkeypatch: pytest.MonkeyPatch, program: Any, *arguments: str) -> None:
    monkeypatch.setattr(sys, "argv", ["program", *arguments])
    program.main()


def test_the_check_passes_on_the_cpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    run(monkeypatch, replay_check, "--cpu", "--json", str(tmp_path / "check.json"))
    text = capsys.readouterr().out
    assert "equal to the reference" in text
    found = json.loads((tmp_path / "check.json").read_text())
    first, second = found["generations"]
    assert first["starts"]["realized"] == {"standard": 72, "random": 30, "capture-biased": 18}
    assert second["starts"]["realized"]["alternative"] == 12
    for one in (first, second):
        assert one["games"]["games"] == 240
        assert one["insertions"] == 2 * one["games"]["plies"]
    assert found["update"]["mates"] >= 1
    assert found["update"]["cutoffs"] >= 1
    # Devices that were not checked stay visible.
    assert found["devices"] == {"cuda": None, "mps": None}
    assert "cuda: " in text
    assert "mps: " in text


def test_a_missing_device_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay_check, "available_devices", lambda: [torch.device("cpu")])
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, replay_check, "--require", "mps")


def test_the_benchmark_measures_every_stage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(model_bench, "WARMUP", 0)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    monkeypatch.setattr(replay_bench, "BATCHES", (4,))
    small = ReplayConfig(recent_capacity=6_000, historical_capacity=500)
    monkeypatch.setattr(replay_bench, "QUICK", small)
    monkeypatch.setattr(replay_bench, "SPARSE", 100)
    monkeypatch.setattr(replay_bench, "STRESS", 3)
    output = tmp_path / "bench.json"
    run(monkeypatch, replay_bench, "--quick", "--seconds", "0.001", "--json", str(output))
    found = json.loads(output.read_text())
    assert found["host"]["rules"]["max_plies"] == PILOT_RULES.max_plies
    assert {row["source"] for row in found["planning"]} == {
        "standard", "random", "capture-biased", "alternative", "reverse",
    }  # fmt: skip
    assert len(found["commit"]) == 3
    assert {row["alpha"] for row in found["draw"]} == {0.0, 0.5, 1.0}
    assert len(found["rebuild"]) == len(found["reference"]) == 5
    assert len(found["encode"]) == 3
    assert found["memory"]["agents"]["agent-0"]["recent"] == 6_000
    assert found["sparse"]["games"] == 100
    assert found["stress"]["alive"] <= found["stress"]["games"]
    assert "Projected, not measured" in capsys.readouterr().out


def test_the_modes_of_the_benchmark_exclude_each_other(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, replay_bench, "--quick", "--full")
    assert error.value.code == 2
