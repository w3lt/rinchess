"""The programs with their options for eight instances."""

import json
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import checkpoint_bench  # noqa: E402
import checkpoint_check  # noqa: E402
import checkpoint_run  # noqa: E402
import checkpoint_sparse  # noqa: E402
import model_bench  # noqa: E402
import population_bench  # noqa: E402
import population_check  # noqa: E402
import population_run  # noqa: E402
from eight_cases import IDS, small8  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    EIGHT_FREE,
    PopulationConfig,
    load_exported,
    pilot8_config,
    smoke8_config,
    smoke_config,
)
from test_checkpoint_programs import LIMITS, run  # noqa: E402

CPU = torch.device("cpu")


def test_names_of_configurations() -> None:
    def made(name: str, **others: bool) -> PopulationConfig:
        values = {"all_free": False, "explicit_claims": False} | others
        return population_run.configuration(Namespace(config=name, seed=5, **values))

    assert made("smoke") == smoke_config(seed=5)
    assert made("smoke8") == smoke8_config(seed=5)
    assert made("pilot") == PopulationConfig(run="pilot", seed=5)
    assert made("pilot8") == pilot8_config(seed=5)
    free = made("pilot8", all_free=True)
    assert (dict(free.variants), free.tournament) == (dict(EIGHT_FREE), made("pilot8").tournament)
    assert free.label != "pilot8"


@pytest.mark.parametrize("name", ["smoke", "smoke8"])
def test_the_check_of_the_population(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole check of eight runs as a program. Here, wrong expectations have to fail."""
    profile = population_check.PROFILES[name]
    wrong = replace(profile, budget=((0, 0), (9, 9)))
    with pytest.raises(SystemExit, match="budget"):
        population_check.run_smoke(CPU, 0, wrong)


def test_the_check_of_eight_checkpoints(tmp_path: Path) -> None:
    """The comparison of continued runs needs a process of its own, see the program."""
    found = checkpoint_check.check_device(tmp_path, CPU, 0, "smoke8")
    assert found["is_stored_exactly"]
    assert found["next_update"].keys() == set(IDS)


def test_the_finite_run_of_eight(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(population_run, "configuration", lambda _: small8())
    arguments = ("--config", "smoke8", *LIMITS, 2, "--output", tmp_path / "a", "--export")
    run(monkeypatch, population_run, *arguments)
    text = capsys.readouterr().out
    for name in IDS:
        assert load_exported(tmp_path / "a" / f"{name}.pt").updates == 1
        assert name in text


def test_the_commands_for_eight(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Only ``create`` is told how many agents there are."""
    monkeypatch.setattr(checkpoint_run, "configuration", lambda _: small8())
    place = tmp_path / "a"

    def call(*arguments: Any) -> str:
        run(monkeypatch, checkpoint_run, *arguments)
        return capsys.readouterr().out

    call("create", place, "--config", "smoke8", *LIMITS, 1)
    assert "completed: 1 before, 2 now, 1 more" in call("resume", place, *LIMITS, 1)
    assert "are intact" in call("verify", place)
    fork = ("fork", place, tmp_path / "b", "--run", "b", "--reason", "x", "--schedule")
    call(*fork, "delta1=free")
    identity = json.loads((tmp_path / "b/run.json").read_text())
    variants = identity["configuration"]["variants"]
    assert (variants["delta1"]["name"], variants["delta2"]["name"]) == ("free", "exploratory")
    assert "completed: 2 before, 3 now" in call("resume", tmp_path / "b", *LIMITS, 1)


def test_the_benchmark_of_eight_is_bounded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    schedule = population_bench.SCHEDULE8
    assert schedule.rules.max_plies == 12
    assert (schedule.slots, schedule.inference_batch) == (240, 128)
    assert schedule.tournament == pilot8_config(seed=0).tournament
    monkeypatch.setattr(model_bench, "WARMUP", 0)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    monkeypatch.setattr(population_bench, "BATCHES", (2,))
    monkeypatch.setattr(population_bench, "SMALL8", small8(warmup=0))
    monkeypatch.setattr(population_bench, "SCHEDULE8", small8(warmup=10**9))
    monkeypatch.setattr(population_bench, "GENERATION8", small8(batch_size=4))
    output = tmp_path / "bench.json"
    limits = ("--quick", "--seconds", "0.001", "--json", output)
    run(monkeypatch, population_bench, *limits, "--profile", "pilot8")
    found = json.loads(output.read_text())
    assert found["small"]["agents"].keys() == found["schedule"]["agents"].keys() == set(IDS)
    assert "pilot8" not in found
    assert "on average, with 16 slots" in capsys.readouterr().out


def test_estimates_count_eight_memories() -> None:
    found = {"bytes": {"replay.bin": 100, "learner-alpha1.bin": 1000}, "slots": 10}
    four = checkpoint_bench.estimate(found | {"export_bytes": 10}, None)
    eight = checkpoint_bench.estimate(found | {"export_bytes": 10}, None, 8)
    reports = 100 * (checkpoint_bench.REPORT_BYTES_8 - checkpoint_bench.REPORT_BYTES)
    memories = 3 * 1_000_000 * 10
    assert eight[0]["bytes"] - four[0]["bytes"] == pytest.approx(memories + reports)


def test_the_sparse_projection_of_eight(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    output = tmp_path / "sparse.json"
    options = ("--profile", "pilot8", "--completed", 100, "--measured", 10, "--repeats", 1)
    run(monkeypatch, checkpoint_sparse, *options, "--json", output)
    text = capsys.readouterr().out
    assert "WARNING" in text
    assert "historical games of alpha1" in text
    assert json.loads(output.read_text())["measured"]["completed"] == 10
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, checkpoint_sparse, *options[:4], "--measured", 101)
    assert error.value.code == 2
