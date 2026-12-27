"""The check, the finite runner, and the benchmark of the population do what they say."""

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import model_bench  # noqa: E402
import population_bench  # noqa: E402
import population_check  # noqa: E402
import population_run  # noqa: E402
from mutants import mutant  # noqa: E402
from rinchess_rl.model import sparse  # noqa: E402
from rinchess_rl.population import AGENTS, load_exported, runner  # noqa: E402
from rinchess_rl.population.collect import require_complete  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

CPU = torch.device("cpu")


def run(monkeypatch: pytest.MonkeyPatch, program: Any, *arguments: Any) -> None:
    monkeypatch.setattr(sys, "argv", ["program", *map(str, arguments)])
    program.main()


def test_the_check_runs_the_real_population(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    run(monkeypatch, population_check, "--cpu", "--json", tmp_path / "check.json")
    text = capsys.readouterr().out
    assert "works on every device that was checked" in text
    assert "mps: " in text
    found = json.loads((tmp_path / "check.json").read_text())
    assert found["devices"] == {"mps": None, "cuda": None}
    assert found["manifest"]["configuration"]["label"] == "smoke"
    generations = found["cpu"]["smoke"]["generations"]
    assert [one["budget"]["completed_steps_per_learner"] for one in generations] == [0, 1, 1]
    assert [one["agents"]["alpha"]["updates_before"] for one in generations] == [0, 0, 1]


def test_the_check_fails_without_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(population_check, "available_devices", lambda: [CPU])
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, population_check, "--require", "mps")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, population_check, "--require", "mps", "--cpu")
    assert error.value.code == 2


def test_the_check_fails_if_a_device_is_wrong(monkeypatch: pytest.MonkeyPatch) -> None:
    devices = [CPU, torch.device("mps")]
    monkeypatch.setattr(population_check, "available_devices", lambda: devices)
    monkeypatch.setattr(population_check, "run_smoke", lambda *_: {})
    for is_usable in (True, False):
        found = {"is_usable": is_usable}
        monkeypatch.setattr(population_check, "check_device", lambda *_, one=found: one)
        if is_usable:
            run(monkeypatch, population_check, "--require", "mps")
        else:
            with pytest.raises(SystemExit, match="do not train there"):
                run(monkeypatch, population_check, "--require", "mps")


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_weights_of_a_device_are_right_at_the_boundary(device: str) -> None:
    found = population_check.compare_support(torch.device(device))
    assert found["is_accepted"], found
    assert found["rows"] > 10_000


def test_wrong_sparse_weights_are_found(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = mutant(sparse, "(ordered > candidates)", "(ordered > candidates + 0.01)")

    def broken(logits: Any) -> Any:
        return (sparse if logits.dtype == torch.float64 else wrong).entmax15(logits)

    monkeypatch.setattr(population_check, "entmax15", broken)
    assert not population_check.compare_support(CPU)["is_accepted"]


@pytest.mark.parametrize("name", population_check.ARCHITECTURES)
def test_a_device_equals_itself(name: str) -> None:
    assert population_check.check_architecture(CPU, name, is_separate=False)["is_accepted"]
    config = population_check.ARCHITECTURES[name]
    assert population_check.compare_updates(CPU, config, is_separate=False) < 1e-5


def options(directory: Path, *others: Any) -> list[Any]:
    needed = ["--config", "smoke", "--generations", 2, "--minutes", 5]
    return [*needed, "--output", directory, *others]


def test_a_finite_run_writes_what_it_completed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    output = tmp_path / "run"
    run(monkeypatch, population_run, *options(output, "--export", "--all-free"))
    lines = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]
    assert [line["generation"] for line in lines] == [0, 1]
    found = json.loads((output / "manifest.json").read_text())
    assert found["limits"] == {"generations": 2, "minutes": 5.0}
    assert found["digest"] == lines[0]["configuration"]
    for name in AGENTS:
        exported = load_exported(output / f"{name}.pt")
        assert (exported.name, exported.generation, exported.updates) == (name, 1, 1)
        assert exported.variant.name == "free"
    text = capsys.readouterr().out
    assert "completed 2 generations" in text
    assert "all choices were uniform" in text
    with pytest.raises(SystemExit, match="not empty"):
        run(monkeypatch, population_run, *options(output))


def test_a_run_needs_limits_and_a_place_that_git_ignores(monkeypatch: pytest.MonkeyPatch) -> None:
    for missing in ("--generations", "--minutes", "--output"):
        arguments = options(Path("somewhere"))
        place = arguments.index(missing)
        with pytest.raises(SystemExit) as error:
            run(monkeypatch, population_run, *arguments[:place], *arguments[place + 2 :])
        assert error.value.code == 2
    root = Path(__file__).parent.parent
    with pytest.raises(SystemExit, match="tracked place"):
        run(monkeypatch, population_run, *options(root / "examples/new"))
    assert not population_run.is_tracked_place(root / "results/new")


def test_time_ends_a_run_between_generations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # Begin, before and after the first generation of 40 s, and before the second one.
    times = iter([0.0, 0.0, 40.0, 40.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(times))
    arguments = options(tmp_path / "run")
    arguments[arguments.index("--minutes") + 1] = 1
    run(monkeypatch, population_run, *arguments)
    assert "another generation would not fit" in capsys.readouterr().out
    assert len((tmp_path / "run/generations.jsonl").read_text().splitlines()) == 1


def test_an_interrupted_run_says_what_it_completed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    original, calls = require_complete, iter([None])

    def interrupted(*arguments: Any) -> None:
        if next(calls, 0) is not None:
            raise KeyboardInterrupt
        original(*arguments)

    monkeypatch.setattr(runner, "require_complete", interrupted)
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, population_run, *options(tmp_path / "run"))
    assert error.value.code == 130
    text = capsys.readouterr().err
    assert "last completed: generation 0" in text
    assert "KeyboardInterrupt" in text
    assert len((tmp_path / "run/generations.jsonl").read_text().splitlines()) == 1


def test_no_run_on_a_device_with_the_defect(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(population_run, "ignores_bias", lambda _: True)
    with pytest.raises(SystemExit, match="do not train there"):
        run(monkeypatch, population_run, *options(tmp_path / "run"))
    assert not (tmp_path / "run").exists()
    with pytest.raises(SystemExit, match="no device cuda"):
        run(monkeypatch, population_run, *options(tmp_path / "run", "--device", "cuda"))


def test_the_benchmark_measures_every_part(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from dataclasses import replace

    from rinchess_rl.population import smoke_config

    monkeypatch.setattr(model_bench, "WARMUP", 0)
    monkeypatch.setattr(model_bench, "MINIMUM", 2)
    monkeypatch.setattr(population_bench, "BATCHES", (2,))
    monkeypatch.setattr(population_bench, "SMALL", smoke_config(warmup=0))
    small = replace(population_bench.GENERATION, batch_size=4)
    monkeypatch.setattr(population_bench, "GENERATION", small)
    output = tmp_path / "bench.json"
    run(monkeypatch, population_bench, "--quick", "--seconds", "0.001", "--json", output)
    found = json.loads(output.read_text())
    assert [row["kind"] for row in found["attention"]] == ["softmax, fused", "entmax-1.5"]
    assert len(found["inference"]) == len(found["updates"]) == 3
    assert found["small"]["budget"]["completed_steps_per_learner"] == 1
    assert "pilot" not in found
    assert found["host"]["manifest"]["device"] == "cpu"
    assert "plies per second of collection" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, population_bench)
    assert error.value.code == 2
