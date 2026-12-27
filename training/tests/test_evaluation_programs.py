"""The programs that evaluate runs, show their games, check devices, and measure."""

import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import checkpoint_run  # noqa: E402
import device_check  # noqa: E402
import evaluation_bench  # noqa: E402
import evaluation_check  # noqa: E402
import evaluation_run  # noqa: E402
from eight_cases import small8  # noqa: E402
from evaluation_child import CHANGES, protocol  # noqa: E402
from model_check import ignores_bias  # noqa: E402
from rinchess_rl.checkpoint import ManagedRun, inspect  # noqa: E402
from rinchess_rl.population import smoke_config  # noqa: E402
from test_checkpoint_programs import LIMITS, run  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

CPU = torch.device("cpu")


def test_an_evaluated_run_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(checkpoint_run, "configuration", lambda _: small8(**CHANGES))
    monkeypatch.setattr(checkpoint_run, "smoke_evaluation", lambda **_: protocol().definition)
    place = tmp_path / "a"

    def call(program: Any, *arguments: Any) -> str:
        run(monkeypatch, program, *arguments)
        return capsys.readouterr().out

    create = ("create", place, "--config", "smoke8", "--evaluate", "--limit", 2)
    call(checkpoint_run, *create, *LIMITS, 0)
    # The time ends during the first generation, so its games wait and nothing else begins.
    text = call(checkpoint_run, "resume", place, "--minutes", 1e-6, "--generations", 1)
    assert "completed: 0 before, 0 now" in text or "16 pairs of games of G1 are pending" in text
    if inspect(place)["completed"] == 0:
        with monkeypatch.context() as patch:
            patch.setattr(checkpoint_run, "evaluate", lambda *_: False)
            call(checkpoint_run, "resume", place, *LIMITS, 0)
        clock = iter([0.0, 0.0, 0.0])
        with monkeypatch.context() as patch:
            patch.setattr("time.monotonic", lambda: next(clock, 1e6))
            text = call(checkpoint_run, "resume", place, *LIMITS, 1)
        assert "16 pairs of games of G1 are pending" in text
    assert inspect(place)["evaluation"]["state"] == "evaluating"
    with monkeypatch.context() as patch:

        def interrupted(*_: Any) -> None:
            raise KeyboardInterrupt

        patch.setattr(ManagedRun, "evaluate", interrupted)
        with pytest.raises(SystemExit) as error:
            run(monkeypatch, checkpoint_run, "resume", place, *LIMITS, 1)
        assert error.value.code == 130
        assert "pending: 16 pairs of games of G1" in capsys.readouterr().out
    # Without any training budget, the pending games are played nevertheless.
    text = call(checkpoint_run, "resume", place, *LIMITS, 0)
    assert "evaluation at G1: 16 of 16 pairs" in text
    assert "completed: 1 before, 1 now, 0 more" in text
    # It never goes beyond its limit, and the games there are played.
    text = call(checkpoint_run, "resume", place, *LIMITS, 5)
    assert "evaluation at G2: 72 of 72 pairs" in text
    assert "the run is complete: all 2 generations" in text
    assert "completed: 1 before, 2 now, 1 more" in text
    assert "the run is complete" in call(checkpoint_run, "resume", place, *LIMITS, 5)
    found = json.loads(call(checkpoint_run, "inspect", place))
    assert found["evaluation"]["state"] == "complete"
    assert "all games of 88 evaluated pairs" in call(checkpoint_run, "verify", place)

    text = call(evaluation_run, "report", place, "--output", tmp_path / "r")
    (official,) = (place / "reports").glob("C00000002-*")
    for one in (tmp_path / "r").rglob("*.*"):
        assert one.read_bytes() == (official / one.relative_to(tmp_path / "r")).read_bytes()
    call(evaluation_run, "report", place, "--output", tmp_path / "r1", "--completed", 1)
    assert "There was no league" not in (tmp_path / "r1/report.md").read_text()
    show = ("exhibition", place, "--output", tmp_path / "e", "--agents", "alpha1", "beta2")
    assert "begin with" in call(evaluation_run, *show, "--sampled", 1, "--seed", 5)
    assert "An exhibition" in (tmp_path / "e/report.md").read_text()
    for wrong, message in (
        (show, "must be new"),
        (("report", place, "--output", place / "x"), "outside of the run"),
        (("report", place, "--output", tmp_path / "y", "--completed", 7), "no results for C = 7"),
    ):
        with pytest.raises(SystemExit, match=message):
            run(monkeypatch, evaluation_run, *wrong)

    fork = ("fork", place, tmp_path / "b", "--run", "b", "--reason", "longer")
    call(checkpoint_run, *fork, "--limit", 9)
    assert inspect(tmp_path / "b")["evaluation"]["limit"] == 9


def test_options_that_do_not_fit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for config, options, message in (
        ("smoke", ("--evaluate",), "needs one of"),
        ("smoke8", ("--limit", 5), "need --evaluate"),
        ("smoke8", ("--evaluation-seed", 5), "need --evaluate"),
    ):
        create = ("create", tmp_path / "a", "--config", config, *options, *LIMITS, 0)
        with pytest.raises(SystemExit, match=message):
            run(monkeypatch, checkpoint_run, *create)
    monkeypatch.setattr(checkpoint_run, "configuration", lambda _: small8())
    run(monkeypatch, checkpoint_run, "create", tmp_path / "a", "--config", "smoke8", *LIMITS, 0)
    with pytest.raises(SystemExit, match="without an evaluation"):
        run(monkeypatch, evaluation_run, "report", tmp_path / "a", "--output", tmp_path / "b")
    assert smoke_config().tournament is None


def test_the_check_needs_its_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_check, "available_devices", lambda: [CPU])
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, evaluation_check, "--require", "mps")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, evaluation_check, "--require", "mps", "--cpu")
    assert error.value.code == 2


def test_the_check_of_the_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(evaluation_check, "smoke8_config", small8)
    found = evaluation_check.check_device(tmp_path, CPU, 0)
    assert found["pairs"] == evaluation_check.PAIRS
    assert found["positions"] == 2 * 224 * evaluation_check.PLIES
    assert found["is_usable"]
    monkeypatch.setitem(evaluation_check.PAIRS, 1, 17)
    with pytest.raises(SystemExit, match="wrong plan of G1"):
        evaluation_check.play_run(tmp_path / "x", CPU, 0)


@pytest.mark.parametrize("device", DEVICES)
def test_a_device_evaluates(device: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Interrupt and finish a round on the device, where the contestants must be."""
    monkeypatch.setattr(evaluation_check, "smoke8_config", small8)
    monkeypatch.setattr(evaluation_check, "LAST", 2)
    found = evaluation_check.play_run(tmp_path / "a", torch.device(device), 0)
    assert found["pairs"] == {1: 16, 2: 72}
    errors = evaluation_check.check_contestants(tmp_path / "a", torch.device(device))
    is_right = all(one["share_of_allowed"] <= 1 for one in errors.values())
    assert len(errors) == 16
    assert is_right or ignores_bias(torch.device(device))


def test_the_benchmark_separates_its_parts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(evaluation_bench, "smoke8_config", small8)
    output = tmp_path / "bench.json"
    run(monkeypatch, evaluation_bench, "--quick", "--plies", 2, "--json", output)
    found = json.loads(output.read_text())
    assert found["round"]["games"] == 600
    assert len(found["round"]["seconds"]) == 9
    assert [one["pairs"] for one in found["real"]["rounds"]] == [16, 72]
    for name in ("loading", "inference", "environment", "publication", "reports"):
        assert name in found["real"]["rounds"][1]["seconds"]
    # 1,000 generations, 100 leagues of 140, 30 rounds of 40, and 10 of 160.
    assert found["estimate"]["commits"] == 1000 + 14_000 + 1_200 + 1_600
    text = capsys.readouterr().out
    assert "not a measurement" in text
    assert "peak resident memory" in text
