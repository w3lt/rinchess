"""The driver, the check, and the benchmark of managed runs do what they say."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import checkpoint_bench  # noqa: E402
import checkpoint_check  # noqa: E402
import checkpoint_run  # noqa: E402
import checkpoint_sparse  # noqa: E402
import device_check  # noqa: E402
import population_run  # noqa: E402
from checkpoint_child import SMALL  # noqa: E402
from population_cases import smoke  # noqa: E402
from rinchess_rl.checkpoint import inspect  # noqa: E402
from rinchess_rl.population import parallel, runner  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

CPU = torch.device("cpu")
LIMITS = ("--minutes", 5, "--generations")


def run(monkeypatch: pytest.MonkeyPatch, program: Any, *arguments: Any) -> None:
    monkeypatch.setattr(sys, "argv", ["program", *map(str, arguments)])
    program.main()


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the driver use a very small network."""
    monkeypatch.setattr(checkpoint_run, "configuration", lambda _: smoke(model=SMALL).config)


@pytest.mark.usefixtures("small")
def test_the_commands_of_the_driver(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    place, text = tmp_path / "a", ""

    def call(*arguments: Any) -> str:
        run(monkeypatch, checkpoint_run, *arguments)
        return capsys.readouterr().out

    text = call("create", place, "--config", "smoke", *LIMITS, 0)
    assert "completed: 0 before, 0 now, 0 more; next generation: 0" in text
    text = call("resume", place, *LIMITS, 2)
    assert "completed: 0 before, 2 now, 2 more; next generation: 2" in text
    text = call("resume", place, *LIMITS, 1)
    assert "completed before: 2, next generation: 2" in text
    assert "completed: 2 before, 3 now, 1 more; next generation: 3" in text
    found = json.loads(call("inspect", place))
    assert f"durable head: {found['head']['id']}" in text
    assert "4 commits, 3 snapshots, and 0 exports are intact" in call("verify", place)

    reason = ("--reason", "a test")
    text = call("fork", place, tmp_path / "b", "--run", "b", *reason, "--schedule", "delta=free")
    assert "fork of run b" in text
    earlier = found["snapshots"][0]["snapshot"]
    text = call("recover", place, tmp_path / "c", "--snapshot", earlier, *reason)
    assert "recovery of run smoke" in text
    assert inspect(tmp_path / "c")["completed"] == 1

    for arguments, message in (
        (("create", place, "--config", "smoke", *LIMITS, 0), "not empty"),
        (("resume", tmp_path / "x", *LIMITS, 0), "there is no run"),
        (("fork", place, tmp_path / "d", "--run", "d", *reason, "--schedule", "beta=free"), "netw"),
    ):
        with pytest.raises(SystemExit) as error:
            run(monkeypatch, checkpoint_run, *arguments)
        assert error.value.code == 1
        assert message in capsys.readouterr().err

    (place / "HEAD").unlink()
    with pytest.raises(SystemExit):
        run(monkeypatch, checkpoint_run, "resume", place, *LIMITS, 0)
    text = capsys.readouterr().err
    assert f"published {earlier}: all checksums are right" in text


@pytest.mark.usefixtures("small")
def test_the_driver_passes_the_number_of_learners_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    place, found = tmp_path / "a", []
    usual = parallel.learn_together

    def counted(tasks: Any, count: int, device: Any) -> Any:
        found.append(count)
        return usual(tasks, count, device)

    monkeypatch.setattr(runner, "learn_together", counted)
    create = ("create", place, "--config", "smoke", *LIMITS, 2)
    run(monkeypatch, checkpoint_run, *create, "--learners", 3)
    run(monkeypatch, checkpoint_run, "resume", place, *LIMITS, 1, "--learners", 2)
    run(monkeypatch, checkpoint_run, "resume", place, *LIMITS, 1)  # The default is 1.
    assert found == [3, 2]  # The first generation makes no update.
    for wrong, message in ((0, "positive integer"), (9, "1 to 4 agents")):
        with pytest.raises(SystemExit) as error:
            run(monkeypatch, checkpoint_run, "resume", place, *LIMITS, 1, "--learners", wrong)
        assert error.value.code != 0
        assert message in capsys.readouterr().err


@pytest.mark.usefixtures("small")
def test_an_interruption_keeps_what_was_published(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def interrupted(_: Any) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(checkpoint_run, "describe", interrupted)
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, checkpoint_run, "create", tmp_path / "a", "--config", "smoke", *LIMITS, 2)
    assert error.value.code == 130
    assert "completed: 0 before, 1 now, 1 more" in capsys.readouterr().out
    assert inspect(tmp_path / "a")["completed"] == 1


def test_a_place_that_git_ignores_and_limits_are_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).parent.parent
    for arguments in (
        ("create", root / "examples/new", "--config", "smoke", *LIMITS, 0),
        ("fork", root / "x", root / "examples/new", "--run", "b", "--reason", "x"),
        ("recover", root / "x", root / "examples/new", "--snapshot", "s", "--reason", "x"),
    ):
        with pytest.raises(SystemExit, match="tracked place"):
            run(monkeypatch, checkpoint_run, *arguments)
    for wrong in (("resume", "a"), ("resume", "a", *LIMITS, -1), ("fork", "a", "b")):
        with pytest.raises(SystemExit) as error:
            run(monkeypatch, checkpoint_run, *wrong)
        assert error.value.code == 2


def test_the_finite_run_counts_from_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(population_run, "run", lambda *_: None)
    arguments = ("--config", "smoke", *LIMITS, 1, "--output", tmp_path / "a")
    run(monkeypatch, population_run, *arguments)
    assert "completed 0 generations" in capsys.readouterr().out


def test_the_check_fails_without_the_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_check, "available_devices", lambda: [CPU])
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, checkpoint_check, "--require", "mps")
    with pytest.raises(SystemExit) as error:
        run(monkeypatch, checkpoint_check, "--require", "mps", "--cpu")
    assert error.value.code == 2


@pytest.mark.parametrize("device", DEVICES)
def test_a_device_gets_every_number_back(tmp_path: Path, device: str) -> None:
    """A device that ignores biases still has to store them, and to repeat its own steps."""
    found = checkpoint_check.check_device(tmp_path, torch.device(device), 0)
    assert found["is_stored_exactly"]
    assert found["updates"] > 0
    assert all(one["is_accepted"] for one in found["next_update"].values())
    assert found["is_usable"] == (not found["has_bias_defect"])


def test_the_estimate_counts_shared_snapshots_once(capsys: pytest.CaptureFixture[str]) -> None:
    sizes = {"replay.bin": 100, "learner-alpha.bin": 1000}
    found = {"bytes": sizes, "slots": 10, "export_bytes": 10}
    one, two = checkpoint_bench.estimate(found, None)
    assert (one["snapshots"], one["shared"], one["exports"]) == (3, 1, 10)
    assert (two["snapshots"], two["shared"], two["exports"]) == (12, 1, 100)
    assert "not a measurement" in capsys.readouterr().out


def test_a_long_history_needs_more_than_a_short_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The program restores its state by the usual code, which checks all of it."""
    options = ("--completed", 200, "--repeats", 1, "--json", tmp_path / "a.json")
    run(monkeypatch, checkpoint_sparse, *options)
    found = json.loads((tmp_path / "a.json").read_text())
    assert found["measured"]["bytes"] == found["sizes"]["200"] + 2 * 8
    assert found["sizes"]["10"] < found["sizes"]["100"] < found["sizes"]["200"]
    assert found["measured"]["games"] == found["games"]["200"] > 10 * found["games"]["10"]
    assert [one["snapshots"] for one in found["projections"]] == [3, 4]
    assert "Projection of a run" in capsys.readouterr().out
