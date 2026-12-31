"""The notebook does nothing expensive by itself, and its settings mean what they say."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import cloud_run  # noqa: E402
import colab_run  # noqa: E402
from colab_run import MODES, TRAINS, Places, Settings, SettingsError, make_plan  # noqa: E402

NOTEBOOK = colab_run.TRAINING / "notebooks/colab.ipynb"
HASH = "5a71c067fe54b75527cdd5baeff43a454ee0e0b0"
TRAIN = {"CONFIRM_TRAINING": True, "REVISION": HASH}
PLACES = Places()


def cells() -> dict[str, str]:
    """Return the code of the notebook by the name of each cell."""
    found = json.loads(NOTEBOOK.read_text())["cells"]
    return {one["id"]: "".join(one["source"]) for one in found if one["cell_type"] == "code"}


# The file


def test_the_notebook_was_never_run() -> None:
    whole = json.loads(NOTEBOOK.read_text())
    code = [one for one in whole["cells"] if one["cell_type"] == "code"]
    assert all(one["outputs"] == [] and one["execution_count"] is None for one in code)
    assert "widgets" not in whole["metadata"]
    for name, text in cells().items():
        compile(text, name, "exec")


def test_the_notebook_is_thin() -> None:
    assert sum(len(text.splitlines()) for text in cells().values()) < 130
    assert "torch" not in "".join(cells().values())


def test_the_form_has_all_settings_with_safe_values() -> None:
    form: dict[str, Any] = {}
    exec(cells()["settings"], form)
    form.pop("__builtins__")
    assert form.keys() == {one.name for one in fields(Settings)}
    assert Settings(**form) == Settings()
    assert form["MODE"] == "validate"
    assert not form["CONFIRM_TRAINING"]
    assert form["TOKEN_SECRET"] == ""
    assert (form["SEED"], form["TARGET"], form["RUN_NAME"]) == (2, 200, "genesis-seed-2")
    line = next(one for one in cells()["settings"].splitlines() if one.startswith("MODE"))
    assert json.loads(line.partition("@param")[2]) == list(MODES)


# Running the cells


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return a repository with the launcher in it."""
    place = tmp_path / "origin"
    examples = place / "training/examples"
    examples.mkdir(parents=True)
    (examples / "colab_run.py").write_text(
        (colab_run.TRAINING / "examples/colab_run.py").read_text()
    )
    for command in (
        ["init", "--quiet", "--initial-branch", "main"],
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "--quiet", "-m", "one"],
    ):
        subprocess.run(["git", "-C", str(place), *command], check=True)
    return place


def execute(root: Path, repository: Path, names: list[str], **settings: Any) -> dict[str, Any]:
    """Run cells as Colab does, in one namespace, with another root and repository."""
    space: dict[str, Any] = {}
    for name in names:
        exec(cells()[name].replace('"/content"', repr(str(root))), space)
        if name == "settings":
            space |= {"REPOSITORY": str(repository), **settings}
    return space


BEGIN = ["settings", "programs", "code"]


def test_the_cells_get_the_code_again_and_again(
    tmp_path: Path, repository: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "content"
    root.mkdir()
    # Somebody can run every cell twice, in one session of Python or in another one.
    for names in (BEGIN, [*BEGIN, *BEGIN[1:]]):
        execute(root, repository, names)
    began = (root / ".rinchess-began").stat().st_mtime
    text = capfd.readouterr().out
    assert text.count("validate: look at the machine") == 3
    assert (root / "rinchess/training/examples/colab_run.py").exists()
    head = ["git", "-C", str(repository), "rev-parse", "HEAD"]
    revision = subprocess.run(head, capture_output=True, text=True, check=True).stdout.strip()
    assert revision in text
    execute(root, repository, BEGIN, REVISION=revision)
    assert (root / ".rinchess-began").stat().st_mtime == began


def test_wrong_settings_end_before_the_installation(
    tmp_path: Path, repository: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "content"
    root.mkdir()
    with pytest.raises(RuntimeError, match=r"status 1 of .*colab_run\.py"):
        execute(root, repository, BEGIN, MODE="start")
    assert "tick CONFIRM_TRAINING" in capfd.readouterr().out
    with pytest.raises(RuntimeError, match=r"status 128 of git .* fetch"):
        execute(root, repository, BEGIN, REVISION="no-such-branch")


def test_an_interruption_reaches_a_program_once(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    space: dict[str, Any] = {}
    exec(cells()["programs"].replace('"/content"', repr(str(tmp_path))), space)
    script = tmp_path / "program.py"
    script.write_text(
        "import signal, sys, time\n"
        "seen = []\n"
        "signal.signal(signal.SIGINT, lambda *_: seen.append(1))\n"
        "print('ready', flush=True)\n"
        "while not seen: time.sleep(0.01)\n"
        "time.sleep(0.5)\n"
        "print('interrupted', len(seen), 'times', flush=True)\n"
    )

    def interrupt() -> None:
        time.sleep(2)
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=interrupt)
    thread.start()
    space["run"](sys.executable, script)
    thread.join()
    assert "interrupted 1 times" in capfd.readouterr().out


# What settings mean


def plan(**settings: Any) -> colab_run.Plan:
    return make_plan(Settings(**settings), PLACES, 12.5, "stamp")


@pytest.mark.parametrize("mode", [one for one in MODES if one not in TRAINS])
def test_only_two_modes_train(mode: str) -> None:
    found = plan(MODE=mode, CONFIRM_TRAINING=True, REVISION=HASH, REFERENCE="none")
    assert found.training is None
    text = " ".join(part for command in found.commands for part in command)
    assert "cloud_run.py start" not in text
    assert "cloud_run.py resume" not in text


def test_the_plan_of_a_benchmark() -> None:
    found = plan(MODE="generation-benchmark", UNITS_PER_HOUR=2.5)
    look, bench = found.commands
    assert look[:2] == ["examples/cloud_check.py", "environment"]
    assert "--quick" in bench
    assert bench[-2:] == ["--units-per-hour", "2.5"]
    assert found.kept == Path("/content/drive/MyDrive/rinchess/results/stamp-generation-benchmark")
    # Nothing of it is where runs are.
    assert "genesis-seed-2" not in " ".join(bench)
    assert "/content/runs" not in " ".join(bench)
    assert "--full" in plan(MODE="generation-benchmark", FULL_GENERATION=True).commands[1]
    local = plan(MODE="full-benchmark", USE_DRIVE=False)
    assert local.kept == Path("/content/kept/results/stamp-full-benchmark")


def parsed(command: list[str], monkeypatch: pytest.MonkeyPatch) -> Any:
    """Return how ``cloud_run.py`` understands a command."""
    found: list[Any] = []
    monkeypatch.setattr(cloud_run, command[1], found.append)
    monkeypatch.setattr(sys, "argv", ["cloud_run.py", *command[1:]])
    cloud_run.main()
    return found[0]


def test_the_plan_of_the_first_session(monkeypatch: pytest.MonkeyPatch) -> None:
    reference = "reference/run.json"
    found = plan(MODE="start", REFERENCE=reference, MAX_UNITS=20, UNITS_PER_HOUR=2, **TRAIN)
    assert found.training is not None
    options = parsed(found.training, monkeypatch)
    assert (options.config, options.seed, options.target) == ("pilot8", 2, 200)
    assert options.reference == Path("/content/drive/MyDrive/rinchess") / reference
    assert options.run == Path("/content/runs/genesis-seed-2").resolve()
    assert options.backups.name == "genesis-seed-2"
    assert options.device == "cuda"
    assert not options.accept_revision
    assert options.limits.seconds == pytest.approx((8 * 60 - 12.5) * 60)
    assert "--without-reference" in (plan(MODE="start", REFERENCE="none", **TRAIN).training or [])


def test_the_plan_of_a_later_session(monkeypatch: pytest.MonkeyPatch) -> None:
    found = plan(MODE="resume", MORE_GENERATIONS=5, TAKE_OVER=True, BACKUP="r1", **TRAIN)
    assert found.training is not None
    options = parsed(found.training, monkeypatch)
    assert (options.generations, options.take_over, options.backup) == (5, True, "r1")
    assert options.limits.units is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"MODE": "train"}, "MODE must be one of"),
        ({"MODE": "resume", "REVISION": HASH}, "tick CONFIRM_TRAINING"),
        ({"MODE": "resume", "CONFIRM_TRAINING": True}, "complete hash"),
        ({"MODE": "start", **TRAIN}, "needs REFERENCE"),
        ({"MODE": "resume", **TRAIN, "USE_DRIVE": False}, "needs USE_DRIVE"),
        ({"MODE": "resume", **TRAIN, "TARGET": 0}, "must be positive"),
        ({"MAX_UNITS": 5.0}, "UNITS_PER_HOUR"),
        ({"SEED": "2"}, "SEED must be a int"),
        ({"TARGET": True}, "TARGET must be a int"),
        ({"SESSION_HOURS": -1.0}, "cannot be negative"),
        ({"SESSION_HOURS": float("nan")}, "must be a float"),
        ({"RUN_NAME": "../other"}, "plain name"),
    ],
)
def test_impossible_settings(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        Settings(**settings)


def test_unknown_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"MODE": "validate", "SEEDS": 3}))
    with pytest.raises(SettingsError, match="SEEDS"):
        Settings.read(path)
    for text, message in (("{", "no JSON"), ("3", "no record"), ('["MODE"]', "no record")):
        path.write_text(text)
        with pytest.raises(SettingsError, match=message):
            Settings.read(path)
    path.write_text(json.dumps({"UNITS_PER_HOUR": 2}))  # A form writes whole numbers like this.
    assert Settings.read(path).UNITS_PER_HOUR == 2


# Carrying it out


def test_a_failure_ends_a_plan_and_keeps_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done: list[str] = []

    def fake(command: list[str], **_: Any) -> Any:
        done.append(command[1])
        (tmp_path / "results/log.txt").write_text("the reason")
        return subprocess.CompletedProcess(command, 3 if command[1] == "bad" else 0)

    monkeypatch.setattr(colab_run.subprocess, "run", fake)  # type: ignore[attr-defined]
    replaced: list[Any] = []
    results, kept = tmp_path / "results", tmp_path / "kept"
    bad = colab_run.Plan([["good"], ["bad"], ["never"]], ["train"], results, kept, [results])
    assert colab_run.carry_out(bad, lambda *one: replaced.append(one)) == 3
    assert done == ["good", "bad"]
    assert (kept / "log.txt").read_text() == "the reason"
    assert replaced == []


def test_training_replaces_the_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    replaced: list[Any] = []
    monkeypatch.chdir(colab_run.TRAINING)
    colab_run.carry_out(colab_run.Plan([], ["train"]), lambda *one: replaced.append(one))
    assert replaced == [(sys.executable, [sys.executable, "train"])]


def test_the_age_of_a_runtime(tmp_path: Path) -> None:
    places = Places(tmp_path, tmp_path)
    assert colab_run.minutes_since(places) == 0
    places.began.touch()
    before = time.time() - 600
    os.utime(places.began, (before, before))
    assert colab_run.minutes_since(places) == pytest.approx(10, abs=0.5)
