"""The programs for cloud machines say what is wrong before it costs anything."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import cloud_check  # noqa: E402
import cloud_setup  # noqa: E402

GPU = {"name": "Tesla T4", "memory.total": "15360", "driver_version": "580.82.07"}
MUCH = 100 << 30


# Setup


def test_a_usual_runtime_can_be_used() -> None:
    assert cloud_setup.problems(GPU, "Linux", "x86_64", MUCH) == []


@pytest.mark.parametrize(
    ("changes", "advice"),
    [
        ({"gpu": None}, "Change runtime type"),
        ({"gpu": GPU | {"driver_version": "570.12"}}, "needs 580 or later"),
        ({"gpu": GPU | {"driver_version": "[N/A]"}}, "needs 580 or later"),
        ({"free": 3 << 30}, "only 3 GiB are free"),
        ({"system": "Darwin", "machine": "arm64"}, "see README.md"),
    ],
)
def test_every_problem_has_advice(
    changes: dict[str, Any], advice: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cloud_setup, "STAMP", tmp_path / "stamp.json")
    values: dict[str, Any] = {
        "gpu": GPU,
        "system": "Linux",
        "machine": "x86_64",
        "free": MUCH,
    } | changes
    (found,) = cloud_setup.problems(**values)
    assert advice in found


def test_nothing_is_installed_on_a_machine_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cloud_setup, "query_gpu", lambda: None)
    monkeypatch.setattr(cloud_setup, "setup", lambda: pytest.fail("installed something"))
    monkeypatch.setattr(sys, "argv", ["cloud_setup.py"])
    with pytest.raises(SystemExit, match="cannot be used"):
        cloud_setup.main()


@pytest.fixture
def commands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    """Record commands instead of running them, on a machine where both tools exist."""
    found: list[list[str]] = []
    monkeypatch.setattr(cloud_setup, "run", lambda command, **_: found.append(list(command)))
    monkeypatch.setattr(cloud_setup, "STAMP", tmp_path / "stamp.json")
    monkeypatch.setattr("shutil.which", lambda name: f"/bin/{name}")
    monkeypatch.setenv("PATH", "/bin")

    def output(command: list[str]) -> str:
        return f"rustc {cloud_setup.RUST} (x)" if command[0] == "rustc" else "True"

    monkeypatch.setattr(cloud_setup, "output_of", output)
    return found


def test_a_second_setup_does_nothing(commands: list[list[str]]) -> None:
    cloud_setup.setup()
    assert [one[1] for one in commands] == ["sync", "run"]
    sync, build = commands
    assert "--no-default-groups" in sync
    assert sync[-1] == "cuda"
    assert {"--no-sync", "--release"} <= set(build)
    commands.clear()
    cloud_setup.setup()
    assert commands == []


def test_a_change_is_installed(commands: list[list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    cloud_setup.setup()
    commands.clear()
    usual = cloud_setup.sources()
    monkeypatch.setattr(cloud_setup, "sources", lambda: usual | {"extension": "another"})
    cloud_setup.setup()
    assert len(commands) == 2


def test_a_failed_setup_is_not_remembered(
    commands: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(command: list[str], **_: Any) -> None:
        raise cloud_setup.SetupError(f"{command[0]} failed")

    monkeypatch.setattr(cloud_setup, "run", fail)
    with pytest.raises(cloud_setup.SetupError):
        cloud_setup.setup()
    assert not cloud_setup.STAMP.exists()


def test_the_versions_are_those_of_this_repository() -> None:
    text = (cloud_setup.TRAINING / "pyproject.toml").read_text()
    assert "cuda = [" in text
    lock = (cloud_setup.TRAINING / "uv.lock").read_text()
    assert 'version = "2.16.0+cu132"' in lock


# The look at a machine


def machine(**changes: Any) -> dict[str, Any]:
    return {
        "torch_cuda": "13.2",
        "device": "cuda",
        "gpu_memory": 15 << 30,
        "memory": 12 << 30,
        "disk_free": MUCH,
        "is_release_build": True,
    } | changes


@pytest.mark.parametrize(
    ("changes", "advice"),
    [
        ({"torch_cuda": None, "device": "cpu"}, "cloud_setup.py"),
        ({"device": "cpu"}, "does not find a GPU"),
        ({"gpu_memory": 4 << 30}, "choose another one"),
        ({"memory": 2 << 30}, "larger machine"),
        ({"disk_free": 1 << 30}, "make room"),
        ({"is_release_build": False}, "debug build"),
    ],
)
def test_the_look_finds_every_problem(changes: dict[str, Any], advice: str) -> None:
    assert cloud_check.problems(machine(), "cuda") == []
    (found,) = cloud_check.problems(machine(**changes), "cuda")
    assert advice in found


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str) -> int:
    monkeypatch.setattr(sys, "argv", ["cloud_check.py", *arguments])
    with pytest.raises(SystemExit) as end:
        cloud_check.main()
    assert isinstance(end.value.code, int)
    return end.value.code


def test_the_look_writes_a_report_without_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "machine.json"
    monkeypatch.setattr(cloud_check, "MEMORY", 0)
    monkeypatch.setattr(cloud_check, "SPACE", 0)
    status = run(monkeypatch, "environment", "--device", "cpu", "--json", str(path))
    found = json.loads(path.read_text())
    assert status == bool(found["problems"])  # A debug build is one.
    assert found["machine"]["matmul_precision"] == "highest"
    assert str(Path.home()) not in path.read_text()
    if not torch.cuda.is_available():
        assert run(monkeypatch, "environment") == 1


def test_all_checks_run_even_if_one_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wanted = [
        cloud_check.Step("good", ("-c", "print('fine')")),
        cloud_check.Step("bad", ("-c", "print('the reason'); raise SystemExit(3)")),
        cloud_check.Step("last", ("-c", "")),
    ]
    monkeypatch.setattr(cloud_check, "steps", lambda *_, **__: wanted)
    path = tmp_path / "checks.json"
    options = ("--device", "cpu", "--logs", str(tmp_path / "logs"), "--json", str(path))
    assert run(monkeypatch, "correctness", *options) == 1
    found = json.loads(path.read_text())
    assert [one["status"] for one in found["checks"]] == [0, 3, 0]
    assert not found["is_passed"]
    assert "the reason" in capsys.readouterr().out
    assert (tmp_path / "logs/good.txt").read_text() == "fine\n"
    assert run(monkeypatch, "correctness", *options, "--only", "good", "last") == 0


def test_every_check_exists_and_needs_the_device() -> None:
    found = cloud_check.steps("cuda", has_tests=True)
    assert len({one.name for one in found}) == len(found) == 12
    for one in found[:-1]:
        assert (cloud_check.TRAINING / one.arguments[0]).is_file()
        assert "cuda" in one.arguments
