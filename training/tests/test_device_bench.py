"""Measurements of different devices are only compared if they are about the same valid work."""

import copy
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import bench_report  # noqa: E402
import costs  # noqa: E402
import device_compare  # noqa: E402
import generation_bench  # noqa: E402
import update_fixtures  # noqa: E402
from eight_cases import small8  # noqa: E402
from rinchess_rl.evaluation import pilot_evaluation, plan_round  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    EIGHT_VARIANTS,
    PopulationConfig,
    pilot8_config,
    telemetry,
)

CPU = torch.device("cpu")


# Costs


def test_the_costs_of_a_goal() -> None:
    found = costs.Costs(minutes=6, units_per_hour=2, evaluation_seconds=0, overhead=6, session=2.1)
    goal = found.goal(100)
    assert goal["training_hours"] == pytest.approx(10)
    assert goal["sessions"] == 5  # Each has two hours for training.
    assert goal["hours"] == pytest.approx(10.5)
    assert goal["units"] == pytest.approx(21)
    assert found.goal(100, first=90)["units"] == pytest.approx(2.2)
    whole = found.to_dict()
    assert whole["is_projection"]
    assert whole["units_per_generation"] == pytest.approx(0.2)
    assert whole["generations_per_unit"] == pytest.approx(5)
    assert whole["generations_per_200_units"] == pytest.approx(1000)
    assert [one["generations"] for one in whole["goals"]] == [200, 500, 1000, 5000, 10000]


def test_evaluation_is_counted_as_it_is_planned() -> None:
    definition, agents = pilot_evaluation(seed=1, device="cpu"), tuple(EIGHT_VARIANTS)
    planned = 0
    for completed in range(1, 401):
        planned += len(plan_round(completed, agents, definition))
        assert costs.evaluation_pairs(completed) == planned
    with_games = costs.Costs(minutes=6, units_per_hour=2, evaluation_seconds=3)
    assert with_games.goal(400)["evaluation_hours"] == pytest.approx(planned * 3 / 3600)


@pytest.mark.parametrize(
    "changes",
    [
        {"minutes": 0},
        {"minutes": float("nan")},
        {"units_per_hour": -1},
        {"overhead": -1},
        {"evaluation_seconds": -1},
        {"session": 0.1},
    ],
)
def test_impossible_costs(changes: dict[str, float]) -> None:
    values: dict[str, float] = {"minutes": 6, "units_per_hour": 2} | changes
    with pytest.raises(ValueError, match=r"must be|cannot be|fits"):
        costs.Costs(**values)


def test_costs_from_the_command_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def run(*arguments: str) -> str:
        monkeypatch.setattr(sys, "argv", ["costs.py", *arguments])
        costs.main()
        return capsys.readouterr().out

    text = run("--units-per-hour", "2", "5", "--minutes", "9", "4")
    assert "Projection, no measurement" in text
    assert "| G10000 |" in text
    assert "Apple M5 21.69 min" in text
    with pytest.raises(SystemExit):
        run("--units-per-hour", "2", "--minutes", "9", "4")
    path = tmp_path / "failed.json"
    path.write_text(json.dumps({"format": "rinchess-generation-bench", "status": "failed"}))
    with pytest.raises(SystemExit, match="no successful report"):
        run("--units-per-hour", "2", "--reports", str(path))


# A generation


def small(ratio: Fraction | int = 1) -> PopulationConfig:
    return small8(run="bench", label="bench", warmup=0, replay_ratio=Fraction(ratio))


def test_the_work_is_that_of_the_pilot() -> None:
    usual, found = pilot8_config(seed=0), generation_bench.configuration()
    changed = {"run", "label", "warmup"}
    one, two = usual.to_dict(), found.to_dict()
    assert {name for name in one if one[name] != two[name]} <= changed | {"budget"}
    assert found.replay_ratio == usual.replay_ratio == 1
    assert found.run != usual.run
    assert generation_bench.configuration(generation_bench.QUICK_RATIO).replay_ratio < 1


def run_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *arguments: str) -> dict[str, Any]:
    """Run the program with a very small population, and return its report."""
    path = tmp_path / "report.json"
    monkeypatch.setattr(generation_bench, "configuration", small)
    command = ["--device", "cpu", "--place", str(tmp_path), "--json", str(path), *arguments]
    monkeypatch.setattr(sys, "argv", ["generation_bench.py", *command])
    generation_bench.main()
    found: dict[str, Any] = json.loads(path.read_text())
    return found


def test_a_full_measurement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ("--full", "--natural", "1", "--backups", str(tmp_path), "--units-per-hour", "2")
    found = run_bench(monkeypatch, tmp_path, *options)
    fixed = found["fixed_generation"]
    assert found["status"] == "measured"
    assert found["work"]["games"] == fixed["games"] == 56
    assert fixed["updates"] == fixed["update"]["count"] == 8 * fixed["updates_per_agent"] > 0
    parts = {name: one for name, one in fixed["seconds"].items() if name != "all"}
    assert sum(parts.values()) == pytest.approx(fixed["seconds"]["all"])
    assert parts["learning"] > sum(parts.values()) / 10
    same = found["same_games_all_updates"]
    assert same["updates"] == fixed["updates"]
    assert same["minutes"] * 60 == pytest.approx(fixed["seconds"]["all"])
    assert len(found["natural_generations"]) == 1
    assert found["backup"]["bytes"] > 0
    assert found["checks"]["stored_run"] == "verified"
    assert found["costs"]["is_projection"]
    assert [one.name for one in tmp_path.iterdir()] == ["report.json"]  # Nothing else stays.
    text = capsys.readouterr().out
    assert "## Costs" in text
    assert "Later generations, whose games differ by device" in text


def test_a_quick_measurement_projects_all_updates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(generation_bench, "QUICK_RATIO", Fraction(1, 3))
    found = run_bench(monkeypatch, tmp_path, "--quick")
    fixed, same = found["fixed_generation"], found["same_games_all_updates"]
    assert fixed["updates"] < same["updates"]
    learning = fixed["seconds"]["learning"] + fixed["seconds"]["replay"]
    assert same["learning_seconds"] == pytest.approx(learning / fixed["updates"] * same["updates"])


def test_agents_that_learn_at_the_same_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    found = run_bench(monkeypatch, tmp_path, "--full", "--learners", "2")
    fixed = found["fixed_generation"]
    assert found["learners"] == fixed["processes"]["count"] == 2
    # Real times, so nothing is counted twice.
    parts = {name: one for name, one in fixed["seconds"].items() if name != "all"}
    assert sum(parts.values()) == pytest.approx(fixed["seconds"]["all"])
    assert all(one >= 0 for one in parts.values())
    assert fixed["update"]["count"] == fixed["updates"] == 8 * fixed["updates_per_agent"] > 0
    real = parts["replay"] + parts["learning"]
    assert fixed["updates_per_second"] == pytest.approx(fixed["updates"] / real)
    each = [one["memory"]["process_peak_resident"] for one in fixed["processes"]["processes"]]
    peaks = {"device_peak_allocated", "device_peak_reserved"}
    assert all(peaks < one["memory"].keys() for one in fixed["processes"]["processes"])
    assert found["all_processes_peak_resident"] == found["process_peak_resident"] + sum(each)
    text = capsys.readouterr().out
    assert "Agents that learned at the same time: 2." in text
    assert "and of all processes" in text
    with pytest.raises(SystemExit):
        run_bench(monkeypatch, tmp_path, "--full", "--learners", "9")


def test_the_memory_of_a_gpu_counts_all_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(generation_bench.all_device_peaks(CPU, None).values()) == {None}
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda _: 200)
    gpu = torch.device("cuda")
    alone = {"device_peak_allocated": 100, "device_peak_reserved": 200}
    assert telemetry.device_peaks(gpu) == generation_bench.all_device_peaks(gpu, None) == alone
    learners = {"processes": [{"memory": telemetry.device_peaks(gpu)} for _ in range(4)]}
    assert generation_bench.all_device_peaks(gpu, learners) == {
        "device_peak_allocated": 500,
        "device_peak_reserved": 1000,
    }


def test_the_same_work_every_time(tmp_path: Path) -> None:
    one, two = (
        generation_bench.measure(small(ratio), CPU, tmp_path)["work"]
        for ratio in (1, Fraction(1, 2))
    )
    # The games do not depend on the number of updates after them.
    for name in ("games_digest", "plies", "state_digest", "state_sketch"):
        assert one[name] == two[name]
    assert one["updates_per_agent"] > two["updates_per_agent"]


def test_an_error_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("the generation broke")

    monkeypatch.setattr(generation_bench, "measure", fail)
    with pytest.raises(SystemExit) as end:
        run_bench(monkeypatch, tmp_path, "--quick")
    assert end.value.code == 1
    found = json.loads((tmp_path / "report.json").read_text())
    assert (found["status"], found["reason"]) == ("failed", "RuntimeError: the generation broke")


# The comparison


SKETCH = {"online": [100.0, -50.0], "exp_avg": [1.0, 2.0]}
FULL_PRECISION = {
    "default_dtype": "torch.float32",
    "matmul_precision": "highest",
    "tf32_matmul": False,
    "tf32_cudnn": False,
    "autocast": False,
}


def host(gpu: str | None = None) -> dict[str, Any]:
    found: dict[str, Any] = {
        "processor": "Apple M5",
        "system": "macOS-26.5",
        "device": "mps",
        "torch": "2.16.0",
        "threads": 4,
        "has_bias_defect": False,
        "is_release_build": True,
        "revision": "aaa",
        "is_dirty": False,
    }
    if gpu:
        found |= {"processor": "x86_64", "system": "Linux", "device": "cuda", "gpu": gpu}
        found |= {"torch": "2.16.0+cu132", "threads": 2, **FULL_PRECISION}
    return found


def updates(time_ms: float, gpu: str | None = None, **changes: Any) -> dict[str, Any]:
    """Return a report of isolated updates."""
    digest = f"state-{gpu}"
    rounds = [time_ms * factor for factor in (0.99, 1.0, 1.01, 1.0)]
    found: dict[str, Any] = {
        "format": "rinchess-update-bench",
        "version": 1,
        "mode": "full",
        "label": "",
        "network": "free",
        "is_complete": True,
        "host": host(gpu),
        "suitability": {"is_suitable": True, "reasons": []},
        "fixture": {
            "seed": 0,
            "batches": 300,
            "rows": 64,
            "digest": "batches",
            "state_digest": digest,
            "state_sketch": copy.deepcopy(SKETCH),
        },
        "checks": {"baseline": {"status": "passed"}},
        "suites": {
            "updates": {
                "status": "measured",
                "noise": 0.01,
                "variants": {
                    "baseline": {
                        "status": "measured",
                        "latency_ms": [[one, one * 1.1] for one in rounds],
                        "throughput_per_s": [1e3 / one for one in rounds],
                        "start_digests": [digest],
                    }
                },
            }
        },
    }
    return changed(found, changes)


def changed(found: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
    for path, value in changes.items():
        *parts, last = path.split("__")
        place = found
        for part in parts:
            place = place[part]
        if value is None:
            del place[last]
        else:
            place[last] = value
    return found


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Return what one real measurement of a very small population contains."""
    return generation_bench.measure(small(), CPU, tmp_path_factory.mktemp("bench"))


def generation(
    measured: dict[str, Any], gpu: str | None = None, factor: float = 1.0, **changes: Any
) -> dict[str, Any]:
    """Return a report of a generation whose times are those of another machine."""
    found: dict[str, Any] = copy.deepcopy(measured) | {
        "format": "rinchess-generation-bench",
        "version": 1,
        "mode": "full",
        "label": "",
        "status": "measured",
        "reason": None,
        "host": host(gpu),
        "suitability": {"is_suitable": True, "reasons": []},
    }
    seconds = found["fixed_generation"]["seconds"]
    found["fixed_generation"]["seconds"] = {name: one * factor for name, one in seconds.items()}
    return changed(found, changes)


def same_code(*_: Any) -> list[str]:
    return []


def compare(*reports: dict[str, Any], **options: Any) -> dict[str, Any]:
    return device_compare.compare(reports, **{"differ": same_code, **options})


def test_devices_are_compared_without_a_verdict() -> None:
    found = compare(updates(240), updates(120, "Tesla T4"), updates(60, "NVIDIA L4"))
    assert found["names"] == ["Apple M5 (mps)", "Tesla T4", "NVIDIA L4"]
    assert [one["in_a_row"]["median"] for one in found["ratios"]] == pytest.approx([1, 0.5, 0.25])
    second = found["ratios"][1]["in_a_row"]
    assert second["low"] < 0.5 < second["high"]
    assert found["verdict"] is None
    assert found["different"]["gpu"] == [None, "Tesla T4", "NVIDIA L4"]
    assert found["different"]["torch"] == ["2.16.0", "2.16.0+cu132", "2.16.0+cu132"]
    assert "has_bias_defect" not in found["different"]
    assert "rounding" in found["initial_states"]["1"]
    text = device_compare.markdown(found)
    assert "There is no verdict on purpose" in text
    assert "They do not say how long a generation takes" in text
    assert "faster" not in text


def test_two_gpus_can_be_compared() -> None:
    found = compare(updates(100, "Tesla T4"), updates(50, "NVIDIA A100-SXM4-40GB"))
    assert found["different"].keys() == {"gpu"}


def test_generations_with_other_numbers_of_learners_are_not_compared(
    measured: dict[str, Any],
) -> None:
    assert measured["learners"] == 1
    old = generation(measured, learners=None)  # From before there was a choice.
    assert compare(old, generation(measured))["ratios"][1]["all"] == pytest.approx(1)
    with pytest.raises(bench_report.IncomparableError, match="same time: 1 and 4"):
        compare(old, generation(measured, learners=4))


def test_generations_are_compared_apart(measured: dict[str, Any]) -> None:
    found = compare(generation(measured), generation(measured, "NVIDIA L4", 0.5))
    assert found["ratios"][1]["all"] == pytest.approx(0.5)
    assert found["ratios"][1]["learning"] == pytest.approx(0.5)
    text = device_compare.markdown(found)
    assert "# Whole generations with fixed work" in text
    assert "Every report is one generation" in text
    with pytest.raises(bench_report.IncomparableError, match="different measurements"):
        compare(generation(measured), updates(100))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("mode", "quick"),
        ("network", "spatial"),
        ("fixture__seed", 1),
        ("fixture__batches", 40),
        ("fixture__rows", 32),
        ("fixture__digest", "other"),
        ("host__torch", "2.17.0+cu132"),
    ],
)
def test_other_updates_are_refused(path: str, value: Any) -> None:
    with pytest.raises(bench_report.IncomparableError, match=path.replace("__", ".")):
        compare(updates(240), updates(120, "Tesla T4", **{path: value}))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("mode", "quick"),
        ("work__configuration", "other"),
        ("work__games_digest", "other"),
        ("work__plies", 1),
        ("work__updates_per_agent", 1),
    ],
)
def test_other_generations_are_refused(measured: dict[str, Any], path: str, value: Any) -> None:
    other = generation(measured, "Tesla T4", **{path: value})
    with pytest.raises(bench_report.IncomparableError, match=path.replace("__", ".")):
        compare(generation(measured), other)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("checks__baseline__status", "failed", "against 64 bits: failed"),
        ("checks", None, "against 64 bits: not run"),
        ("is_complete", False, "did not end"),
        ("suites__updates__status", "rejected", "rejected"),
        ("suites__updates__variants__baseline__status", "failed", "failed"),
        ("suites__updates__variants__baseline__start_digests", ["x"], "did not start"),
        ("host__has_bias_defect", True, "known defect"),
        ("host__is_release_build", False, "debug build"),
        ("host__tf32_matmul", True, "FP32"),
        ("host__tf32_cudnn", None, "FP32"),
        ("host", None, "no description"),
        ("version", 2, "version"),
    ],
)
def test_invalid_updates_are_refused(path: str, value: Any, message: str) -> None:
    with pytest.raises(bench_report.IncomparableError, match=message):
        compare(updates(240), updates(120, "Tesla T4", **{path: value}))


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("status", "failed", "failed"),
        ("checks__stored_run", None, "not verified"),
        ("host__autocast", True, "FP32"),
    ],
)
def test_invalid_generations_are_refused(
    measured: dict[str, Any], path: str, value: Any, message: str
) -> None:
    with pytest.raises(bench_report.IncomparableError, match=message):
        compare(generation(measured), generation(measured, "Tesla T4", **{path: value}))


def test_the_learners_must_be_equal() -> None:
    first = updates(240)
    rounded = {"online": [100.0 + 1e-5, -50.0], "exp_avg": [1.0, 2.0]}
    found = compare(first, updates(120, "Tesla T4", fixture__state_sketch=rounded))
    assert "within rounding: 8.9e-08" in found["initial_states"]["1"]
    other = {"online": [100.1, -50.0], "exp_avg": [1.0, 2.0]}
    with pytest.raises(bench_report.IncomparableError, match="more than rounding"):
        compare(first, updates(120, "Tesla T4", fixture__state_sketch=other))
    equal = compare(first, updates(230, label="again"))
    assert equal["initial_states"]["1"] == "equal in every bit"


def test_an_older_report_needs_its_states(tmp_path: Path) -> None:
    old = updates(240, fixture__state_sketch=None)
    with pytest.raises(bench_report.IncomparableError, match="--describe-states"):
        compare(old, updates(120, "Tesla T4"))
    with pytest.raises(bench_report.IncomparableError, match="--describe-states"):
        compare(old, updates(120, "Tesla T4"), states={"the state of another machine": SKETCH})
    assert compare(old, updates(120, "Tesla T4"), states={"state-None": SKETCH})
    path = tmp_path / "states.json"
    device_compare.describe_states(path)
    states = device_compare.read_states([path])
    own = update_fixtures.start_state("free")
    assert states[update_fixtures.state_digest(own)] == update_fixtures.state_sketch(own)
    path.write_text("{}")
    with pytest.raises(bench_report.IncomparableError, match="not written by"):
        device_compare.read_states([path])


def test_the_code_must_be_the_same() -> None:
    first, other = updates(240), updates(120, "Tesla T4", host__revision="bbb")
    asked: list[Any] = []

    def differ(one: str, two: str, places: Sequence[str]) -> list[str]:
        asked.append((one, two, places))
        return ["training/python/rinchess_rl/learning/learner.py"]

    with pytest.raises(bench_report.IncomparableError, match=r"learner\.py"):
        compare(first, other, differ=differ)
    assert asked == [("aaa", "bbb", device_compare.UPDATE_CODE)]
    assert "not in the measured code" in compare(first, other)["notes"][0]
    assert "nobody knows" in compare(first, other, differ=lambda *_: None)["notes"][0]
    dirty = updates(120, "Tesla T4", host__is_dirty=True)
    assert "uncommitted changes" in compare(first, dirty)["notes"][0]


def test_code_that_writes_a_generation_is_measured_too() -> None:
    """The time of a generation contains its publication and, if asked for, its evaluation."""
    for package in ("checkpoint", "evaluation"):
        assert f"training/python/rinchess_rl/{package}" in device_compare.GENERATION_CODE


def test_the_measured_code_exists() -> None:
    for place in (*device_compare.UPDATE_CODE, *device_compare.GENERATION_CODE):
        assert (device_compare.REPOSITORY / place).exists()
    assert device_compare.changed_files("HEAD", "HEAD", device_compare.UPDATE_CODE) in ([], None)
    assert device_compare.changed_files("HEAD", "no-revision", ()) is None


def test_unsuitable_reports_are_marked() -> None:
    quick = [
        updates(100, gpu, mode="quick", suitability__reasons=["a quick run"])
        for gpu in ("Tesla T4", "NVIDIA L4")
    ]
    found = compare(*quick)
    assert found["unsuitable"] == {"0": ["a quick run"], "1": ["a quick run"]}
    assert "Not suitable for decisions" in device_compare.markdown(found)


def test_the_program_compares_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / "m5.json", tmp_path / "t4.json"]
    for path, report in zip(paths, (updates(240), updates(120, "Tesla T4")), strict=True):
        path.write_text(json.dumps(report))
    outputs = ["--json", str(tmp_path / "c.json"), "--markdown", str(tmp_path / "c.md")]
    monkeypatch.setattr(sys, "argv", ["device_compare.py", *map(str, paths), *outputs])
    device_compare.main()
    assert json.loads((tmp_path / "c.json").read_text())["verdict"] is None
    assert (tmp_path / "c.md").read_text() in capsys.readouterr().out
    paths[1].write_text(json.dumps(updates(120, "Tesla T4", fixture__digest="x")))
    with pytest.raises(SystemExit, match="did other work"):
        device_compare.main()
