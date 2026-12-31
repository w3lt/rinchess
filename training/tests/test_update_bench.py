"""The benchmark of updates repeats its work, and reports what it measured and what it did not."""

import copy
import json
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import bench_report  # noqa: E402
import device_compare  # noqa: E402
import update_bench  # noqa: E402
import update_checks  # noqa: E402
import update_compare  # noqa: E402
import update_fixtures  # noqa: E402
import update_variants  # noqa: E402
from rinchess_rl.learning import ChessTransitions  # noqa: E402
from rinchess_rl.learning.state import differences  # noqa: E402
from rinchess_rl.population import EIGHT_VARIANTS, pilot8_config  # noqa: E402

CPU = torch.device("cpu")
TINY = update_bench.Size(
    rounds=2,
    warm=1,
    latency=2,
    throughput=2,
    sequence=2,
    repeats=2,
    seconds=0.0,
    rows=8,
    sizes=(2, 4),
)
PASSED = update_checks.Check(())


@pytest.fixture(scope="module")
def batches() -> list[ChessTransitions]:
    return update_fixtures.make_batches(3, rows=16)


def test_fixtures_repeat(batches: list[ChessTransitions]) -> None:
    again = update_fixtures.make_batches(3, rows=16)
    assert update_fixtures.digest(again) == update_fixtures.digest(batches)
    other = update_fixtures.make_batches(3, rows=16, seed=1)
    assert update_fixtures.digest(other) != update_fixtures.digest(batches)


def test_batches_have_the_asked_size_and_differ(batches: list[ChessTransitions]) -> None:
    assert [len(one.action) for one in batches] == [16, 16, 16]
    assert len({update_fixtures.digest([one]) for one in batches}) == 3


def test_saved_batches_are_equal(batches: list[ChessTransitions], tmp_path: Path) -> None:
    update_fixtures.save(batches, tmp_path / "batches.npz")
    found = update_fixtures.load(tmp_path / "batches.npz")
    assert len(found) == len(batches)
    assert update_fixtures.digest(found) == update_fixtures.digest(batches)


def test_networks_are_those_of_the_population() -> None:
    models = pilot8_config(seed=0).models()
    for agent, variant in EIGHT_VARIANTS.items():
        if variant.name == "exploratory":
            assert update_fixtures.network_config("free") == models[agent]
        else:
            assert update_fixtures.network_config(variant.name) == models[agent]
    assert len({update_fixtures.network_config(name) for name in update_fixtures.NETWORKS}) == 3
    with pytest.raises(ValueError, match="no network"):
        update_fixtures.network_config("softmax")


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_fresh_learners_are_equal(network: str) -> None:
    state = update_fixtures.start_state(network)
    one, two = (update_fixtures.fresh_learner(state, network, CPU) for _ in range(2))
    assert differences(one.capture(), two.capture()) == []
    assert one.updates == update_fixtures.STEPS
    assert all(bool(moment.any()) for moment in state.optimizer.second.values())


def nudged(state: Any) -> Any:
    """Move every number of a learner by one unit in the last place, up or down."""
    found = copy.deepcopy(state)
    generator = torch.Generator().manual_seed(1)
    for name, tensor in found.tensors():
        if not name.startswith("step/"):
            is_up = torch.rand(tensor.shape, generator=generator) < 0.5
            ends = (torch.full_like(tensor, end) for end in (torch.inf, -torch.inf))
            tensor.copy_(torch.where(is_up, *(torch.nextafter(tensor, one) for one in ends)))
    return found


def test_a_sketch_tells_rounding_from_a_change() -> None:
    state = update_fixtures.start_state("free")
    sketch = update_fixtures.state_sketch(state)
    assert sketch == update_fixtures.state_sketch(update_fixtures.start_state("free"))
    assert set(sketch) == {"online", "target", "step", "exp_avg", "exp_avg_sq"}
    assert sketch["online"] != sketch["target"]

    rounded = nudged(state)
    assert update_fixtures.state_digest(rounded) != update_fixtures.state_digest(state)
    distance = update_fixtures.sketch_difference(sketch, update_fixtures.state_sketch(rounded))
    assert 0 < distance < device_compare.STATE_LIMIT / 10

    changed = copy.deepcopy(state)
    changed.online.tensors["network.squares.file.weight"].mul_(1.001)
    distance = update_fixtures.sketch_difference(sketch, update_fixtures.state_sketch(changed))
    assert distance > device_compare.STATE_LIMIT
    assert update_fixtures.sketch_difference(sketch, {}) == float("inf")


def test_the_target_network_differs_from_the_online_network() -> None:
    # Otherwise nobody would notice if a variant exchanged them.
    state = update_fixtures.start_state("free")
    changed = [
        name
        for name, tensor in state.online.tensors.items()
        if not torch.equal(tensor, state.target.tensors[name])
    ]
    assert len(changed) == len(state.online.tensors)


def test_a_learner_can_go_back(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    learner = update_fixtures.fresh_learner(state, "free", CPU)
    before = update_fixtures.state_digest(learner.capture())
    learner.update(batches[0].encode(update_fixtures.agent_of(learner)))
    assert update_fixtures.state_digest(learner.capture()) != before
    update_fixtures.reset(learner, state)
    assert differences(learner.capture(), state) == []
    assert update_fixtures.state_digest(learner.capture()) == before


# Blocks


class Log:
    """The order in which clocks are read, updates are made, and the device is waited for."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.events: list[str] = []
        self.starts: list[str] = []
        update = update_variants.update

        def now() -> float:
            self.events.append("clock")
            return float(len(self.events))

        def logged(variant: Any, learner: Any, batch: Any) -> Any:
            self.events.append("update")
            return update(variant, learner, batch)

        monkeypatch.setattr(update_bench, "now", now)
        monkeypatch.setattr(update_bench, "finish", lambda _: self.events.append("finish"))
        monkeypatch.setattr(update_bench, "update", logged)


def block(batches: list[ChessTransitions], name: str = "baseline") -> update_bench.Block:
    state = update_fixtures.start_state("free")
    learner = update_fixtures.fresh_learner(state, "free", CPU)
    size = replace(TINY, latency=2, throughput=3)
    work = update_bench.Work(state, [batches[n % 3] for n in range(5)], size)
    return update_bench.run_block(update_variants.VARIANTS[name], learner, work)


def test_what_is_synchronized(
    batches: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    log = Log(monkeypatch)
    found = block(batches)
    timed = " ".join(log.events)
    # Latency waits before and after each update. Throughput only waits once, at the end.
    assert timed.count("clock update finish clock") == 2
    assert timed.endswith("finish clock update update update finish clock")
    # The clock counts events here, so nothing else happened in between.
    assert len(found.latency_ms) == 2
    assert found.throughput == pytest.approx(3 / 5)


@pytest.mark.parametrize("name", update_variants.VARIANTS)
def test_blocks_start_from_the_same_state(name: str, batches: list[ChessTransitions]) -> None:
    expected = update_fixtures.state_digest(update_fixtures.start_state("free"))
    assert block(batches, name).starts == (expected, expected)


def test_another_start_is_an_error(
    batches: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(update_bench, "reset", lambda *_: None)
    with pytest.raises(RuntimeError, match="another state"):
        block(batches)


def test_the_order_rotates() -> None:
    names = [str(n) for n in range(7)]
    orders = [update_bench.order_of(names, number) for number in range(10)]
    assert all(sorted(order) == names for order in orders)
    for place in range(7):
        times = Counter(order[place] for order in orders)
        assert set(times.values()) <= {1, 2}
    # Nor does one of them always follow the same other one.
    pairs = Counter(pair for order in orders for pair in pairwise(order))
    assert max(pairs.values()) <= 3


# Verdicts


@pytest.mark.parametrize(
    ("ratios", "noise", "expected"),
    [
        ([0.90, 0.91, 0.89, 0.90], 0.02, "faster"),
        ([1.10, 1.11, 1.09, 1.10], 0.02, "slower"),
        ([0.99, 0.985, 0.99, 0.99], 0.02, "inconclusive"),
        ([0.80, 0.90, 1.20, 1.10, 0.95], 0.02, "inconclusive"),
        ([0.90, 0.91, 0.89, 0.90], 0.15, "inconclusive"),
    ],
)
def test_judge(ratios: list[float], noise: float, expected: str) -> None:
    assert update_bench.judge(ratios, noise) == expected


def results(**throughput: list[float]) -> dict[str, list[update_bench.Block]]:
    return {
        name.replace("_", "-"): [update_bench.Block([1e3 / x], x, ("", "")) for x in values]
        for name, values in throughput.items()
    }


def test_ratios_belong_to_their_round() -> None:
    # The machine becomes slower by half, and the variant is always 25% faster.
    found = update_bench.summarize(
        results(baseline=[4, 3, 2], baseline_again=[4.04, 3, 2], split=[5, 3.75, 2.5]),
        {"baseline": PASSED, "split": PASSED},
        reasons=[],
    )
    assert found["noise"] == pytest.approx(0.04 / 4.04)
    split = found["variants"]["split"]
    assert split["ratio"] == pytest.approx({"median": 0.8, "low": 0.8, "high": 0.8})
    assert split["verdict"] == "faster"
    assert found["variants"]["baseline-again"]["status"] == "measured"


def test_only_checked_and_suitable_times_have_a_verdict() -> None:
    times = results(baseline=[4, 4], baseline_again=[4, 4], split=[5, 5])
    wrong = update_checks.Check(("gradients: error",))
    found = update_bench.summarize(times, {"baseline": PASSED, "split": wrong}, reasons=[])
    assert found["variants"]["split"]["status"] == "rejected"
    assert found["variants"]["split"]["verdict"] is None
    # If the learner itself is wrong on a device, nothing there means anything.
    found = update_bench.summarize(times, {"baseline": wrong, "split": PASSED}, reasons=[])
    assert {one["status"] for one in found["variants"].values()} == {"rejected"}
    found = update_bench.summarize(
        times, {"baseline": PASSED, "split": PASSED}, reasons=["a quick run"]
    )
    assert found["variants"]["split"]["status"] == "measured"
    assert found["variants"]["split"]["verdict"] is None


# Parts


@pytest.mark.usefixtures("one_thread")
def test_the_parts_of_a_step_are_a_step(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    one, two = (update_fixtures.fresh_learner(state, "free", CPU) for _ in range(2))
    gradients = update_checks.observe(
        update_variants.VARIANTS["baseline"], one, state, batches[0]
    ).gradients
    update_fixtures.reset(one, state)
    one.apply_gradients(gradients)
    parts = update_bench.optimizer_parts(two, gradients)
    assert tuple(parts) == update_bench.STEP_PARTS
    for part in parts.values():
        part()
    left, right = one.capture(), two
    right._discard()
    right.updates += 1
    assert differences(left, right.capture()) == []


# First passes and memory


def test_the_primer_has_unused_shapes() -> None:
    batches = update_fixtures.make_batches(20)
    for name in update_bench.SEQUENCED:
        variant = update_variants.VARIANTS[name]
        primer = update_bench.primer_of(batches, variant)
        used = set().union(*(update_bench.shapes_of(one, variant) for one in batches))
        own = update_bench.shapes_of(primer, update_variants.VARIANTS["baseline"])
        # Neither for training nor for reading.
        assert not {one.size for one in used} & {one.size for one in own}
        assert len(primer.action) < 64


def test_a_shape_that_was_only_read_is_new_for_training(batches: list[ChessTransitions]) -> None:
    baseline = update_variants.VARIANTS["baseline"]
    shapes = update_bench.shapes_of(batches[0], baseline)
    assert {one.is_trained for one in shapes} == {True, False}
    (trained,) = (one for one in shapes if one.is_trained)
    assert trained not in {replace(one, is_trained=False) for one in shapes}


def test_shapes_belong_to_groups(batches: list[ChessTransitions]) -> None:
    batch = batches[0]
    pieces = (batch.before.pieces > 0).sum(axis=1)
    whole = update_bench.shapes_of(batch, update_variants.VARIANTS["baseline"])
    size = (16, int(pieces.max()), int(batch.before.action_count.max()))
    assert update_bench.Shape(True, *size) in whole
    assert whole == update_bench.shapes_of(batch, update_variants.VARIANTS["control"])
    split = update_bench.shapes_of(batch, update_variants.VARIANTS["split"])
    assert {one.rows for one in split} <= {8, 7, 6}


def test_the_first_pass_is_divided_by_new_and_seen_shapes() -> None:
    times = [[30.0, 14.0, 20.0], [10.0, 10.0, 10.0], [10.0, 9.0, 11.0], [16.0, 15.0, 17.0]]
    found = update_bench.compare_passes(times, [True, False, True], has_emptied=True)
    assert found["first_pass_excess_ms"] == pytest.approx((20 + 4 + 10) / 3)
    assert found["excess_on_new_shapes_ms"] == pytest.approx(15)
    assert found["excess_on_seen_shapes_ms"] == pytest.approx(4)
    assert found["repeat_difference_ms"] == pytest.approx(0)
    assert found["allocator_refill_ms"] == pytest.approx(6)
    assert found["new_shape_batches"] == 2
    # Nothing here can tell compilation from other work of a first use.
    assert found["compilation"] == "not measured"


def test_what_cannot_be_divided_is_missing() -> None:
    times = [[3.0, 3.0], [2.0, 2.0], [2.0, 2.0], [2.0, 2.0]]
    found = update_bench.compare_passes(times, [True, True], has_emptied=False)
    assert found["excess_on_seen_shapes_ms"] is None
    assert found["allocator_refill_ms"] is None
    assert "unsupported" in found["allocator"]


def child_task(batches: list[ChessTransitions], path: Path, kind: str) -> dict[str, Any]:
    update_fixtures.save(batches, path / "batches.npz")
    return {
        "kind": kind,
        "variant": "split",
        "network": "free",
        "device": "cpu",
        "path": str(path / "batches.npz"),
    }


def test_a_child_measures_passes(batches: list[ChessTransitions], tmp_path: Path) -> None:
    found = update_bench.run_child(child_task(batches[:2], tmp_path, "shapes"))
    assert [len(one) for one in found["passes_ms"]] == [2, 2, 2, 2]
    assert found["digest"] == update_fixtures.digest(batches[:2])
    start = update_fixtures.state_digest(update_fixtures.start_state("free"))
    assert found["start_digests"] == [start]
    assert found["is_new"][0] is True


def test_memory_says_what_is_unsupported(batches: list[ChessTransitions], tmp_path: Path) -> None:
    found = update_bench.memory_child(child_task(batches[:2], tmp_path, "memory"))
    assert found["process_peak_resident"] > 0
    assert found["device_peak_allocated"]["status"] == "unsupported"
    assert found["device_reserved_at_end"]["status"] == "unsupported"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda")
def test_memory_on_cuda_has_a_peak(batches: list[ChessTransitions], tmp_path: Path) -> None:
    task = child_task(batches[:2], tmp_path, "memory") | {"device": "cuda"}
    found = update_bench.memory_child(task)
    assert 0 < found["device_peak_allocated"] <= found["device_peak_reserved"]


def test_a_failed_child_is_a_failure(
    batches: list[ChessTransitions], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = child_task(batches[:1], tmp_path, "shapes") | {"network": "softmax"}
    with pytest.raises(RuntimeError, match="no network 'softmax'"):
        update_bench.run_child(task)

    def broken(task: dict[str, Any]) -> dict[str, Any]:
        if task["variant"] == "split":
            raise RuntimeError("MPS backend out of memory")
        return {"process_peak_resident": 2**20}

    monkeypatch.setattr(update_bench, "run_child", broken)
    passing(monkeypatch)
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "memory")
    assert code == 1
    variants = found["suites"]["memory"]["variants"]
    assert variants["split"]["status"] == "failed"
    assert variants["preset"]["status"] == "measured"
    assert found["failures"] == ["memory of split: RuntimeError: MPS backend out of memory"]


# The program


def run(
    monkeypatch: pytest.MonkeyPatch, path: Path, *arguments: str, size: Any = TINY
) -> tuple[int, dict[str, Any]]:
    monkeypatch.setattr(update_bench, "QUICK", size)
    monkeypatch.setattr(sys, "argv", ["update_bench.py", *arguments, "--json", str(path)])
    try:
        update_bench.main()
    except SystemExit as end:
        return int(end.code or 0), json.loads(path.read_text())
    return 0, json.loads(path.read_text())


def test_the_program_measures_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    suites = ("updates", "rows", "attention", "optimizer")
    code, found = run(
        monkeypatch, tmp_path / "a.json", "--quick", "--label", "try", "--suite", *suites
    )
    assert code == 0
    assert found["failures"] == []
    assert (found["format"], found["version"]) == ("rinchess-update-bench", 1)
    assert (found["mode"], found["label"], found["network"]) == ("quick", "try", "free")
    assert not found["suitability"]["is_suitable"]
    assert any("quick" in reason for reason in found["suitability"]["reasons"])
    assert "not suitable for decisions" in capsys.readouterr().out

    assert found["checks"].keys() == update_variants.VARIANTS.keys()
    for check in found["checks"].values():
        assert check["status"] == "passed"
        assert check["errors"].keys() == set(update_checks.KINDS)
        assert {"absolute", "normalized", "limit"} <= check["errors"]["gradients"].keys()
        assert check["flips"]["unexplained"] == 0

    measured = {name for name, one in found["suites"].items() if one["status"] == "measured"}
    assert measured == set(suites)
    for name in ("shapes", "memory"):
        assert found["suites"][name] == {"status": "not run", "reason": "not asked for"}
    updates = found["suites"]["updates"]
    assert updates["variants"].keys() == {*update_variants.VARIANTS, "baseline-again"}
    for one in updates["variants"].values():
        assert [len(times) for times in one["latency_ms"]] == [2, 2]
        assert len(one["throughput_per_s"]) == 2
        assert one["verdict"] is None
        assert set(one["start_digests"]) == {found["fixture"]["state_digest"]}
    assert [row["rows"] for row in found["suites"]["rows"]["sizes"]] == [2, 4]
    assert tuple(found["suites"]["rows"]["sizes"][0]["parts"]) == update_bench.ROW_PARTS
    assert "isolated" in found["suites"]["rows"]["note"]
    assert tuple(found["suites"]["optimizer"]["parts"]) == update_bench.STEP_PARTS


def test_a_wrong_device_is_measured_but_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong = update_checks.Check(("values: error 1.0e+00 above 1.0e-06",))
    monkeypatch.setattr(
        update_bench, "verify", lambda variants, *_: {one.name: wrong for one in variants}
    )
    monkeypatch.setattr(update_bench, "ignores_bias", lambda _: True)
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "optimizer")
    assert code == 1
    assert found["host"]["has_bias_defect"]
    assert found["suites"]["optimizer"]["status"] == "rejected"
    assert "baseline" in found["suites"]["optimizer"]["reason"]
    assert found["suites"]["optimizer"]["parts"]
    assert any("defect" in reason for reason in found["suitability"]["reasons"])
    assert any("baseline" in reason for reason in found["suitability"]["reasons"])
    assert any("baseline" in failure for failure in found["failures"])


def passing(monkeypatch: pytest.MonkeyPatch, **others: update_checks.Check) -> None:
    monkeypatch.setattr(
        update_bench,
        "verify",
        lambda variants, *_: {one.name: others.get(one.name, PASSED) for one in variants},
    )


def dying(monkeypatch: pytest.MonkeyPatch, name: str, after: int = 0) -> list[str]:
    """Let updates of a variant fail after some of them. Returns whose updates were made."""
    original, calls = update_variants.update, []

    def fragile(variant: Any, learner: Any, batch: Any) -> Any:
        calls.append(variant.name)
        if variant.name == name and calls.count(name) > after:
            raise RuntimeError("MPS backend out of memory")
        return original(variant, learner, batch)

    monkeypatch.setattr(update_bench, "update", fragile)
    return calls


@pytest.mark.parametrize("after", [0, 11])
def test_a_dying_variant_does_not_take_the_others_along(
    after: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing(monkeypatch)
    dying(monkeypatch, "split", after)
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "updates")
    assert code == 1
    updates = found["suites"]["updates"]
    assert updates["status"] == "measured"
    split = updates["variants"].pop("split")
    assert split["status"] == "failed"
    assert "out of memory" in split["reason"]
    assert split["verdict"] is None
    assert len(split["throughput_per_s"]) == (1 if after else 0)
    assert len(updates["variants"]) == 6
    for one in updates["variants"].values():
        assert one["status"] == "measured"
        assert len(one["throughput_per_s"]) == 2
        assert set(one["start_digests"]) == {found["fixture"]["state_digest"]}
    assert found["failures"] == ["updates of split: RuntimeError: MPS backend out of memory"]


def test_a_variant_that_died_in_its_check_is_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing(monkeypatch, split=update_checks.Check(("RuntimeError: memory",), has_crashed=True))
    calls = dying(monkeypatch, "none")
    _, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "updates")
    assert "split" not in calls
    assert found["suites"]["updates"]["variants"]["split"]["status"] == "rejected"


def test_nothing_is_compared_without_the_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing(monkeypatch)
    dying(monkeypatch, "baseline")
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "updates")
    assert code == 1
    assert found["suites"]["updates"]["status"] == "failed"


def test_broken_checks_are_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise KeyError("exp_avg")

    monkeypatch.setattr(update_bench, "verify", broken)
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick")
    assert code == 1
    assert found["failures"] == ["checks: KeyError: 'exp_avg'"]
    assert {one["status"] for one in found["suites"].values()} == {"not run"}
    assert not found["suitability"]["is_suitable"]


def test_a_report_is_written_after_each_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing(monkeypatch)

    def stopped(*_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(update_bench.SUITES, "memory", stopped)
    path = tmp_path / "a.json"
    with pytest.raises(KeyboardInterrupt):
        run(monkeypatch, path, "--quick", "--suite", "optimizer", "memory")
    found = json.loads(path.read_text())
    assert found["suites"]["optimizer"]["status"] == "measured"
    assert found["suites"]["memory"]["status"] == "not run"
    assert not found["is_complete"]


def test_a_suite_without_any_result_has_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    passing(monkeypatch)

    def broken(_: Any) -> None:
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setattr(update_bench, "run_child", broken)
    _, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--suite", "memory")
    assert found["suites"]["memory"]["status"] == "failed"


@pytest.mark.parametrize("output", ["", "no json", "[1]"])
def test_unreadable_children_are_failures(output: str, monkeypatch: pytest.MonkeyPatch) -> None:
    done = subprocess.CompletedProcess([], 0, output, "")
    monkeypatch.setattr(subprocess, "run", lambda *_, **__: done)
    with pytest.raises(RuntimeError, match="no result"):
        update_bench.run_child({})


def test_the_conditions_are_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    passing(monkeypatch)
    _, found = run(
        monkeypatch, tmp_path / "a.json", "--quick", "--suite", "optimizer", "--network", "spatial"
    )
    printed = capsys.readouterr().out
    host = found["host"]
    assert host["system"] == platform.platform()
    assert host["python"] == platform.python_version()
    for text in ("cpu", "spatial", "quick", host["processor"], host["system"], host["torch"]):
        assert text in printed
    assert found["is_complete"]


def test_a_missing_device_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update_bench, "available_devices", lambda: [CPU])
    code, found = run(monkeypatch, tmp_path / "a.json", "--quick", "--device", "mps")
    assert code == 1
    assert found["failures"] == ["there is no device mps"]
    assert {one["status"] for one in found["suites"].values()} == {"not run"}


def test_a_broken_suite_does_not_stop_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("MPS backend out of memory")

    monkeypatch.setitem(update_bench.SUITES, "attention", broken)
    passing(monkeypatch)
    code, found = run(
        monkeypatch, tmp_path / "a.json", "--quick", "--suite", "attention", "optimizer"
    )
    assert code == 1
    assert found["suites"]["attention"]["status"] == "failed"
    assert "out of memory" in found["suites"]["attention"]["reason"]
    assert found["suites"]["optimizer"]["status"] == "measured"
    assert any("attention" in failure for failure in found["failures"])


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--quick", "--full"],
        ["--quick", "--network", "softmax"],
        ["--full"],  # Which device decides must be said.
        ["--quick", "--json", "/no/such/directory/a.json"],
        ["--quick", "--json", "/"],
        ["--quick", "--justify", "a reason"],
    ],
)
def test_wrong_usage(arguments: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["update_bench.py", *arguments])
    with pytest.raises(SystemExit) as end:
        update_bench.main()
    assert end.value.code == 2


# Comparing two reports


def a_report(time_ms: float = 200.0, noise: float = 0.01, **changes: Any) -> dict[str, Any]:
    """Return what a full report about updates of this duration contains."""
    rounds = [time_ms * factor for factor in (0.999, 1.0, 1.001, 1.0)]
    found: dict[str, Any] = {
        "format": "rinchess-update-bench",
        "version": 1,
        "mode": "full",
        "label": "",
        "network": "free",
        "host": {
            "processor": "Apple M5",
            "device": "mps",
            "torch": "2.16.0",
            "threads": 4,
            "system": "macOS-26.6",
            "python": "3.13.1",
            "is_dirty": False,
            "is_release_build": True,
            "revision": "a",
        },
        "suitability": {"is_suitable": True, "reasons": []},
        "fixture": {"seed": 0, "batches": 300, "rows": 64, "digest": "f", "state_digest": "s"},
        "suites": {
            "updates": {
                "status": "measured",
                "noise": noise,
                "variants": {
                    "baseline": {
                        "status": "measured",
                        "latency_ms": [[one, one] for one in rounds],
                        "throughput_per_s": [1e3 / one for one in rounds],
                    }
                },
            }
        },
    }
    for path, value in changes.items():
        *parts, last = path.split("__")
        place = found
        for part in parts:
            place = place[part]
        place[last] = value
    return found


def test_a_known_change_is_found() -> None:
    found = update_compare.compare(a_report(200), a_report(180, host__revision="b"))
    assert found["throughput_ratio"] == pytest.approx(0.9)
    assert found["latency_ratio"] == pytest.approx(0.9)
    assert found["saved_ms"] == pytest.approx(20)
    assert found["verdict"] == "faster"
    assert update_compare.compare(a_report(200), a_report(220))["verdict"] == "slower"


def test_a_change_within_the_noise_is_inconclusive() -> None:
    assert update_compare.compare(a_report(200), a_report(198))["verdict"] == "inconclusive"
    noisy = a_report(180, noise=0.12)
    assert update_compare.compare(a_report(200), noisy)["verdict"] == "inconclusive"
    assert update_compare.compare(noisy, a_report(200))["noise"] == 0.12


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("mode", "quick"),
        ("network", "spatial"),
        ("version", 2),
        ("host__processor", "Apple M4 Pro (Virtual)"),
        ("host__device", "cpu"),
        ("host__torch", "2.17.0"),
        ("host__threads", 10),
        ("host__system", "macOS-26.7"),
        ("host__python", "3.14.0"),
        ("host__gpu", "NVIDIA L4"),
        ("host__gpu_driver", "580.82.07"),
        ("host__cpu", "Intel(R) Xeon(R) CPU @ 2.20GHz"),
        ("fixture__digest", "other"),
        ("fixture__state_digest", "other"),
    ],
)
def test_different_conditions_are_refused(path: str, value: Any) -> None:
    other = a_report(**{path: value})
    with pytest.raises(bench_report.IncomparableError, match=path.replace("__", ".")):
        update_compare.compare(a_report(), other)


def test_only_other_work_can_be_justified() -> None:
    reason = "the optimizer has another option"
    found = update_compare.compare(
        a_report(), a_report(fixture__state_digest="other"), justification=reason
    )
    assert found["justification"] == reason
    assert found["justified"] == ["fixture.state_digest"]
    assert update_compare.compare(a_report(), a_report())["justification"] is None
    with pytest.raises(bench_report.IncomparableError, match=r"host\.torch"):
        update_compare.compare(a_report(), a_report(host__torch="2.17.0"), justification=reason)


def test_unsuitable_reports_have_no_verdict() -> None:
    quick = a_report(100, mode="quick", suitability__reasons=["a quick run"])
    found = update_compare.compare(a_report(200, mode="quick"), quick)
    assert found["verdict"] is None
    assert found["reasons"] == ["a quick run"]


def test_reports_without_updates_are_refused() -> None:
    for status in ("rejected", "failed", "not run"):
        with pytest.raises(bench_report.IncomparableError, match=status):
            update_compare.compare(a_report(), a_report(suites__updates__status=status))


def test_reports_are_compared_from_the_command_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [tmp_path / name for name in ("a.json", "b.json", "c.json")]
    reports = (
        a_report(200, label="before"),
        a_report(180, label="after", host__is_dirty=True, host__revision="b7"),
        a_report(180, network="spatial"),
    )
    for path, one in zip(paths, reports, strict=True):
        path.write_text(json.dumps(one))

    def compare(*names: Path) -> None:
        monkeypatch.setattr(sys, "argv", ["update_bench.py", "--compare", *map(str, names)])
        update_bench.main()

    compare(paths[0], paths[1])
    printed = capsys.readouterr().out
    assert "0.900" in printed
    assert "faster" in printed
    assert all(one in printed for one in ("before", "after", "b7", "uncommitted"))
    with pytest.raises(SystemExit, match="network"):
        compare(paths[0], paths[2])
