"""The benchmark of the networks measures what it says, and reports failures."""

import pytest

torch = pytest.importorskip("torch")

import model_bench  # noqa: E402


@pytest.mark.parametrize("count", [False, True])
def test_a_measurement_is_complete(count: bool) -> None:
    found = model_bench.run("cpu", "tiny", {}, "mixed", 2, 0.01, count=count)
    assert isinstance(found, dict), found
    for name in ("adapter", "inference", "training"):
        assert len(found[name]) >= model_bench.MINIMUM
        assert min(found[name]) > 0
    assert ("operations" in found) == count
    assert len(model_bench.cells(found, 2)) == len(model_bench.TIMES)
    assert model_bench.used(found) >= 0


def test_failures_are_not_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_bench, "FAILURES", [])
    found = model_bench.run("cpu", "tiny", {"blocks": 0}, "opening", 1, 0.01)
    assert isinstance(found, str)
    assert "positive" in found
    assert len(model_bench.FAILURES) == 1
