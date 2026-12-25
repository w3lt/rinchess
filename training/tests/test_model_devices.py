"""The networks on every device that exists here."""

import math
import sys
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
import model_check  # noqa: E402
from model_check import CONFIGS, Difference  # noqa: E402
from rinchess_rl.model import prepare  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here"),
    ),
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA here")
    ),
]
GOOD = Difference(0.0, 0.0, 0.0)
BAD = Difference(1.0, 1.0, 9.0)


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("device", DEVICES)
def test_a_device_agrees_with_the_cpu(device: str, name: str) -> None:
    target = torch.device(device)
    found = model_check.compare(CONFIGS[name], target)
    if not found.is_accepted and device_check.is_known_defect(
        device, 2, device_check.linear_errors(target, 2)
    ):
        # Everything but the bias of nn.Linear must still be right.
        assert model_check.compare(CONFIGS[name], target, is_separate=True).is_accepted
        pytest.xfail("nn.Linear ignores its bias on this virtual GPU, all else is correct")
    assert found.is_accepted, found


def test_a_missing_bias_is_found() -> None:
    # On the CPU, imitate the defect. A new network, whose biases are 0, would hide it.
    config = CONFIGS["tiny"]
    model = model_check.example_model(config)
    assert all(p.any() for name, p in model.named_parameters() if name.endswith("bias"))
    inputs = prepare(model_check.example_observation(), config, perspective="actor")
    expected, _ = model_check.results(model, inputs, torch.device("cpu"))
    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    found, _ = model_check.results(model, inputs, torch.device("cpu"))
    assert model_check.difference(found, expected)[1] > 1


def test_layers_with_separate_biases_are_equal() -> None:
    assert model_check.compare(CONFIGS["tiny"], torch.device("cpu"), is_separate=True).is_accepted


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_infinite_numbers_are_never_accepted(value: float) -> None:
    good, bad = torch.zeros(3), torch.tensor([0.0, value, 0.0])
    for pair in [(good, bad), (bad, good), (bad, bad)]:
        assert model_check.difference(*pair) == (math.inf, math.inf)


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str, **replaced: Any) -> None:
    monkeypatch.setattr(sys, "argv", ["model_check.py", *arguments])
    monkeypatch.setattr(device_check, "available_devices", lambda: [torch.device("cpu")])
    for name, function in replaced.items():
        monkeypatch.setattr(model_check, name, function)
    model_check.main()


def test_the_program_fails_without_the_required_device(monkeypatch: pytest.MonkeyPatch) -> None:
    run(monkeypatch, "--require", "cpu", compare=lambda *_: GOOD)
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, "--require", "mps", compare=lambda *_: GOOD)


def test_the_program_fails_on_a_difference_or_a_defect(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit, match="do not train"):
        run(monkeypatch, compare=lambda *_: BAD)
    # The defect alone is enough, even if the networks happen to agree.
    with pytest.raises(SystemExit, match="do not train"):
        run(monkeypatch, compare=lambda *_, **__: GOOD, ignores_bias=lambda _: True)
