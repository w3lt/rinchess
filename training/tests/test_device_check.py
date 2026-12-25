"""The device check fails on every wrong number. Needs no accelerator."""

import math
import sys
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
from device_check import LinearErrors  # noqa: E402
from torch import Tensor, device  # noqa: E402

CPU = torch.device("cpu")
BAD = [math.nan, math.inf, 1.0]
EXACT = LinearErrors(0.0, 1.0, 0.0, 0.0, 0.0)
NO_BIAS = LinearErrors(1.0, 0.0, 0.0, 0.0, 0.0)
"""What the known defect looks like."""


def run_program(
    monkeypatch: pytest.MonkeyPatch, loss: float = 0.0, gradient: float = 0.0, layer: float = 0.0
) -> None:
    """Run the program as if these errors had been measured on the only device."""
    monkeypatch.setattr(sys, "argv", ["device_check.py"])
    monkeypatch.setattr(device_check, "available_devices", lambda: [CPU])
    monkeypatch.setattr(device_check, "compare", lambda _: (loss, gradient))
    errors = replace(EXACT, output=layer)
    monkeypatch.setattr(device_check, "linear_errors", lambda *_: errors)
    device_check.main()


def test_the_program_accepts_errors_up_to_the_tolerances(monkeypatch: pytest.MonkeyPatch) -> None:
    run_program(monkeypatch)
    run_program(
        monkeypatch,
        device_check.LOSS_TOLERANCE,
        device_check.GRADIENT_TOLERANCE,
        device_check.LAYER_TOLERANCE,
    )


@pytest.mark.parametrize("error", BAD)
@pytest.mark.parametrize("check", ["loss", "gradient", "layer"])
def test_the_program_fails_on_any_other_error(
    monkeypatch: pytest.MonkeyPatch, check: str, error: float
) -> None:
    with pytest.raises(SystemExit) as caught:
        run_program(monkeypatch, **{check: error})
    assert caught.value.code == 1


@pytest.mark.parametrize("value", BAD)
@pytest.mark.parametrize("wrong", ["loss", "first", "last"])
@pytest.mark.parametrize("is_reference", [False, True])
def test_a_comparison_never_loses_an_error(
    monkeypatch: pytest.MonkeyPatch, wrong: str, value: float, is_reference: bool
) -> None:
    results = []
    for tampered in (is_reference, not is_reference):
        numbers = {"loss": 0.5, "first": 0.5, "last": 0.5}
        if tampered:
            numbers[wrong] = value
        gradients = {name: torch.tensor([0.5, numbers[name]]) for name in ("first", "last")}
        results.append((torch.tensor(numbers["loss"]), gradients))

    def update(*_: object) -> tuple[Tensor, dict[str, Tensor]]:
        return results.pop(0)

    monkeypatch.setattr(device_check, "update", update)
    loss, gradient = device_check.compare(CPU)
    if wrong == "loss":
        assert not loss <= device_check.LOSS_TOLERANCE
    else:
        assert not gradient <= device_check.GRADIENT_TOLERANCE


GRADIENTS = ["input_gradient", "weight_gradient", "bias_gradient"]


@pytest.mark.parametrize("batch", device_check.LINEAR_BATCHES)
def test_errors_of_a_layer_are_found_where_they_are(batch: int) -> None:
    layer = device_check.example_layer()
    expected = device_check.linear_results(layer, batch, CPU)
    assert device_check.compare_linear(expected, expected, layer.bias).is_exact
    for name, tensor in expected.items():
        for value in BAD:
            wrong = tensor.clone()
            wrong[-1] += value
            errors = device_check.compare_linear({**expected, name: wrong}, expected, layer.bias)
            assert not getattr(errors, name) <= device_check.LAYER_TOLERANCE
            assert not errors.is_exact
            assert not errors.is_only_the_bias_missing


@pytest.mark.parametrize("batch", device_check.LINEAR_BATCHES)
def test_a_missing_bias_is_recognized(batch: int) -> None:
    layer = device_check.example_layer()
    expected = device_check.linear_results(layer, batch, CPU)
    bias = layer.bias.detach()
    for factor, is_known in [(1.0, True), (0.5, False), (2.0, False), (-1.0, False)]:
        found = {**expected, "output": expected["output"] - factor * bias}
        errors = device_check.compare_linear(found, expected, bias)
        assert not errors.is_exact
        assert errors.is_only_the_bias_missing == is_known


@pytest.mark.parametrize("error", BAD)
@pytest.mark.parametrize("name", ["output_without_bias", *GRADIENTS])
def test_a_missing_bias_excuses_nothing_else(name: str, error: float) -> None:
    assert NO_BIAS.is_only_the_bias_missing
    assert not replace(NO_BIAS, **{name: error}).is_only_the_bias_missing


def test_only_virtual_macs_are_expected_to_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_check, "is_virtual_mac", lambda: True)
    assert device_check.is_known_defect("mps", 2, NO_BIAS)
    assert not device_check.is_known_defect("mps", 1, NO_BIAS)
    assert not device_check.is_known_defect("cpu", 2, NO_BIAS)
    assert not device_check.is_known_defect("cuda", 2, NO_BIAS)
    assert not device_check.is_known_defect("mps", 2, replace(NO_BIAS, weight_gradient=1.0))
    monkeypatch.setattr(device_check, "is_virtual_mac", lambda: False)
    assert not device_check.is_known_defect("mps", 2, NO_BIAS)


@pytest.mark.parametrize("name", GRADIENTS)
@pytest.mark.parametrize("wrong_batch", [1, 256])
def test_the_program_checks_gradients_and_all_batches(
    monkeypatch: pytest.MonkeyPatch, name: str, wrong_batch: int
) -> None:
    def errors(_: object, batch: int) -> LinearErrors:
        return replace(EXACT, **{name: math.nan}) if batch == wrong_batch else EXACT

    monkeypatch.setattr(sys, "argv", ["device_check.py"])
    monkeypatch.setattr(device_check, "available_devices", lambda: [CPU])
    monkeypatch.setattr(device_check, "compare", lambda _: (0.0, 0.0))
    monkeypatch.setattr(device_check, "linear_errors", errors)
    with pytest.raises(SystemExit) as caught:
        device_check.main()
    assert caught.value.code == 1


def test_the_known_defect_still_fails_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(device_check, "is_virtual_mac", lambda: True)
    with pytest.raises(SystemExit) as caught:
        run_program(monkeypatch, layer=1.0)
    assert caught.value.code == 1


def test_a_defective_device_does_not_accuse_others(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    devices = [torch.device("mps"), torch.device("cuda")]

    def errors(checked: device, _: int) -> LinearErrors:
        return NO_BIAS if checked.type == "mps" else EXACT

    monkeypatch.setattr(sys, "argv", ["device_check.py"])
    monkeypatch.setattr(device_check, "available_devices", lambda: devices)
    monkeypatch.setattr(device_check, "compare", lambda _: (0.0, 0.0))
    monkeypatch.setattr(device_check, "linear_errors", errors)
    with pytest.raises(SystemExit) as caught:
        device_check.main()
    assert caught.value.code == 1
    output = capsys.readouterr().out
    assert "mps: do not train here" in output
    assert "cuda: do not train here" not in output
