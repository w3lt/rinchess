"""The device check fails on every wrong number. Needs no accelerator."""

import math
import sys

import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
from torch import Tensor  # noqa: E402

CPU = torch.device("cpu")
BAD = [math.nan, math.inf, 1.0]


def run_program(
    monkeypatch: pytest.MonkeyPatch, loss: float = 0.0, gradient: float = 0.0, layer: float = 0.0
) -> None:
    """Run the program as if these errors had been measured on the only device."""
    monkeypatch.setattr(sys, "argv", ["device_check.py"])
    monkeypatch.setattr(device_check, "available_devices", lambda: [CPU])
    monkeypatch.setattr(device_check, "compare", lambda _: (loss, gradient))
    monkeypatch.setattr(device_check, "bias_defect", lambda _: layer)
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
