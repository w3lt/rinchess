"""Updates on every device that exists here: gradients and steps, each on their own."""

import math
import sys
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
import learner_check  # noqa: E402
from learner_check import StepDifference  # noqa: E402
from model_check import Difference  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

CPU = torch.device("cpu")
GOOD, BAD = Difference(0.0, 0.0, 0.0), Difference(1.0, 1.0, 9.0)
GOOD_STEP, BAD_STEP = StepDifference(0.0, 0.0, 0.0), StepDifference(0.0, 0.0, 1.0)


def test_the_example_contains_every_kind_of_transition() -> None:
    found = learner_check.example_transitions()
    assert len(found.action) == 64
    assert {1.0, 0.0} == set(found.reward[found.terminated].tolist())
    assert found.truncated.sum() > 10
    assert (~found.terminated & ~found.truncated).sum() > 10
    assert set(found.side.tolist()) == {0, 1}


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_agree_with_the_cpu(device: str) -> None:
    target = torch.device(device)
    found = learner_check.compare_gradients(target)
    if not found.is_accepted and device_check.is_known_defect(
        device, 2, device_check.linear_errors(target, 2)
    ):
        separate = learner_check.compare_gradients(target, is_separate=True)
        assert separate.is_accepted, separate
        pytest.xfail("nn.Linear ignores its bias on this virtual GPU, all else is correct")
    assert found.is_accepted, found


@pytest.mark.parametrize("device", DEVICES)
def test_steps_with_equal_gradients_agree_with_the_cpu(device: str) -> None:
    # No network is evaluated, so the known defect of nn.Linear is no excuse.
    found = learner_check.compare_steps(torch.device(device))
    assert found.is_accepted, found


@pytest.mark.parametrize("name", ["first_rate", "polyak", "weight_decay", "betas", "epsilon"])
def test_another_arithmetic_of_steps_is_found(name: str) -> None:
    changes: dict[str, Any] = {
        "first_rate": 3.1e-5,
        "polyak": 0.0052,
        "weight_decay": 1.0,
        "betas": (0.9, 0.99),
        "epsilon": 1e-3,
    }
    assert not learner_check.compare_steps(CPU, **{name: changes[name]}).is_accepted


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_infinite_numbers_are_never_accepted(value: float) -> None:
    good, bad = torch.ones(3), torch.tensor([1.0, value, 1.0])
    for pair in [(good, bad), (bad, good), (bad, bad)]:
        assert learner_check.relative_error(*pair) == math.inf
    assert not StepDifference(math.inf, 0.0, 0.0).is_accepted


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str, **replaced: Any) -> None:
    monkeypatch.setattr(sys, "argv", ["learner_check.py", "--updates", "1", *arguments])
    monkeypatch.setattr(learner_check, "available_devices", lambda: [CPU])
    defaults = {"compare_gradients": lambda *_, **__: GOOD, "compare_steps": lambda _: GOOD_STEP}
    for name, function in (defaults | replaced).items():
        monkeypatch.setattr(learner_check, name, function)
    learner_check.main()


def test_the_program_reports_and_fails_correctly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(monkeypatch)
    text = capsys.readouterr().out
    assert "tic-tac-toe" in text
    assert "checkmate" in text
    assert "White" in text
    with pytest.raises(SystemExit, match="no device mps"):
        run(monkeypatch, "--require", "mps")
    for wrong in (
        {"compare_gradients": lambda *_, **__: BAD},
        {"compare_steps": lambda _: BAD_STEP},
        {"ignores_bias": lambda _: True},
    ):
        with pytest.raises(SystemExit, match="do not train"):
            run(monkeypatch, **wrong)
