"""The networks on every device that exists here."""

import math
import sys
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
import model_check  # noqa: E402
from model_cases import SQUARE  # noqa: E402
from model_check import CONFIGS, PATHS, Difference  # noqa: E402
from rinchess_rl import Ablation, Observation, VectorChessEnv  # noqa: E402
from rinchess_rl.model import ModelConfig, prepare, preset  # noqa: E402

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
GOOD = dict.fromkeys(PATHS, Difference(0.0, 0.0, 0.0))
BAD = GOOD | {PATHS[1]: Difference(1.0, 1.0, 9.0)}


def relational(relations: Ablation) -> ModelConfig:
    """Return a network of pieces with these explicit features."""
    has_geometry = relations not in (Ablation.TOKENS, Ablation.ATTACKS)
    is_explicit = relations != Ablation.TOKENS
    return preset("tiny", relations=relations, geometry_mlp=has_geometry, explicit_bias=is_explicit)


def squares(relations: Ablation) -> ModelConfig:
    """Return a network without pieces with these explicit features."""
    return relational(relations).replace(**SQUARE)


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("device", DEVICES)
def test_a_device_agrees_with_the_cpu(device: str, name: str) -> None:
    target = torch.device(device)
    found = model_check.compare(CONFIGS[name], target)
    assert tuple(found) == PATHS
    is_accepted = all(path.is_accepted for path in found.values())
    if not is_accepted and device_check.is_known_defect(
        device, 2, device_check.linear_errors(target, 2)
    ):
        # Everything but the bias of nn.Linear must still be right.
        separate = model_check.compare(CONFIGS[name], target, is_separate=True)
        assert all(path.is_accepted for path in separate.values()), separate
        pytest.xfail("nn.Linear ignores its bias on this virtual GPU, all else is correct")
    assert is_accepted, found


INPUT_CONFIGS = {
    **{f"pieces, {relations}": relational(relations) for relations in Ablation},
    **{f"squares, {relations}": squares(relations) for relations in Ablation},
    "pieces, H = 1": preset("tiny", history=1),
}


@pytest.mark.parametrize("name", INPUT_CONFIGS)
@pytest.mark.parametrize("device", DEVICES)
def test_inputs_prepared_on_a_device_are_those_of_the_cpu(device: str, name: str) -> None:
    # No layer runs here, so the known defect of nn.Linear is no excuse.
    config = INPUT_CONFIGS[name]
    observation = model_check.example_observation()
    if config.history == 1:
        env = VectorChessEnv(3, history=1)
        observation = env.reset()
    target = torch.device(device)
    expected = prepare(observation, config, perspective="actor")
    found = prepare(observation, config, target, perspective="actor")
    assert not model_check.input_errors(found, expected, target)


def broken(name: str) -> Any:
    """Return a ``prepare`` that is wrong in one tensor, but only if a device is given."""

    def wrong(observation: Observation, config: ModelConfig, *device: Any, **options: Any) -> Any:
        inputs = prepare(observation, config, *device, **options)
        if not device:
            return inputs
        tensor = getattr(inputs, name).clone()
        if name == "legal_mask":
            tensor[0, 0] = False
        elif name == "piece_mask":
            tensor[0, 5] = False
        elif name == "piece_slot":
            tensor[0, :2] = tensor[0, :2].flip(0)
        elif name == "from_square":
            tensor[0, 0] ^= 1
        else:
            tensor[0] = tensor[0].roll(1, 0)
        return replace(inputs, **{name: tensor})

    return wrong


@pytest.mark.parametrize(
    "name",
    [
        "pieces",
        "from_square",
        "legal_mask",
        "piece_square",
        "piece_mask",
        "piece_slot",
        "piece_to_square",
        "piece_to_piece",
    ],
)
def test_wrong_inputs_of_a_device_are_found(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_check, "prepare", broken(name))
    cpu = torch.device("cpu")
    errors = model_check.compare_inputs(CONFIGS["tiny"], cpu)
    assert len(errors) == 1
    assert errors[0].startswith(f"{name} differs")
    # The networks see it too, and only on the path that is wrong.
    moved, direct = model_check.compare(CONFIGS["tiny"], cpu).values()
    assert moved.is_accepted
    assert not direct.is_accepted


def test_other_types_shapes_and_missing_inputs_are_errors() -> None:
    cpu = torch.device("cpu")
    expected = prepare(model_check.example_observation(), CONFIGS["tiny"], perspective="actor")
    assert expected.piece_to_piece is not None
    for name, tensor in {
        "piece_square": expected.piece_square.int(),
        "piece_mask": expected.piece_mask[:, :-1],
        "piece_to_square": None,
        "piece_to_piece": expected.piece_to_piece * torch.nan,
    }.items():
        found = replace(expected, **{name: tensor})
        errors = model_check.input_errors(found, expected, cpu)
        assert len(errors) == 1
        assert errors[0].startswith(name)
    assert model_check.input_errors(expected, expected, torch.device("mps"))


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
    found = model_check.compare(CONFIGS["tiny"], torch.device("cpu"), is_separate=True)
    assert all(path.is_accepted for path in found.values())


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_infinite_numbers_are_never_accepted(value: float) -> None:
    good, bad = torch.zeros(3), torch.tensor([0.0, value, 0.0])
    for pair in [(good, bad), (bad, good), (bad, bad)]:
        assert model_check.difference(*pair) == (math.inf, math.inf)


def run(monkeypatch: pytest.MonkeyPatch, *arguments: str, **replaced: Any) -> None:
    monkeypatch.setattr(sys, "argv", ["model_check.py", *arguments])
    monkeypatch.setattr(device_check, "available_devices", lambda: [torch.device("cpu")])
    replaced = {"compare_inputs": lambda *_: []} | replaced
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
    with pytest.raises(SystemExit, match="do not train"):
        run(monkeypatch, compare=lambda *_: GOOD, compare_inputs=lambda *_: ["pieces differs"])
    # The defect alone is enough, even if the networks happen to agree.
    with pytest.raises(SystemExit, match="do not train"):
        run(monkeypatch, compare=lambda *_, **__: GOOD, ignores_bias=lambda _: True)
