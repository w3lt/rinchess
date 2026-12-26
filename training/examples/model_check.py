"""Check that a device computes the networks like the CPU.

Compares the values of all actions and all gradients, with equal parameters and inputs, for
the presets and for variants that switch parts off. The biases are not zero, as they are in
a new network: otherwise a device that ignores them would pass.

The inputs reach the device in two ways: prepared on the CPU and then moved, or prepared on
the device, as in training. The tensors of both are compared, and the networks use both.

If the device is known to ignore the bias of ``nn.Linear``, the comparison is repeated with
layers that add it separately, to find out whether anything else is wrong. That does not
make the device usable, so the program fails in any case.
"""

import argparse
import copy
import math
from dataclasses import dataclass, fields
from types import MethodType

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from rinchess_rl import Observation, Start, VectorChessEnv
from rinchess_rl.model import (
    ModelConfig,
    ModelInputs,
    QNetwork,
    ablation,
    build_model,
    prepare,
    preset,
)
from rinchess_rl.model.diagnostics import probe_loss
from torch import Tensor, nn
from torch.nn import functional

ABSOLUTE = 1e-4
RELATIVE = 1e-3
"""A number may differ by ``ABSOLUTE + RELATIVE * abs(expected)``."""

INPUT_TOLERANCE = 1e-6
"""Allowed difference of scaled relations, which are at most 1. All else must be equal."""

PATHS = ("inputs moved", "inputs prepared there")
"""How inputs reach a device."""

CONFIGS: dict[str, ModelConfig] = {
    "tiny": preset("tiny"),
    "small": preset("small"),
    "tiny, squares only": ablation("A0", "squares", "tiny"),
    "tiny, no edges": ablation("A3", "no-edges", "tiny"),
    "tiny, no features": ablation("A2", "tokens", "tiny"),
    "tiny, chunks and checkpoints": preset("tiny", action_chunk=16, checkpoint=True),
    "tiny, pooled edges, standard head": preset("tiny", edge_access="pooled", head="standard"),
}


@dataclass(frozen=True)
class Difference:
    """The largest differences between two devices."""

    values: float
    gradients: float
    worst: float
    """The largest difference as a share of what is allowed. Above 1 is a failure."""

    @property
    def is_accepted(self) -> bool:
        """Whether every number is within the tolerance."""
        return self.worst <= 1

    def __str__(self) -> str:
        return (
            f"largest difference: values {self.values:.1e}, gradients {self.gradients:.1e}, "
            f"{self.worst:.1%} of what is allowed"
        )


def example_observation() -> Observation:
    """Return an opening, special moves, claims, an endgame, a mate, and an empty slot."""
    knights = "g1f3 g8f6 f3g1 f6g8"
    starts = [
        Start(),
        Start(moves="e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
        Start("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
        Start("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"),
        Start("7k/P7/8/8/8/8/8/K7 w - - 0 1"),
        Start(moves=f"{knights} {knights}"),
        Start(moves="f2f3 e7e5 g2g4 d8h4"),
    ]
    env = VectorChessEnv(len(starts) + 1, draw_policy="explicit", history=8)
    env.reset(starts, range(len(starts)), allow_terminal=True)
    return env.observe()


def example_model(config: ModelConfig, seed: int = 0) -> QNetwork:
    """Return a network whose biases are not zero, as after some training."""
    model = build_model(config, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("bias"):
                parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    return model


def separate_biases(model: nn.Module) -> None:
    """Let all linear layers add their bias in an operation of its own."""

    def forward(self: nn.Linear, input: Tensor) -> Tensor:
        return functional.linear(input, self.weight) + self.bias

    for module in model.modules():
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.forward = MethodType(forward, module)  # type: ignore[method-assign]


def results(
    model: QNetwork, inputs: ModelInputs, device: torch.device, is_separate: bool = False
) -> tuple[Tensor, dict[str, Tensor]]:
    """Return the values and all gradients, computed on a device by a copy of the network."""
    model = copy.deepcopy(model)
    if is_separate:
        separate_biases(model)
    model = model.to(device)
    q = model(inputs.to(device))
    loss = probe_loss(q, inputs.legal_mask.to(device))
    loss.backward()  # type: ignore[no-untyped-call]
    gradients = {}
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.device.type == device.type, name
        gradients[name] = parameter.grad.cpu()
    return q.detach().cpu(), gradients


def difference(found: Tensor, expected: Tensor) -> tuple[float, float]:
    """Return the largest difference, absolute and as a share of the allowed one."""
    if not (torch.isfinite(found).all() and torch.isfinite(expected).all()):
        return math.inf, math.inf
    distance = (found - expected).abs()
    allowed = ABSOLUTE + RELATIVE * expected.abs()
    return distance.max().item(), (distance / allowed).max().item()


def input_errors(found: ModelInputs, expected: ModelInputs, device: torch.device) -> list[str]:
    """Describe every tensor on a device that differs from the one that the CPU prepared.

    Codes, numbers of squares and pieces, and masks must be equal, and so must all types and
    shapes. Only relations, which are divided on the device, may differ by rounding.
    """
    errors = []
    for name in (field.name for field in fields(ModelInputs)):
        one, two = getattr(found, name), getattr(expected, name)
        if one is None or two is None:
            if one is not two:
                errors.append(f"{name} exists only in one")
            continue
        if one.device.type != device.type:
            errors.append(f"{name} is on {one.device}")
        if (one.dtype, one.shape) != (two.dtype, two.shape):
            errors.append(f"{name} is {one.dtype} {[*one.shape]}, not {two.dtype} {[*two.shape]}")
            continue
        one, two = one.cpu(), two.cpu()
        if not one.is_floating_point():
            if count := int((one != two).sum()):
                errors.append(f"{name} differs in {count} of {one.numel()} elements")
        elif not (torch.isfinite(one).all() and torch.isfinite(two).all()):
            errors.append(f"{name} is not finite")
        elif (largest := (one - two).abs().max().item()) > INPUT_TOLERANCE:
            errors.append(f"{name} differs by {largest:.1e}")
    return errors


def compare_inputs(config: ModelConfig, device: torch.device) -> list[str]:
    """Prepare the same boards on a device and on the CPU, and describe all differences."""
    observation = example_observation()
    expected = prepare(observation, config, perspective="actor")
    found = prepare(observation, config, device, perspective="actor")
    return input_errors(found, expected, device)


def compare(
    config: ModelConfig, device: torch.device, is_separate: bool = False
) -> dict[str, Difference]:
    """Compare a device with the CPU, for each of ``PATHS``."""
    model = example_model(config)
    observation = example_observation()
    inputs = prepare(observation, config, perspective="actor")
    expected_q, expected = results(model, inputs, torch.device("cpu"))
    paths = (inputs, prepare(observation, config, device, perspective="actor"))
    found = {}
    for path, prepared in zip(PATHS, paths, strict=True):
        q, gradients = results(model, prepared, device, is_separate)
        values = difference(q, expected_q)
        others = [difference(gradients[name], expected[name]) for name in expected]
        found[path] = Difference(
            values=values[0],
            gradients=max(absolute for absolute, _ in others),
            worst=max(share for _, share in [values, *others]),
        )
    return found


def ignores_bias(device: torch.device) -> bool:
    """Return whether the device has the known defect of ``nn.Linear``."""
    return device_check.linear_errors(device, 2).is_only_the_bias_missing


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    options = parser.parse_args()
    devices = device_check.available_devices()
    kinds = [device.type for device in devices]
    print(f"PyTorch {torch.__version__}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    failed = False
    for device in devices:
        has_defect = ignores_bias(device)
        if has_defect:
            print(f"{device}: DEFECT: nn.Linear ignores its bias, see device_check.py")
        for name, config in CONFIGS.items():
            errors = compare_inputs(config, device)
            verdict = f"WRONG: {'; '.join(errors)}" if errors else "those of the CPU"
            print(f"{device}: {name}: inputs prepared there are {verdict}")
            failed |= bool(errors)
            for path, found in compare(config, device).items():
                print(f"{device}: {name}, {path}: {found}{'' if found.is_accepted else ': WRONG'}")
                failed |= not found.is_accepted
            if not has_defect:
                continue
            for path, found in compare(config, device, is_separate=True).items():
                verdict = "nothing else is wrong" if found.is_accepted else "MORE IS WRONG"
                print(f"{device}: {name}, {path}, bias added separately: {found}: {verdict}")
        failed |= has_defect
    for kind in {"mps", "cuda"} - set(kinds):
        print(f"{kind}: untested, not available")
    if failed:
        raise SystemExit("a device does not agree with the CPU; do not train there")


if __name__ == "__main__":
    main()
