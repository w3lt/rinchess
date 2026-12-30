"""Check that a device supports everything the next phase needs.

Runs one update of a tiny, disposable network on real observations: embeddings,
attention with an additive bias for each pair of squares, scores for candidate actions,
a masked maximum, a Huber loss, gradients, and one optimizer step. It is no proposal for
a model and is not trained.
"""

import argparse
import copy
import math
import os
import subprocess
import sys

# Unsupported operations must fail instead of moving to the CPU silently. PyTorch reads
# this when it is imported.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

from dataclasses import dataclass

import numpy as np
import torch
from rinchess_rl import Ablation, Observation, Start, VectorChessEnv, pair_features
from rinchess_rl.precision import use_full_precision
from rinchess_rl.tensors import model_inputs, pair_channels, share
from torch import Tensor, nn
from torch.nn import functional

use_full_precision()  # For every program that asks this one which devices there are.

WIDTH = 16
HEADS = 2
CHANNELS = 18

LOSS_TOLERANCE = 1e-5
"""Allowed difference of the loss between two devices, relative and absolute."""
LAYER_TOLERANCE = 1e-4
"""Allowed difference of the output and the gradients of a single layer, see ``largest_error``."""
GRADIENT_TOLERANCE = 1e-3
"""Allowed difference of a gradient, relative to its largest element."""
LINEAR_BATCHES = (1, 2, 3, 64, 256)
"""How many rows ``nn.Linear`` is checked with."""


def largest_error(found: Tensor, expected: Tensor, unit: float = 1.0) -> float:
    """Return the largest difference, relative to the largest expected number.

    Expected numbers below ``unit`` count as ``unit``. The result is infinite if any
    number on either side is not finite, so it never passes a comparison.
    """
    if not (torch.isfinite(found).all() and torch.isfinite(expected).all()):
        return math.inf
    return (found - expected).abs().max().item() / max(unit, expected.abs().max().item())


class Linear(nn.Linear):
    """A linear layer that adds its bias in a separate operation.

    With PyTorch 2.16.0 on the virtual GPU of a macOS guest, ``nn.Linear`` ignores its
    bias without an error. ``linear_errors`` looks for that. This layer lets all other
    operations be compared there too. It is only for this program: a model must use
    ``nn.Linear`` and not be trained where that is wrong.
    """

    def forward(self, input: Tensor) -> Tensor:
        """Return ``input @ weight.T + bias``."""
        return functional.linear(input, self.weight) + self.bias


@dataclass(frozen=True)
class LinearErrors:
    """The errors of ``nn.Linear``, see ``largest_error``."""

    output: float
    output_without_bias: float
    """The error of the output if the layer had no bias."""
    input_gradient: float
    weight_gradient: float
    bias_gradient: float

    def __str__(self) -> str:
        return ", ".join(f"{name} {error:.1e}" for name, error in vars(self).items())

    @property
    def _has_exact_gradients(self) -> bool:
        gradients = (self.input_gradient, self.weight_gradient, self.bias_gradient)
        return all(error <= LAYER_TOLERANCE for error in gradients)

    @property
    def is_exact(self) -> bool:
        """Whether the output and all gradients are within the tolerance."""
        return self.output <= LAYER_TOLERANCE and self._has_exact_gradients

    @property
    def is_only_the_bias_missing(self) -> bool:
        """Whether the output lacks exactly the bias and all gradients are correct."""
        is_missing = self.output_without_bias <= LAYER_TOLERANCE < self.output
        return is_missing and self._has_exact_gradients


def example_layer() -> nn.Linear:
    """Return a layer of PyTorch itself, always with the same parameters."""
    torch.manual_seed(0)
    return nn.Linear(11, 16)


def linear_results(layer: nn.Linear, batch: int, device: torch.device) -> dict[str, Tensor]:
    """Return the output and all gradients of a layer for a random batch.

    The gradient of the output is given, so a wrong output does not make the other
    gradients wrong.
    """
    generator = torch.Generator().manual_seed(batch)
    input = torch.randn(batch, layer.in_features, generator=generator)
    gradient = torch.randn(batch, layer.out_features, generator=generator)
    layer = copy.deepcopy(layer).to(device)
    input = input.to(device).requires_grad_()
    output = layer(input)
    output.backward(gradient.to(device))
    results = {
        "output": output.detach(),
        "input_gradient": input.grad,
        "weight_gradient": layer.weight.grad,
        "bias_gradient": layer.bias.grad,
    }
    return {name: tensor.cpu() for name, tensor in results.items() if tensor is not None}


def compare_linear(
    found: dict[str, Tensor], expected: dict[str, Tensor], bias: Tensor
) -> LinearErrors:
    """Compare two results of ``linear_results`` for a layer with this bias."""
    errors = {name: largest_error(found[name], expected[name]) for name in expected}
    without_bias = largest_error(found["output"], expected["output"] - bias.detach())
    return LinearErrors(output_without_bias=without_bias, **errors)


def linear_errors(device: torch.device, batch: int) -> LinearErrors:
    """Compare ``nn.Linear`` on a device with the CPU, forward and backward."""
    layer = example_layer()
    expected = linear_results(layer, batch, torch.device("cpu"))
    return compare_linear(linear_results(layer, batch, device), expected, layer.bias)


def is_known_defect(kind: str, batch: int, errors: LinearErrors) -> bool:
    """Return whether these errors are the defect of virtual Macs and nothing else.

    There, ``nn.Linear`` ignores its bias for batches larger than 1. Its gradients are
    correct. Any other error, device, or batch is something new.
    """
    return kind == "mps" and batch > 1 and errors.is_only_the_bias_missing and is_virtual_mac()


def is_virtual_mac() -> bool:
    """Return whether this is a macOS guest in a virtual machine."""
    if sys.platform != "darwin":
        return False
    command = ["/usr/sbin/sysctl", "-n", "kern.hv_vmm_present"]
    found = subprocess.run(command, capture_output=True, text=True, check=False)
    return found.stdout.strip() == "1"


class Probe(nn.Module):
    """One attention layer and a head that scores candidate actions."""

    def __init__(self) -> None:
        """Create all tables."""
        super().__init__()
        self.piece = nn.Embedding(13, WIDTH)
        self.square = nn.Embedding(65, WIDTH)  # 64 stands for no square.
        self.context = Linear(11, WIDTH)
        # Without a constant: it would add the same to all scores of a square, which the
        # softmax removes, so its gradient would be 0 but for rounding.
        self.bias = nn.Linear(CHANNELS, HEADS, bias=False)
        self.query = Linear(WIDTH, 3 * WIDTH)
        self.promotion = nn.Embedding(5, WIDTH)
        self.kind = nn.Embedding(4, WIDTH)
        self.rule = nn.Embedding(3, WIDTH)
        self.score = Linear(WIDTH, 1)

    def forward(self, inputs: dict[str, Tensor], pairs: Tensor) -> Tensor:
        """Return a score for every action, including padding."""
        batch = len(pairs)
        squares = torch.arange(64, device=pairs.device)
        tokens = self.piece(inputs["pieces"]) + self.square(squares)
        tokens = tokens + self.context(inputs["context"].float() / 100)[:, None]
        # The bias is added to the scores of attention and hides nothing.
        bias = self.bias(pairs.permute(0, 2, 3, 1) / 7).permute(0, 3, 1, 2)
        query, key, value = (
            part.view(batch, 64, HEADS, -1).transpose(1, 2)
            for part in self.query(tokens).chunk(3, dim=-1)
        )
        mixed = functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        tokens = tokens + mixed.transpose(1, 2).reshape(batch, 64, WIDTH)
        # A last token for actions without squares.
        tokens = torch.cat([tokens, tokens.mean(dim=1, keepdim=True)], dim=1)

        def gather(name: str) -> Tensor:
            index = inputs[name][:, :, None].expand(-1, -1, WIDTH)
            return tokens.gather(1, index)

        actions = gather("from_square") + gather("to_square")
        actions = actions + self.promotion(inputs["promotion"])
        actions = actions + self.kind(inputs["action_kind"]) + self.rule(inputs["claim_rule"])
        scores: Tensor = self.score(torch.tanh(actions))
        return scores[:, :, 0]


@dataclass
class Batch:
    """Transitions as NumPy arrays."""

    before: Observation
    after: Observation
    action: np.ndarray
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray


def example_batch(slots: int = 64, seed: int = 0) -> Batch:
    """Return transitions that contain terminal, truncated, and ordinary ones."""
    env = VectorChessEnv(slots, draw_policy="explicit", max_plies=60, history=4)
    observation = env.reset()
    for step in range(59):
        result = env.step(env.random_actions(seed), observation.generation)
        observation = result.observation
        done = np.flatnonzero(result.done)
        if step == 20:
            # These are not cut off at the same time as the others.
            done = np.union1d(done, np.arange(2, slots, 2))
        if len(done):
            observation = env.reset(slots=done)
    # Games that end with the next move, by mate and by claim.

    knights = "g1f3 g8f6 f3g1 f6g8"
    starts = [Start(moves="f2f3 e7e5 g2g4"), Start(moves=f"{knights} {knights}")]
    observation = env.reset(starts, [0, 1])
    actions = env.random_actions(seed)
    actions[0] = env.action_names(0).index("d8h4")
    actions[1] = env.action_names(1).index("claim:threefold-repetition")
    result = env.step(actions, observation.generation)
    batch = Batch(
        observation, result.observation, actions, result.reward, result.terminated, result.truncated
    )
    assert batch.terminated.any()
    assert batch.truncated.any()
    assert (~result.done).any()
    return batch


def update(probe: Probe, batch: Batch, device: torch.device) -> tuple[Tensor, dict[str, Tensor]]:
    """Perform one update on a device and return the loss and all gradients."""
    probe = probe.to(device)
    optimizer = torch.optim.SGD(probe.parameters(), lr=0.01)

    def scores(observation: Observation) -> tuple[Tensor, Tensor]:
        inputs = model_inputs(observation, device)
        features = pair_features(observation.pieces, Ablation.FULL)
        pairs, _ = pair_channels(features, observation.pieces, device)
        return probe(inputs, pairs), inputs["legal_mask"]

    values, _ = scores(batch.before)
    action = share(batch.action).to(device)
    chosen = values.gather(1, action[:, None])[:, 0]

    # The opponent moves next, so the best value there counts against the actor. A
    # terminal state has no actions, so its row must be removed before the maximum. A
    # truncated state stays.
    target = share(batch.reward).to(device).clone()
    alive = share(~batch.terminated).to(device)
    with torch.no_grad():
        following, mask = scores(batch.after)
        following, mask = following[alive], mask[alive]
        assert bool(mask.any(dim=1).all()), "every remaining state has an action"
        best = following.masked_fill(~mask, -torch.inf).argmax(dim=1)
        target[alive] -= 0.99 * following.gather(1, best[:, None])[:, 0]

    loss = functional.huber_loss(chosen, target)
    optimizer.zero_grad()
    loss.backward()  # type: ignore[no-untyped-call]
    gradients = {}
    for name, parameter in probe.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.device.type == device.type, name
        assert bool(torch.isfinite(parameter.grad).all()), f"{name} has infinite gradients"
        gradients[name] = parameter.grad.detach().cpu().clone()
    old = [parameter.detach().clone() for parameter in probe.parameters()]
    optimizer.step()
    changed = (bool((a != b).any()) for a, b in zip(old, probe.parameters(), strict=True))
    assert any(changed), "the optimizer changed nothing"
    return loss.detach().cpu(), gradients


def available_devices() -> list[torch.device]:
    """Return the CPU and all kinds of accelerators that exist here."""
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def compare(device: torch.device, seed: int = 0) -> tuple[float, float]:
    """Compare an update with the CPU.

    Returns the difference of the losses and the largest relative difference of a
    gradient, both infinite if a number is not finite.
    """
    torch.manual_seed(seed)
    probe = Probe()
    batch = example_batch(seed=seed)
    loss, gradients = update(copy.deepcopy(probe), batch, torch.device("cpu"))
    other_loss, other_gradients = update(copy.deepcopy(probe), batch, device)
    errors = [largest_error(other_gradients[name], gradients[name], 1e-8) for name in gradients]
    return largest_error(other_loss, loss), max(errors)


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    options = parser.parse_args()
    devices = available_devices()
    kinds = [device.type for device in devices]
    print(f"PyTorch {torch.__version__}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    failed = False
    for device in devices:
        try:
            loss, gradient = compare(device)
        except NotImplementedError as error:
            raise SystemExit(f"{device}: unsupported operation: {error}") from error
        is_equal = loss <= LOSS_TOLERANCE and gradient <= GRADIENT_TOLERANCE
        print(
            f"{device}: all operations ran there; difference from the CPU: loss {loss:.1e}, "
            f"gradients {gradient:.1e} ({'within' if is_equal else 'OUTSIDE'} the tolerances)"
        )
        is_wrong = not is_equal
        for batch in LINEAR_BATCHES:
            errors = linear_errors(device, batch)
            if not errors.is_exact:
                problem = "ignores its bias" if errors.is_only_the_bias_missing else "is wrong"
                print(f"{device}: DEFECT: nn.Linear {problem} for {batch} rows: {errors}")
                is_wrong = True
        if is_wrong:
            print(f"{device}: do not train here")
            failed = True
    for kind in {"mps", "cuda"} - set(kinds):
        print(f"{kind}: untested, not available")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
