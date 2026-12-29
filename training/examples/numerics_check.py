"""Check how a device computes where the other checks do not look.

1. **Precision.** Products of FP32 matrices and attention are compared with FP64. An NVIDIA GPU
   can compute them with the 10 bits of TF32 without saying so, which this would show whatever
   the settings claim.
2. **Clipping.** Gradients whose norm is far above the limit are given to the CPU and to the
   device. The norm and the steps are compared, with the tolerances of ``learner_check.py``.
3. **Numbers that are not finite.** They must be rejected before anything changes, in the values
   of a network and in gradients.
4. **Repetition.** The same gradients are computed twice. A difference is no failure: an
   accelerator does not promise equal bits, and this shows how far it is from them.

``device_check.py``, ``model_check.py``, ``learner_check.py``, ``replay_check.py``,
``population_check.py``, ``checkpoint_check.py``, and ``evaluation_check.py`` check the rest.
Nothing is trained.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from learner_check import (
    CHANGE_TOLERANCE,
    MOMENT_TOLERANCE,
    example_learner,
    example_transitions,
    gradients,
    relative_error,
    step_results,
)
from rinchess_rl.learning import Learner
from rinchess_rl.learning.state import differences
from rinchess_rl.learning.targets import NonfiniteError
from rinchess_rl.model import ModelInputs
from rinchess_rl.precision import describe_gpu, describe_precision, require_full_precision
from torch import Tensor
from torch.nn import functional

PRODUCT_LIMIT = 1e-5
"""Allowed difference from FP64, relative to the largest number. FP32 stays below 1e-6 here, and
inputs with the 10 bits of TF32 differ by about 3e-4, see the tests."""
NORM_TOLERANCE = 1e-5
"""Allowed relative difference of the norm of all gradients."""
LARGE = 1e3
"""How much larger than usual the gradients are, so that all of them are clipped."""


def example_matrices() -> tuple[Tensor, Tensor]:
    """Return two matrices of FP32 numbers, always the same."""
    generator = torch.Generator().manual_seed(0)
    one, two = (torch.randn(256, 256, generator=generator) for _ in range(2))
    return one, two


def product_errors(device: torch.device) -> dict[str, float]:
    """Compare a product of matrices and attention with a bias on a device with FP64."""
    one, two = example_matrices()
    generator = torch.Generator().manual_seed(1)
    parts = [
        torch.randn(4, 8, queries, width, generator=generator)
        for queries, width in ((64, 32), (64, 32), (64, 32), (64, 64))
    ]

    def attend(query: Tensor, key: Tensor, value: Tensor, bias: Tensor) -> Tensor:
        return functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)

    found = {
        "matrix product": (one.to(device) @ two.to(device), one.double() @ two.double()),
        "attention": (
            attend(*(part.to(device) for part in parts)),
            attend(*(part.double() for part in parts)),
        ),
    }
    return {name: relative_error(a.cpu().double(), b) for name, (a, b) in found.items()}


def check_clipping(device: torch.device) -> dict[str, Any]:
    """Compare steps with gradients that are clipped, and the norm before that."""
    source = example_learner(torch.device("cpu"))
    source.compute_gradients(example_transitions().encode(source.online))  # type: ignore[arg-type]
    large = {name: LARGE * one for name, one in gradients(source).items()}
    norms = []
    for place in (torch.device("cpu"), device):
        learner = example_learner(place)
        norms.append(learner.apply_gradients(large).gradient_norm)
    limit = source.config.gradient_limit
    pairs = zip(
        step_results(device, [large]), step_results(torch.device("cpu"), [large]), strict=True
    )
    online, target, moments = (
        max(relative_error(one[name], two[name]) for name in two) for one, two in pairs
    )
    norm = abs(norms[1] - norms[0]) / norms[0]
    return {
        "norm": norms[0],
        "norm_error": norm,
        "online": online,
        "target": target,
        "moments": moments,
        "is_accepted": norms[0] > 10 * limit
        and norm <= NORM_TOLERANCE
        and max(online, target) <= CHANGE_TOLERANCE
        and moments <= MOMENT_TOLERANCE,
    }


def _is_rejected(learner: Learner[ModelInputs], work: Any) -> bool:
    """Return whether some work raises ``NonfiniteError`` and leaves the learner as it was."""
    before = learner.capture()
    try:
        work()
    except NonfiniteError:
        return not differences(learner.capture(), before)
    return False


def check_rejection(device: torch.device) -> dict[str, bool]:
    """Offer numbers that are not finite to a learner on a device."""
    transitions = example_transitions()
    found = {}
    for name, number in (("infinite", math.inf), ("undefined", math.nan)):
        learner = example_learner(device)
        usual = transitions.encode(learner.online)  # type: ignore[arg-type]
        learner.compute_gradients(usual)
        broken = gradients(learner)
        first = next(iter(broken))
        broken[first].view(-1)[0] = number
        learner._discard()
        found[f"{name} gradient"] = _is_rejected(
            learner, lambda one=learner, two=broken: one.apply_gradients(two)
        )
        with torch.no_grad():
            weight = next(learner.online.parameters())
            weight.view(-1)[:] = number
        found[f"{name} value"] = _is_rejected(
            learner, lambda one=learner, two=usual: one.update(two)
        )
    return found


def repetition(device: torch.device) -> dict[str, Any]:
    """Compute the same gradients twice, and return how much they differ."""
    transitions, results = example_transitions(), []
    for _ in range(2):
        learner = example_learner(device)
        learner.compute_gradients(transitions.encode(learner.online))  # type: ignore[arg-type]
        results.append(gradients(learner))
    one, two = results
    return {
        "is_equal": all(torch.equal(one[name], two[name]) for name in one),
        "largest_difference": max(relative_error(one[name], two[name]) for name in one),
    }


def check(device: torch.device) -> dict[str, Any]:
    """Check everything on a device, print it, and return it."""
    require_full_precision(device)
    products = product_errors(device)
    is_precise = all(error <= PRODUCT_LIMIT for error in products.values())
    print(
        f"{device}: difference from FP64: "
        + ", ".join(f"{name} {error:.1e}" for name, error in products.items())
        + ("" if is_precise else ": WRONG, this is not FP32")
    )
    clipping = check_clipping(device)
    print(
        f"{device}: clipped steps, norm {clipping['norm']:,.0f}: differences: norm "
        f"{clipping['norm_error']:.1e}, online {clipping['online']:.1e}, target "
        f"{clipping['target']:.1e}, moments {clipping['moments']:.1e}"
        f"{'' if clipping['is_accepted'] else ': WRONG'}"
    )
    rejected = check_rejection(device)
    wrong = [name for name, is_right in rejected.items() if not is_right]
    verdict = f"ACCEPTED: {wrong}" if wrong else "rejected"
    print(f"{device}: numbers that are not finite: {verdict}")
    again = repetition(device)
    print(
        f"{device}: the same gradients twice: "
        + ("equal in every bit" if again["is_equal"] else f"{again['largest_difference']:.1e}")
        + " (never a failure)"
    )
    return {
        "precision": describe_precision(device),
        "gpu": describe_gpu(device),
        "products": products,
        "clipping": clipping,
        "rejected": rejected,
        "repetition": again,
        "is_usable": is_precise and clipping["is_accepted"] and not wrong,
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--require", help="fail unless this device exists, such as cuda")
    parser.add_argument("--json", type=Path, help="also write a summary to this file")
    options = parser.parse_args()
    devices = device_check.available_devices()
    kinds = [device.type for device in devices]
    print(f"PyTorch {torch.__version__}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    found = {device.type: check(device) for device in devices}
    for kind in sorted({"mps", "cuda"} - set(kinds)):
        print(f"{kind}: untested, not available")
    if options.json:
        options.json.write_text(json.dumps(found, indent=2) + "\n")
    if not all(one["is_usable"] for one in found.values()):
        raise SystemExit("a device does not compute as it should; do not train there")


if __name__ == "__main__":
    main()
