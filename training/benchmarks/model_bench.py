"""Measure the networks: preparing a batch, evaluating it, and computing gradients.

Prints Markdown tables. Times are medians after a warm-up, with the quartiles in brackets,
and the device is synchronized before and after each measurement. Every row runs in its own
process, one after the other, so that its memory is its own. Nothing is trained.

``--memory-limit`` keeps the machine responsive: a larger batch is skipped if the last one
suggests that it would need more.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import numpy as np
import torch
from bench import mixed, resident, show, table
from rinchess_rl import Observation, Start, VectorChessEnv, _native
from rinchess_rl.model import (
    ModelInputs,
    QNetwork,
    all_ablations,
    build_model,
    parameter_count,
    prepare,
    preset,
)
from rinchess_rl.model.diagnostics import probe_loss
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

SIZES = (1, 8, 32, 64, 128, 256)
SEED = 0
WARMUP = 3
MINIMUM = 5
"""Repetitions, even if they take longer than intended."""
ENDGAMES = [
    "8/8/4k3/8/8/3QK3/8/8 w - - 0 1",
    "8/5k2/8/8/3K4/8/4R3/8 b - - 0 1",
    "8/8/8/4k3/8/2KBN3/8/8 w - - 0 1",
    "8/8/1r2k3/8/3PK3/8/7R/8 w - - 0 1",
]
MEMORY_OPTIONS: dict[str, dict[str, Any]] = {
    "default": {},
    "action_chunk=8": {"action_chunk": 8},
    "checkpoint": {"checkpoint": True},
    "pooled edges": {"edge_access": "pooled"},
}


def boards(kind: str, batch: int) -> Observation:
    """Return an opening, sparse endgames, or random games at different points."""
    if kind == "mixed":
        return mixed(batch, 4)[1]
    env = VectorChessEnv(batch, history=8)
    if kind == "endgame":
        return env.reset([Start(ENDGAMES[slot % len(ENDGAMES)]) for slot in range(batch)])
    observation = env.reset()
    for _ in range(4):
        observation = env.step(env.random_actions(SEED), observation.generation).observation
    return observation


def finish(device: str) -> None:
    """Wait until a device has done everything."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def measure(function: Callable[[], object], device: str, seconds: float) -> list[float]:
    """Return synchronized times in milliseconds."""
    times: list[float] = []
    for _ in range(WARMUP):
        function()
    finish(device)
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline or len(times) < MINIMUM:
        begin = time.perf_counter()
        function()
        finish(device)
        times.append((time.perf_counter() - begin) * 1e3)
    return times


def operations(model: QNetwork, inputs: ModelInputs) -> int:
    """Count multiplications and additions of a forward pass in matrix products."""
    # The counter does not work under `no_grad` if parameters require gradients.
    model.requires_grad_(False)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        model(inputs)
    return int(counter.get_total_flops())


def retained(model: QNetwork, inputs: ModelInputs, allocated: Callable[[], int]) -> int:
    """Return how many bytes a forward pass keeps on the device for the backward pass."""
    model.zero_grad(set_to_none=True)
    before = allocated()
    loss = probe_loss(model(inputs), inputs.legal_mask)
    after = allocated()
    del loss
    return after - before


def child(task: dict[str, Any]) -> None:
    """Measure one configuration and print the result as JSON."""
    device, seconds = task["device"], task["seconds"]
    config = preset(task["preset"], **task["options"])
    observation = boards(task["boards"], task["batch"])
    model = build_model(config, seed=SEED)
    model = model.eval().to(device)
    before = resident()

    def adapt() -> ModelInputs:
        return prepare(observation, config, device, perspective="actor")

    inputs = adapt()

    def infer() -> None:
        with torch.no_grad():
            model(inputs)

    def train() -> None:
        model.zero_grad(set_to_none=True)
        probe_loss(model(inputs), inputs.legal_mask).backward()  # type: ignore[no-untyped-call]

    result: dict[str, Any] = {
        "pieces": inputs.piece_mask.shape[1],
        "actions": inputs.legal_mask.shape[1],
        "parameters": parameter_count(model),
        "inputs": inputs.nbytes(),
        "adapter": measure(adapt, device, seconds),
        "inference": measure(infer, device, seconds),
    }
    model.train()
    result["training"] = measure(train, device, seconds)
    result["resident_before"], result["resident_peak"] = before, resident()
    if device == "mps":
        result["device_memory"] = torch.mps.driver_allocated_memory()
        result["retained"] = retained(model, inputs, torch.mps.current_allocated_memory)
    elif device == "cuda":
        result["device_memory"] = torch.cuda.max_memory_allocated()
        result["retained"] = retained(model, inputs, torch.cuda.memory_allocated)
    if task["count"]:
        result["operations"] = operations(model, inputs)
    print(json.dumps(result))


FAILURES: list[str] = []
"""What could not be measured, so that the program does not end as if all was well."""


def run(
    device: str,
    name: str,
    options: dict[str, Any],
    kind: str,
    batch: int,
    seconds: float,
    count: bool = False,
) -> dict[str, Any] | str:
    """Measure in a new process. Returns the last line of the error if it fails."""
    task = {
        "device": device,
        "preset": name,
        "options": options,
        "boards": kind,
        "batch": batch,
        "seconds": seconds,
        "count": count,
    }
    command = [sys.executable, __file__, "--child", json.dumps(task)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        error = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1][:120]
        FAILURES.append(f"{name}, {options}, {kind}, B = {batch}: {error}")
        return error
    found: dict[str, Any] = json.loads(done.stdout)
    return found


def used(result: dict[str, Any]) -> int:
    """Return the memory in bytes that grows with the batch, to predict the next one.

    The snapshot of a device is useless for that, because it contains memory that the
    driver keeps in reserve, about 1 GiB on ``mps`` even for small batches.
    """
    if "retained" in result:
        return int(result["retained"])
    return int(result["resident_peak"] - result["resident_before"])


def cells(result: dict[str, Any], batch: int) -> list[str]:
    """Format the columns that all tables share."""
    found = []
    for name in ("inference", "training"):
        median = float(np.median(result[name]))
        found += [show(result[name]), f"{batch / median * 1e3:,.0f}"]
    snapshot = result.get("device_memory")
    found.append(f"{result['resident_peak'] / 2**20:,.0f}")
    found.append("unavailable" if snapshot is None else f"{snapshot / 2**20:,.0f}")
    kept = result.get("retained")
    found.append("unavailable" if kept is None else f"{kept / 2**20:,.0f}")
    return found


TIMES = [
    "inference, ms",
    "boards/s",
    "forward + backward, ms",
    "boards/s",
    "peak RSS, MiB",
    "device snapshot, MiB",
    "kept for backward, MiB",
]


def sizes(device: str, seconds: float, limit: float) -> None:
    """Measure presets with growing batches, and other boards at one size."""
    rows = []
    plan = [(name, "mixed", size) for name in ("tiny", "small") for size in SIZES]
    plan += [(name, kind, 32) for name in ("tiny", "small") for kind in ("opening", "endgame")]
    plan += [("base", "mixed", 1), ("base", "mixed", 8)]
    last: dict[str, tuple[int, int]] = {}
    for name, kind, batch in plan:
        head = [name, kind, str(batch)]
        if name in last and kind == "mixed":
            estimate = last[name][0] * batch / last[name][1]
            if estimate > limit * 2**30:
                reason = f"skipped, about {estimate / 2**30:.1f} GiB expected"
                rows.append([*head, reason, *[""] * (len(TIMES) + 2)])
                continue
        result = run(device, name, {}, kind, batch, seconds)
        if isinstance(result, str):
            rows.append([*head, f"failed: {result}", *[""] * (len(TIMES) + 2)])
            continue
        if kind == "mixed":
            last[name] = used(result), batch
        shape = [str(result["pieces"]), str(result["actions"])]
        rows.append([*head, *shape, show(result["adapter"]), *cells(result, batch)])
    header = ["preset", "boards", "B", "P", "M", "adapter, ms", *TIMES]
    table(f"Batches on {device}, H = 8", header, rows)


def variants(
    title: str, device: str, seconds: float, batch: int, options: dict[str, dict[str, Any]]
) -> None:
    """Compare configurations on equal boards. ``options`` differ from the preset small."""
    rows = []
    reference: dict[str, Any] | None = None
    for name, changes in options.items():
        result = run(device, "small", changes, "mixed", batch, seconds, count=True)
        if isinstance(result, str):
            rows.append([name, f"failed: {result}", *[""] * (len(TIMES) + 1)])
            continue
        reference = reference or result
        relative = result["operations"] / reference["operations"]
        count = f"{result['operations'] / 1e9:.2f} ({relative:.0%})"
        rows.append([name, f"{result['parameters']:,}", count, *cells(result, batch)])
    header = ["variant", "parameters", "10⁹ operations, forward", *TIMES]
    table(f"{title}, Small, B = {batch}, {device}", header, rows)


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--only", choices=["sizes", "memory", "ablations"])
    parser.add_argument("--seconds", type=float, default=0.5, help="for each number")
    parser.add_argument("--memory-limit", type=float, default=2.0, help="GiB for one batch")
    parser.add_argument("--batch", type=int, default=32, help="for comparisons of variants")
    parser.add_argument("--child", type=json.loads, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.child:
        child(options.child)
        return
    if not _native.IS_RELEASE_BUILD:
        raise SystemExit("this is a debug build; use maturin develop --release")
    device, seconds = options.device, options.seconds
    is_there = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    if not is_there[device]:
        raise SystemExit(f"there is no device {device}")
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    print(
        f"{platform.platform()}, {processor()}, {os.cpu_count()} cores, {memory:.0f} GiB, "
        f"load {os.getloadavg()[0]:.1f}, Python {platform.python_version()}, "
        f"NumPy {np.__version__}, PyTorch {torch.__version__} with {torch.get_num_threads()} "
        f"threads. Device {device}, FP32, seed {SEED}, {WARMUP} warm-up repetitions, then "
        f"{seconds} s and at least {MINIMUM} for each number."
    )
    if options.only in (None, "sizes"):
        sizes(device, seconds, options.memory_limit)
    if options.only in (None, "memory"):
        variants("Ways to save memory", device, seconds, options.batch, MEMORY_OPTIONS)
    if options.only in (None, "ablations"):
        base = preset("small").to_dict()
        changes: dict[str, dict[str, Any]] = {"default": {}}
        for name, config in all_ablations().items():
            changes[name] = {k: v for k, v in config.to_dict().items() if v != base[k]}
        changes = {name: found for name, found in changes.items() if found or name == "default"}
        variants("Ablations", device, seconds, options.batch, changes)
    if FAILURES:
        raise SystemExit("not everything was measured:\n" + "\n".join(FAILURES))


def processor() -> str:
    """Return the name of the processor, which says whether it is virtual."""
    if sys.platform != "darwin":
        return platform.machine()
    command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


if __name__ == "__main__":
    main()
