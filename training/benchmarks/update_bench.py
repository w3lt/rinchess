"""Compare ways to compute one update of the learner, from drawn transitions to the target network.

Every way is checked first: complete updates are compared with 64-bit numbers from the CPU. Times
of a way that fails are reported as rejected. All blocks of a comparison start from the same
learner, make the same warm-up, go back to the same learner, and compute the same batches. Their
order rotates from round to round, and the code of the learner takes part twice, which shows how
much equal work differs.

``--quick`` only shows that everything works. Only ``--full`` on a physical machine without
other work is meant for decisions. Nothing is trained: all steps are made by learners that are
thrown away, on random games that are played for this purpose. No run is read.
"""

import argparse
import gc
import json
import math
import os
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Literal

# Unsupported operations must fail instead of moving to the CPU silently. PyTorch reads this
# when it is imported.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import torch
from bench import table
from model_bench import finish, measure, processor
from rinchess_rl import _native
from rinchess_rl.learning import ChessTransitions, Learner, LearnerState
from rinchess_rl.learning.learner import _Buffers
from rinchess_rl.model import ModelInputs
from rinchess_rl.population.manifest import source_versions
from torch import Tensor, nn
from torch.nn import functional
from update_checks import Check, Error, verify
from update_fixtures import (
    BATCH,
    NETWORKS,
    agent_of,
    digest,
    fresh_learner,
    make_batches,
    reset,
    start_state,
    state_digest,
)
from update_variants import VARIANTS, Variant, explicit_attend, installed, update

# `update_fixtures` has added the examples to the path.
from device_check import available_devices  # isort: skip
from learner_check import example_transitions  # isort: skip
from model_check import ignores_bias  # isort: skip

FORMAT, VERSION = "rinchess-update-bench", 1
AGAIN = "baseline-again"
"""The code of the learner once more, under another name."""
CHECKED = 3
"""Drawn batches for the checks. One with a mate, a draw, and cutoffs is added."""


@dataclass(frozen=True, slots=True)
class Size:
    """How much is measured."""

    rounds: int
    warm: int
    """Updates before each block, which are taken back."""
    latency: int
    """Updates of a block that are measured one by one."""
    throughput: int
    """Updates of a block that are measured together."""
    sequence: int
    """Batches for the first passes over new shapes."""
    repeats: int
    """Measurements of each part of an update."""
    seconds: float
    """For each number that is measured alone."""
    rows: int = BATCH
    sizes: tuple[int, ...] = (8, 16, 32, 64, 128)


QUICK = Size(rounds=3, warm=2, latency=5, throughput=8, sequence=40, repeats=5, seconds=0.5)
FULL = Size(rounds=10, warm=3, latency=20, throughput=32, sequence=300, repeats=30, seconds=3)

now = time.perf_counter


# Blocks


@dataclass(frozen=True, eq=False)
class Work:
    """What every block of a comparison does."""

    state: LearnerState
    batches: Sequence[ChessTransitions]
    """First those that are measured one by one, then those that are measured together."""
    size: Size


@dataclass(frozen=True, slots=True)
class Block:
    """The times of one variant in one round."""

    latency_ms: list[float]
    throughput: float
    """Updates in a second."""
    starts: tuple[str, str]
    """Hashes of the learner before both measurements."""


def run_block(variant: Variant, learner: Learner[ModelInputs], work: Work) -> Block:
    """Measure complete updates, including all preparations that the variant needs."""
    size, device = work.size, str(next(learner.online.parameters()).device)
    alone, together = work.batches[: size.latency], work.batches[size.latency :]
    assert len(together) == size.throughput
    expected = state_digest(work.state)

    def go_back() -> str:
        reset(learner, work.state)
        if (found := state_digest(learner.capture())) != expected:
            raise RuntimeError("a block would start from another state")
        gc.collect()
        finish(device)
        return found

    with installed(variant, learner):
        reset(learner, work.state)
        for batch in work.batches[: size.warm]:
            update(variant, learner, batch)
        first = go_back()
        times = []
        for batch in alone:
            finish(device)
            begin = now()
            update(variant, learner, batch)
            finish(device)
            times.append((now() - begin) * 1e3)
        second = go_back()
        begin = now()
        for batch in together:
            update(variant, learner, batch)
        finish(device)
        elapsed = now() - begin
    return Block(times, len(together) / elapsed, (first, second))


def order_of(names: Sequence[str], number: int) -> list[str]:
    """Return the order of a round, in which every name moves one place forward."""
    start = number % len(names)
    return [*names[start:], *names[:start]]


type Verdict = Literal["faster", "slower", "inconclusive"]


def judge(ratios: Sequence[float], noise: float) -> Verdict:
    """Judge times relative to the baseline of the same round.

    ``noise`` is how far equal work was from 1 at most.
    """
    low, middle, high = statistics.quantiles(ratios, n=4, method="inclusive")
    if middle < 1 - noise and high < 1:
        return "faster"
    if middle > 1 + noise and low > 1:
        return "slower"
    return "inconclusive"


def spread(ratios: Sequence[float]) -> dict[str, float]:
    """Return the median and the quartiles."""
    low, middle, high = statistics.quantiles(ratios, n=4, method="inclusive")
    return {"median": middle, "low": low, "high": high}


def summarize(
    blocks: Mapping[str, Sequence[Block]], checks: Mapping[str, Check], reasons: Sequence[str]
) -> dict[str, Any]:
    """Compare all variants with the baseline of the same round.

    ``reasons`` say why no decision can be based on this. Then there is no verdict.
    """
    baseline = blocks["baseline"]

    def ratios(name: str, value: Callable[[Block], float]) -> list[float]:
        return [value(one) / value(two) for one, two in zip(blocks[name], baseline, strict=True)]

    def together(block: Block) -> float:
        return 1 / block.throughput

    def alone(block: Block) -> float:
        return statistics.median(block.latency_ms)

    noise = max(abs(ratio - 1) for ratio in ratios(AGAIN, together))
    variants = {}
    for name, own in blocks.items():
        problem = rejection(checks, "baseline" if name == AGAIN else name)
        found = ratios(name, together)
        is_judged = not problem and not reasons and name not in ("baseline", AGAIN)
        variants[name] = {
            "status": "rejected" if problem else "measured",
            "reason": problem,
            "latency_ms": [block.latency_ms for block in own],
            "throughput_per_s": [block.throughput for block in own],
            "start_digests": sorted({start for block in own for start in block.starts}),
            "ratio": spread(found),
            "latency_ratio": spread(ratios(name, alone)),
            "verdict": judge(found, noise) if is_judged else None,
        }
    return {"noise": noise, "variants": variants}


def rejection(checks: Mapping[str, Check], name: str) -> str | None:
    """Return why times of a variant mean nothing, if that is so."""
    if not checks["baseline"].is_passed:
        return f"the baseline is wrong on this device: {checks['baseline'].reasons[0]}"
    return None if checks[name].is_passed else "; ".join(checks[name].reasons)


# Suites


@dataclass(frozen=True, eq=False)
class Context:
    """What all suites share."""

    device: torch.device
    network: str
    size: Size
    state: LearnerState
    batches: Sequence[ChessTransitions]
    checks: Mapping[str, Check]
    reasons: Sequence[str]
    """Why nothing here is suitable for decisions."""

    def learner(self) -> Learner[ModelInputs]:
        """Return a new learner in the state from which everything starts."""
        return fresh_learner(self.state, self.network, self.device)


def updates(context: Context) -> dict[str, Any]:
    """Measure complete updates of all variants."""
    size = context.size
    work = Work(context.state, context.batches[: size.latency + size.throughput], size)
    learner = context.learner()
    entries = {**VARIANTS, AGAIN: VARIANTS["baseline"]}
    names = ["baseline", AGAIN, *(name for name in VARIANTS if name != "baseline")]
    # The first use of a shape can cost more. The suite `shapes` looks at that.
    for variant in VARIANTS.values():
        with installed(variant, learner):
            for batch in work.batches:
                update(variant, learner, batch)
    blocks: dict[str, list[Block]] = {name: [] for name in names}
    for number in range(size.rounds):
        for name in order_of(names, number):
            blocks[name].append(run_block(entries[name], learner, work))
    found = summarize(blocks, context.checks, context.reasons)
    rows = []
    for name, one in found["variants"].items():
        ratio = one["ratio"]
        rows.append(
            [
                name,
                f"{statistics.median(chain.from_iterable(one['latency_ms'])):,.1f}",
                f"{1e3 / statistics.median(one['throughput_per_s']):,.1f}",
                f"{ratio['median']:.3f} [{ratio['low']:.3f}, {ratio['high']:.3f}]",
                one["verdict"] or one["status"],
            ]
        )
    title = f"Complete updates. Equal work differed by up to {found['noise']:.1%}"
    header = ["variant", "alone, ms", "in a row, ms", "relative to the baseline", "verdict"]
    table(title, header, rows)
    return found


ROW_PARTS = ("encode", "successors", "forward", "backward", "optimizer")
ISOLATED = (
    "isolated parts: the device is synchronized around each, so they do not add up to an update"
)


def rows_of(learner: Learner[ModelInputs], batch: ChessTransitions, device: str) -> list[float]:
    """Measure each of ``ROW_PARTS`` once, with the code of the learner, in milliseconds."""
    times = []

    def timed[T](function: Callable[[], T]) -> T:
        finish(device)
        begin = now()
        found = function()
        finish(device)
        times.append((now() - begin) * 1e3)
        return found

    learner._discard()
    ready = timed(lambda: batch.encode(agent_of(learner)))
    following = timed(lambda: learner._following(ready))
    y = ready.reward.clone()
    y[~ready.terminated] -= following

    def forward() -> Tensor:
        played = learner.online(ready.inputs).gather(1, ready.action[:, None])[:, 0]
        return functional.huber_loss(played, y.clamp(-1, 1), delta=learner.config.huber_delta)

    loss = timed(forward)
    timed(loss.backward)
    learner._pending = _Buffers(learner._online, learner._target)
    timed(learner.apply_gradients)
    return times


def rows(context: Context) -> dict[str, Any]:
    """Measure the parts of an update for batches of different sizes."""
    device, learner = str(context.device), context.learner()
    sizes: list[dict[str, Any]] = []
    for count in context.size.sizes:
        batches = make_batches(4, rows=count)
        reset(learner, context.state)
        for batch in batches:
            rows_of(learner, batch, device)
        found = [
            rows_of(learner, batches[number % len(batches)], device)
            for number in range(context.size.repeats)
        ]
        parts = dict(zip(ROW_PARTS, map(list, zip(*found, strict=True)), strict=True))
        sizes.append({"rows": count, "digest": digest(batches), "parts": parts})
    cells = [
        [str(one["rows"]), *(f"{statistics.median(t):,.1f}" for t in one["parts"].values())]
        for one in sizes
    ]
    table("Isolated parts by the number of rows, in ms", ["rows", *ROW_PARTS], cells)
    return {"note": ISOLATED, "sizes": sizes}


ATTENTIONS = {"pairs": (1024, 1), "squares": (64, 4), "actions": (49, 8)}
"""Who reads four global tokens: how many queries, and how many numbers for each head."""
CALLS = 10


def attention(context: Context) -> dict[str, Any]:
    """Compare both ways to read the global tokens alone, forward and with gradients."""
    ways: dict[str, Callable[[Tensor, Tensor, Tensor], Tensor]] = {
        "built-in": functional.scaled_dot_product_attention,
        "explicit": explicit_attend,
    }
    generator = torch.Generator().manual_seed(0)
    found, cells = [], []
    for name, (queries, width) in ATTENTIONS.items():
        parts = [
            torch.randn(context.size.rows, 8, count, width, generator=generator)
            .to(context.device)
            .requires_grad_()
            for count in (queries, 4, 4)
        ]
        for way, attend in ways.items():

            def forward(attend: Any = attend, parts: Any = parts) -> None:
                with torch.no_grad():
                    for _ in range(CALLS):
                        attend(*parts)

            def both(attend: Any = attend, parts: Any = parts) -> None:
                for _ in range(CALLS):
                    torch.autograd.grad(attend(*parts).sum(), parts)

            times = {
                key: [
                    one / CALLS
                    for one in measure(function, str(context.device), context.size.seconds)
                ]
                for key, function in (("forward_ms", forward), ("with_gradients_ms", both))
            }
            found.append({"reader": name, "queries": queries, "width": width, "way": way, **times})
            medians = [f"{statistics.median(one):,.3f}" for one in times.values()]
            cells.append([name, way, *medians])
    table(
        "Reading four global tokens alone, in ms for one call",
        ["reader", "way", "forward", "with gradients"],
        cells,
    )
    note = f"isolated: means of {CALLS} calls between two synchronizations"
    return {"note": note, "calls": found}


STEP_PARTS = ("norm and clipping", "AdamW", "finite check", "target network")


def optimizer_parts(
    learner: Learner[ModelInputs], gradients: Mapping[str, Tensor]
) -> dict[str, Callable[[], object]]:
    """Return the parts of ``Learner.apply_gradients`` for these gradients, in its order."""
    learner._inject(gradients)
    parameters = list(learner._trainable.values())
    pairs = learner._pairs()

    def clip() -> None:
        total = nn.utils.get_total_norm([p.grad for p in parameters if p.grad is not None])
        if not math.isfinite(total.item()):
            raise RuntimeError("the gradients are not finite")
        nn.utils.clip_grads_with_norm_(parameters, learner.config.gradient_limit, total)

    def step() -> None:
        for group in learner.optimizer.param_groups:
            group["lr"] = learner.config.learning_rate(learner.updates + 1)
        learner.optimizer.step()

    functions = (clip, step, learner._require_finite_state, partial(learner._follow, pairs))
    return dict(zip(STEP_PARTS, functions, strict=True))


def optimizer(context: Context) -> dict[str, Any]:
    """Measure the parts of a step of the optimizer. They do not depend on the rows."""
    learner = context.learner()
    learner.compute_gradients(context.batches[0].encode(agent_of(learner)))
    gradients = {
        name: parameter.grad.clone()
        for name, parameter in learner._trainable.items()
        if parameter.grad is not None
    }
    parts = {}
    for name in STEP_PARTS:
        reset(learner, context.state)
        part = optimizer_parts(learner, gradients)[name]
        parts[name] = measure(part, str(context.device), context.size.seconds)
    cells = [[name, f"{statistics.median(times):,.2f}"] for name, times in parts.items()]
    table("Isolated parts of a step, in ms", ["part", "median"], cells)
    return {"note": ISOLATED, "parts": parts}


type Suite = Callable[[Context], dict[str, Any]]
SUITES: dict[str, Suite] = {
    "updates": updates,
    "rows": rows,
    "attention": attention,
    "optimizer": optimizer,
}


# The report


def finite(number: float) -> float | None:
    """Return a number for JSON, which knows no infinity."""
    return number if math.isfinite(number) else None


def check_record(check: Check) -> dict[str, Any]:
    """Return a check as plain data."""

    def error(one: Error) -> dict[str, float | None]:
        return {"absolute": finite(one.absolute), "normalized": finite(one.normalized)}

    return {
        "status": "passed" if check.is_passed else "failed",
        "reasons": list(check.reasons),
        "errors": {
            kind: {**error(one.found), "baseline": error(one.baseline), "limit": finite(one.limit)}
            for kind, one in check.errors.items()
        },
        "share_of_device_tolerance": finite(check.devices),
        "step_alone": {
            "changes": finite(check.step_change),
            "moments": finite(check.step_moments),
        },
        "flips": {
            "count": check.flips,
            "unexplained": check.unexplained_flips,
            "largest_gap": check.flip_gap,
            "largest_target_difference": check.choices.target_difference,
        },
    }


def describe_host(device: torch.device, has_defect: bool) -> dict[str, Any]:
    """Return what the numbers depend on, without a name of a person or a computer."""
    versions = source_versions()
    return {
        "processor": processor(),
        "is_virtual_mac": versions["is_virtual_mac"],
        "device": device.type,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "has_bias_defect": has_defect,
        "is_release_build": _native.IS_RELEASE_BUILD,
        "revision": versions["source"]["tested"],
        "is_dirty": versions["source"]["is_dirty"],
    }


def unsuitable(mode: str, host: Mapping[str, Any]) -> list[str]:
    """Return why no decision about performance should be based on a report."""
    found = {
        "a quick run only shows that everything works": mode == "quick",
        "a virtual machine says nothing about a physical one": host["is_virtual_mac"],
        "the device has the known defect of nn.Linear": host["has_bias_defect"],
        "this is a debug build": not host["is_release_build"],
    }
    return [reason for reason, applies in found.items() if applies]


def report(options: argparse.Namespace) -> dict[str, Any]:
    """Check and measure everything that was asked for."""
    size = QUICK if options.quick else FULL
    mode = "quick" if options.quick else "full"
    failures: list[str] = []
    wanted = list(SUITES) if options.suite is None else options.suite
    skipped = {"status": "not run", "reason": "not asked for"}
    found: dict[str, Any] = {
        "format": FORMAT,
        "version": VERSION,
        "mode": mode,
        "label": options.label,
        "network": options.network,
        "suites": {name: dict(skipped) for name in NAMES},
        "failures": failures,
    }
    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        failures.append(f"there is no device {options.device}")
        for one in found["suites"].values():
            one["reason"] = failures[0]
        return found

    host = describe_host(device, ignores_bias(device))
    reasons = unsuitable(mode, host)
    found |= {"host": host, "suitability": {"is_suitable": not reasons, "reasons": reasons}}
    state = start_state(options.network)
    batches = make_batches(max(size.latency + size.throughput, size.sequence), rows=size.rows)
    pieces = [(one.before.pieces > 0).sum(axis=1) for one in batches]
    found["fixture"] = {
        "seed": 0,
        "batches": len(batches),
        "rows": size.rows,
        "digest": digest(batches),
        "state_digest": state_digest(state),
        "pieces_mean": float(sum(one.mean() for one in pieces) / len(pieces)),
        "widest_mean": float(sum(one.max() for one in pieces) / len(pieces)),
        "actions_mean": float(
            sum(one.before.action_count.mean() for one in batches) / len(batches)
        ),
    }
    judged = [*batches[:CHECKED], example_transitions(size.rows)]
    checks = verify(VARIANTS.values(), state, options.network, judged, device)
    found["checks"] = {name: check_record(one) for name, one in checks.items()}
    cells = [
        [name, "passed" if one.is_passed else "FAILED: " + "; ".join(one.reasons)]
        for name, one in checks.items()
    ]
    table("Complete updates against 64 bits", ["variant", "check"], cells)
    failures += [
        f"check of {name}: {'; '.join(one.reasons)}"
        for name, one in checks.items()
        if not one.is_passed
    ]

    context = Context(device, options.network, size, state, batches, checks, reasons)
    problem = rejection(checks, "baseline")
    for name in wanted:
        if name not in SUITES:
            continue
        try:
            numbers = SUITES[name](context)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            found["suites"][name] = {"status": "failed", "reason": message}
            failures.append(f"{name}: {message}")
        else:
            status = {"status": "rejected", "reason": problem} if problem else MEASURED
            found["suites"][name] = {**status, **numbers}
    return found


MEASURED: dict[str, Any] = {"status": "measured"}
NAMES = ("updates", "rows", "attention", "optimizer", "shapes", "memory")
"""All suites, also those that were not asked for."""


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="only see that everything works")
    mode.add_argument("--full", action="store_true", help="enough for decisions")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--network", default="free", choices=NETWORKS)
    parser.add_argument(
        "--suite", nargs="+", choices=["checks", *SUITES], help="all without it, checks always"
    )
    parser.add_argument("--label", default="", help="a name for the report")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    found = report(options)
    if reasons := found.get("suitability", {}).get("reasons"):
        print(f"\nThis report is not suitable for decisions: {'; '.join(reasons)}.")
    for failure in found["failures"]:
        print(f"\nFAILED: {failure}")
    if options.json:
        options.json.write_text(json.dumps(found, indent=2, allow_nan=False) + "\n")
    if found["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
