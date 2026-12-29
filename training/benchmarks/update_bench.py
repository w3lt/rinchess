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
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

# Unsupported operations must fail instead of moving to the CPU silently. PyTorch reads this
# when it is imported.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import numpy as np
import torch
from bench import resident, table
from model_bench import failure_of, finish, is_out_of_memory, measure, processor
from rinchess_rl import _native
from rinchess_rl.learning import ChessTransitions, Learner, LearnerState
from rinchess_rl.learning.learner import _Buffers
from rinchess_rl.model import ModelInputs
from rinchess_rl.population.manifest import source_versions
from rinchess_rl.population.telemetry import memory_report
from rinchess_rl.precision import describe_gpu, describe_precision, require_full_precision
from torch import Tensor, nn
from torch.nn import functional
from update_checks import Check, Error, verify
from update_fixtures import (
    BATCH,
    NETWORKS,
    agent_of,
    digest,
    fresh_learner,
    load,
    make_batches,
    reset,
    save,
    start_state,
    state_digest,
    state_sketch,
)
from update_variants import VARIANTS, Variant, explicit_attend, installed, plan, reorder, update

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
    """Return the order of a round, in which every name moves one place.

    The places are taken from both ends in turn, so the distance between neighbors differs, and
    ``baseline-again`` does not always follow ``baseline``.
    """
    count = len(names)
    places = [place // 2 if place % 2 == 0 else count - 1 - place // 2 for place in range(count)]
    return [names[(place + number) % count] for place in places]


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
    blocks: Mapping[str, Sequence[Block]],
    checks: Mapping[str, Check],
    reasons: Sequence[str],
    failed: Mapping[str, str] = MappingProxyType({}),
) -> dict[str, Any]:
    """Compare all variants with the baseline of the same round.

    ``reasons`` say why no decision can be based on this. Then there is no verdict. ``failed``
    are the errors of variants that did not finish, which keep the times that they have.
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
        is_whole = len(own) == len(baseline)
        found = ratios(name, together) if is_whole else []
        is_judged = is_whole and not problem and not reasons and name not in ("baseline", AGAIN)
        status = "failed" if name in failed else "rejected" if problem else "measured"
        variants[name] = {
            "status": status,
            "reason": failed.get(name, problem),
            "latency_ms": [block.latency_ms for block in own],
            "throughput_per_s": [block.throughput for block in own],
            "start_digests": sorted({start for block in own for start in block.starts}),
            "ratio": spread(found) if is_whole else None,
            "latency_ratio": spread(ratios(name, alone)) if is_whole else None,
            "verdict": judge(found, noise) if is_judged else None,
        }
    return {"noise": noise, "variants": variants}


def rejection(checks: Mapping[str, Check], name: str) -> str | None:
    """Return why times of a variant mean nothing, if that is so."""
    if not checks["baseline"].is_passed:
        return f"the baseline is wrong on this device: {checks['baseline'].reasons[0]}"
    return None if checks[name].is_passed else "; ".join(checks[name].reasons)


# Suites


def empty_cache(device: torch.device) -> None:
    """Give memory that nobody uses back to the driver, on a device that keeps some."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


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
    blocks: dict[str, list[Block]] = {name: [] for name in names}
    failed: dict[str, str] = {}
    resting = {name for name, check in context.checks.items() if check.has_crashed}

    def attempt(name: str, work_of: Callable[[Variant], None]) -> None:
        """Do some work of a variant, whose failure must not take the others along."""
        nonlocal learner
        if name in failed or name in resting:
            return
        try:
            work_of(entries[name])
        except Exception as error:
            if name in ("baseline", AGAIN):
                raise
            failed[name] = f"{type(error).__name__}: {error}"
        if name in failed:
            learner = context.learner()
            gc.collect()
            empty_cache(context.device)

    def once(variant: Variant) -> None:
        with installed(variant, learner):
            for batch in work.batches:
                update(variant, learner, batch)

    # The first use of a shape can cost more. The suite `shapes` looks at that.
    for name in VARIANTS:
        attempt(name, once)
    for number in range(size.rounds):
        for name in order_of(names, number):
            own = blocks[name]
            attempt(name, lambda variant, own=own: own.append(run_block(variant, learner, work)))  # type: ignore[misc]
    found = summarize(blocks, context.checks, context.reasons, failed)
    found["failures"] = [f"updates of {name}: {message}" for name, message in failed.items()]
    rows = []
    for name, one in found["variants"].items():
        ratio = one["ratio"]
        if ratio is None:
            rows.append([name, "-", "-", "-", one["status"]])
            continue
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


# Measurements in new processes


@dataclass(frozen=True, slots=True)
class Shape:
    """What is computed together. Training needs other kernels than only reading values."""

    is_trained: bool
    rows: int
    pieces: int
    actions: int

    @property
    def size(self) -> tuple[int, int, int]:
        """The shape, whatever it is used for."""
        return self.rows, self.pieces, self.actions


SEQUENCED = ("baseline", "split", "preset")
"""The variants whose shapes differ."""
PRIMING = 5
"""Updates before the first pass, with shapes that do not occur in it."""


def shapes_of(batch: ChessTransitions, variant: Variant) -> set[Shape]:
    """Return the shapes in which the positions and the successors of a batch are computed."""
    groups = plan(batch, variant.kind or "control").groups
    found = {Shape(True, one.rows.stop - one.rows.start, one.pieces, one.actions) for one in groups}
    return found | {
        Shape(
            False,
            one.following.stop - one.following.start,
            one.next_pieces,
            one.next_actions,
        )
        for one in groups
        if one.following.stop > one.following.start
    }


def primer_of(batches: Sequence[ChessTransitions], variant: Variant) -> ChessTransitions:
    """Return a smaller batch whose shapes, computed by the learner, are used by no other one."""
    used = {shape.size for one in batches for shape in shapes_of(one, variant)}
    rows = len(batches[0].action)
    for count in range(max(rows * 11 // 16, 1), 0, -1):
        found = reorder(batches[0], np.arange(count))
        if not used & {shape.size for shape in shapes_of(found, VARIANTS["baseline"])}:
            return found
    raise RuntimeError("every smaller batch has a shape of the sequence")


def shapes_child(task: Mapping[str, Any]) -> dict[str, Any]:
    """Play a sequence of batches four times, the last time without memory in reserve."""
    device, variant = torch.device(task["device"]), VARIANTS[task["variant"]]
    batches, state = load(Path(task["path"])), start_state(task["network"])
    learner = fresh_learner(state, task["network"], device)
    # Libraries, kernels, and memory are not what the first pass is about.
    primer = primer_of(batches, variant)
    for _ in range(PRIMING):
        update(VARIANTS["baseline"], learner, primer)

    seen: set[Shape] = set()
    is_new = []
    for batch in batches:
        shapes = shapes_of(batch, variant)
        is_new.append(not shapes <= seen)
        seen |= shapes

    passes, starts = [], set()
    has_emptied = device.type in ("mps", "cuda")
    with installed(variant, learner):
        for number in range(4):
            reset(learner, state)
            starts.add(state_digest(learner.capture()))
            gc.collect()
            finish(str(device))
            if number == 3:
                empty_cache(device)
            times = []
            for batch in batches:
                finish(str(device))
                begin = now()
                update(variant, learner, batch)
                finish(str(device))
                times.append((now() - begin) * 1e3)
            passes.append(times)
    return {
        "digest": digest(batches),
        "start_digests": sorted(starts),
        "shapes": len(seen),
        "is_new": is_new,
        "passes_ms": passes,
        "has_emptied": has_emptied,
    }


def compare_passes(
    passes: Sequence[Sequence[float]], is_new: Sequence[bool], has_emptied: bool
) -> dict[str, Any]:
    """Divide what the first pass costs in addition, in milliseconds for each update.

    A first use of a shape can compile a graph or a kernel, but also reserve memory or fill other
    caches. Times cannot tell these apart, so nothing here is called compilation.
    """

    def mean(times: Sequence[float]) -> float | None:
        return statistics.fmean(times) if times else None

    def minus(one: int, two: int) -> list[float]:
        return [a - b for a, b in zip(passes[one], passes[two], strict=True)]

    first = minus(0, 1)
    return {
        "first_pass_excess_ms": mean(first),
        "first_pass_excess_total_ms": sum(first),
        "excess_on_new_shapes_ms": mean([t for t, new in zip(first, is_new, strict=True) if new]),
        "excess_on_seen_shapes_ms": mean(
            [t for t, new in zip(first, is_new, strict=True) if not new]
        ),
        "new_shape_batches": sum(is_new),
        "repeat_difference_ms": mean(minus(1, 2)),
        "allocator_refill_ms": mean(minus(3, 2)) if has_emptied else None,
        "allocator": "the fourth pass began with an empty cache"
        if has_emptied
        else "unsupported: this device has no cache to empty",
        "compilation": "not measured",
    }


def memory_child(task: Mapping[str, Any]) -> dict[str, Any]:
    """Make some updates and look at the memory of the process and of the device."""
    device, variant = torch.device(task["device"]), VARIANTS[task["variant"]]
    batches, state = load(Path(task["path"])), start_state(task["network"])
    learner = fresh_learner(state, task["network"], device)
    before = resident()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with installed(variant, learner):
        for batch in batches:
            update(variant, learner, batch)
    finish(str(device))
    memory = memory_report(device)
    found: dict[str, Any] = {
        "process_resident_before_updates": before,
        "process_peak_resident": memory["process_peak_resident"],
        "device_peak_allocated": {
            "status": "unsupported",
            "reason": f"PyTorch has no counter of the largest allocation on {device.type}",
        },
    }
    if device.type == "cuda":
        found["device_peak_allocated"] = torch.cuda.max_memory_allocated(device)
        found["device_peak_reserved"] = torch.cuda.max_memory_reserved(device)
    for name in ("device_allocated", "device_reserved"):
        value = memory[name]
        found[f"{name}_at_end"] = (
            {"status": "unsupported", "reason": f"{device.type} has no memory of its own"}
            if value is None
            else value
        )
    return found


CHILDREN: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "shapes": shapes_child,
    "memory": memory_child,
}


def child_main(task: Mapping[str, Any]) -> None:
    """Run a child and print its result, or its error for ``failure_of``."""
    try:
        found = CHILDREN[task["kind"]](task)
    except Exception as error:
        traceback.print_exc()
        message = f"{type(error).__name__}: {error}"
        print(json.dumps({"error": message, "is_out_of_memory": is_out_of_memory(error)}))
        raise SystemExit(1) from None
    print(json.dumps(found, allow_nan=False))


def run_child(task: Mapping[str, Any]) -> dict[str, Any]:
    """Measure in a new process. Raises ``RuntimeError`` with the message of its error."""
    command = [sys.executable, __file__, "--child", json.dumps(task)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode:
        raise RuntimeError(failure_of(done).message)
    try:
        found = json.loads(done.stdout.splitlines()[-1])
    except (IndexError, ValueError):
        found = None
    if not isinstance(found, dict):
        raise RuntimeError(f"a child ended without an error, but printed no result: {done.stderr}")
    return found


def in_children(
    context: Context, kind: str, names: Sequence[str], batches: Sequence[ChessTransitions]
) -> tuple[dict[str, Any], list[str]]:
    """Measure variants one after the other, each in its own process, and collect failures."""
    variants: dict[str, Any] = {}
    failures = []
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "batches.npz"
        save(batches, path)
        for name in names:
            task = {
                "kind": kind,
                "variant": name,
                "network": context.network,
                "device": str(context.device),
                "path": str(path),
            }
            try:
                found = run_child(task)
            except RuntimeError as error:
                message = f"{type(error).__name__}: {error}"
                variants[name] = {"status": "failed", "reason": message}
                failures.append(f"{kind} of {name}: {message}")
                continue
            problem = rejection(context.checks, name)
            status = "rejected" if problem else "measured"
            variants[name] = {"status": status, "reason": problem, **found}
    return variants, failures


def shapes(context: Context) -> dict[str, Any]:
    """Measure what a first pass over a sequence of batches costs in addition."""
    batches = context.batches[: context.size.sequence]
    variants, failures = in_children(context, "shapes", SEQUENCED, batches)
    cells = []
    for name, one in variants.items():
        if one["status"] == "failed":
            continue
        if one["digest"] != digest(batches) or one["start_digests"] != [
            state_digest(context.state)
        ]:
            raise RuntimeError(f"{name} did other work than the others")
        one |= compare_passes(one["passes_ms"], one["is_new"], one.pop("has_emptied"))
        numbers = (
            one["first_pass_excess_ms"],
            one["excess_on_new_shapes_ms"],
            one["excess_on_seen_shapes_ms"],
            one["allocator_refill_ms"],
            one["repeat_difference_ms"],
        )
        shown = ("-" if number is None else f"{number:,.1f}" for number in numbers)
        cells.append([name, str(one["shapes"]), *shown])
    table(
        f"First pass over {len(batches)} batches, more than later, in ms for each update",
        ["variant", "shapes", "first pass", "new shapes", "seen", "memory again", "repeated"],
        cells,
    )
    note = "a first pass can compile, reserve memory, and fill caches; compilation is not measured"
    return {"note": note, "batches": len(batches), "variants": variants, "failures": failures}


def memory(context: Context) -> dict[str, Any]:
    """Measure memory apart from times, with one process for each variant."""
    batches = context.batches[: context.size.latency + context.size.throughput]
    variants, failures = in_children(context, "memory", list(VARIANTS), batches)
    cells = []
    for name, one in variants.items():
        if one["status"] == "failed":
            continue
        reserved = one.get("device_reserved_at_end")
        cells.append(
            [
                name,
                f"{one['process_peak_resident'] / 2**20:,.0f}",
                f"{reserved / 2**20:,.0f}" if isinstance(reserved, int) else "unsupported",
            ]
        )
    header = ["variant", "peak of the process", "reserved by the device at the end"]
    table("Memory, in MiB", header, cells)
    note = "memory of the process and of the device overlap in an unknown way, so do not add them"
    return {"note": note, "variants": variants, "failures": failures}


type Suite = Callable[[Context], dict[str, Any]]
SUITES: dict[str, Suite] = {
    "updates": updates,
    "rows": rows,
    "attention": attention,
    "optimizer": optimizer,
    "shapes": shapes,
    "memory": memory,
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
        "worst_gradient_alone": {"error": finite(check.alone[0]), "name": check.alone[1]},
    }


def describe_host(device: torch.device, has_defect: bool) -> dict[str, Any]:
    """Return what the numbers depend on, without a name of a person or a computer."""
    versions = source_versions()
    return {
        "processor": processor(),
        "is_virtual_mac": versions["is_virtual_mac"],
        "system": platform.platform(),
        "python": platform.python_version(),
        "device": device.type,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "has_bias_defect": has_defect,
        "is_release_build": _native.IS_RELEASE_BUILD,
        "revision": versions["source"]["tested"],
        "is_dirty": versions["source"]["is_dirty"],
        # Only of an NVIDIA GPU, so that reports of other devices stay as they were.
        **(describe_gpu(device) or {}),
        **(describe_precision(device) if device.type == "cuda" else {}),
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
    """Check and measure everything that was asked for, and write it after each suite."""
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
        "suites": {name: dict(skipped) for name in SUITES},
        "failures": failures,
        "is_complete": False,
    }

    def stop(message: str) -> dict[str, Any]:
        failures.append(message)
        for one in found["suites"].values():
            one["reason"] = message
        return found | {"is_complete": True}

    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        return stop(f"there is no device {options.device}")

    require_full_precision(device)
    host = describe_host(device, ignores_bias(device))
    reasons = unsuitable(mode, host)
    suitability = {"is_suitable": not reasons, "reasons": reasons}
    found |= {"host": host, "suitability": suitability}
    cells = [["mode", mode], ["network", options.network]]
    cells += [[name.replace("_", " "), str(value)] for name, value in host.items()]
    table("Conditions", ["what", "value"], cells)
    state = start_state(options.network)
    batches = make_batches(max(size.latency + size.throughput, size.sequence), rows=size.rows)
    pieces = [(one.before.pieces > 0).sum(axis=1) for one in batches]
    found["fixture"] = {
        "seed": 0,
        "batches": len(batches),
        "rows": size.rows,
        "digest": digest(batches),
        "state_digest": state_digest(state),
        "state_sketch": state_sketch(state),
        "pieces_mean": float(sum(one.mean() for one in pieces) / len(pieces)),
        "widest_mean": float(sum(one.max() for one in pieces) / len(pieces)),
        "actions_mean": float(
            sum(one.before.action_count.mean() for one in batches) / len(batches)
        ),
    }
    judged = [*batches[:CHECKED], example_transitions(size.rows)]
    try:
        checks = verify(VARIANTS.values(), state, options.network, judged, device)
    except Exception as error:
        reasons.append("the checks failed")
        suitability["is_suitable"] = False
        return stop(f"checks: {type(error).__name__}: {error}")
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
    if problem:
        reasons.append(problem)
        suitability["is_suitable"] = False
    write(found, options.json)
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
            failures += numbers.pop("failures", [])
            states = {one["status"] for one in numbers.get("variants", {}).values()}
            status = {"status": "rejected" if problem else "measured", "reason": problem}
            if states == {"failed"}:
                status = {"status": "failed", "reason": "no variant has a result"}
            found["suites"][name] = {**status, **numbers}
        write(found, options.json)
    return found | {"is_complete": True}


def write(found: Mapping[str, Any], path: Path | None) -> None:
    """Write a report or a comparison, if there is a path."""
    if path:
        path.write_text(json.dumps(found, indent=2, allow_nan=False) + "\n")


# Comparing reports


class IncomparableError(ValueError):
    """Two reports are not about the same work on the same machine."""


CONDITIONS = (
    "format",
    "version",
    "mode",
    "network",
    "host.processor",
    "host.system",
    "host.python",
    "host.device",
    "host.torch",
    "host.threads",
    "host.is_release_build",
    "host.gpu",
    "host.gpu_driver",
    "host.cpu",
)
"""What must be equal in two reports. The last three only exist with an NVIDIA GPU."""
SAME_WORK = (
    "fixture.seed",
    "fixture.batches",
    "fixture.rows",
    "fixture.digest",
    "fixture.state_digest",
)
"""What must be equal too, unless there is a reason that the reader of the result can judge."""


def compare(
    base: Mapping[str, Any], new: Mapping[str, Any], justification: str | None = None
) -> dict[str, Any]:
    """Compare the code of the learner in two reports, usually of two revisions.

    Raises ``IncomparableError`` if they differ in anything but the revision and the label.
    ``device_compare.py`` puts reports of different devices next to each other.
    """

    def value(report: Mapping[str, Any], path: str) -> Any:
        found: Any = report
        for part in path.split("."):
            found = found.get(part) if isinstance(found, Mapping) else None
        return found

    def different(paths: Sequence[str]) -> list[str]:
        return [path for path in paths if value(base, path) != value(new, path)]

    justified = different(SAME_WORK)
    if wrong := different(CONDITIONS) + ([] if justification else justified):
        texts = [f"{path}: {value(base, path)!r} and {value(new, path)!r}" for path in wrong]
        raise IncomparableError(f"these reports cannot be compared: {'; '.join(texts)}")
    own = []
    for report in (base, new):
        suite = report["suites"]["updates"]
        if suite["status"] != "measured":
            raise IncomparableError(f"complete updates are {suite['status']} in a report")
        own.append(suite["variants"]["baseline"])

    together = [[1e3 / one for one in variant["throughput_per_s"]] for variant in own]
    alone = [[statistics.median(times) for times in variant["latency_ms"]] for variant in own]
    before, after = (statistics.median(times) for times in together)
    noise = max(report["suites"]["updates"]["noise"] for report in (base, new))
    reasons = sorted({one for report in (base, new) for one in report["suitability"]["reasons"]})
    # These are no pairs of rounds, so the quartiles of both must not overlap either.
    quartiles = [statistics.quantiles(times, n=4, method="inclusive") for times in together]
    verdict: Verdict = "inconclusive"
    if after / before < 1 - noise and quartiles[1][2] < quartiles[0][0]:
        verdict = "faster"
    elif after / before > 1 + noise and quartiles[1][0] > quartiles[0][2]:
        verdict = "slower"
    return {
        "revisions": [value(report, "host.revision") for report in (base, new)],
        "labels": [report["label"] for report in (base, new)],
        "are_dirty": [value(report, "host.is_dirty") for report in (base, new)],
        "ms_in_a_row": [before, after],
        "saved_ms": before - after,
        "throughput_ratio": after / before,
        "latency_ratio": statistics.median(alone[1]) / statistics.median(alone[0]),
        "noise": noise,
        "justification": justification if justified else None,
        "justified": justified,
        "reasons": reasons,
        "verdict": None if reasons else verdict,
    }


def show_comparison(found: Mapping[str, Any]) -> None:
    """Print the result of ``compare``."""
    before, after = found["ms_in_a_row"]
    names = ("before", "after")
    about = zip(names, found["labels"], found["revisions"], found["are_dirty"], strict=True)
    table(
        "Reports",
        ["report", "label", "revision", "uncommitted changes"],
        [
            [name, label or "-", str(revision), "yes" if dirty else "no"]
            for name, label, revision, dirty in about
        ],
    )
    cells = [
        f"{before:,.1f}",
        f"{after:,.1f}",
        f"{found['throughput_ratio']:.3f}",
        f"{found['latency_ratio']:.3f}",
        f"{found['noise']:.1%}",
        found["verdict"] or "none",
    ]
    header = ["before, ms", "after, ms", "ratio in a row", "ratio alone", "noise", "verdict"]
    table("Complete updates by the code of the learner", header, [cells])
    print(
        "\nThe noise is that within a report. Compare two reports of the same revision as well: "
        "a change must be larger than that difference too."
    )
    if any(found["are_dirty"]):
        print("\nWith uncommitted changes, a revision does not say which code was measured.")
    if found["justified"]:
        print(f"\nOther work ({', '.join(found['justified'])}): {found['justification']}")
    if found["reasons"]:
        print(f"\nNot suitable for decisions: {'; '.join(found['reasons'])}.")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="only see that everything works")
    mode.add_argument("--full", action="store_true", help="enough for decisions")
    mode.add_argument(
        "--compare", nargs=2, type=Path, metavar=("BASE", "NEW"), help="compare two reports"
    )
    mode.add_argument("--child", type=json.loads, help=argparse.SUPPRESS)
    parser.add_argument(
        "--device",
        choices=["cpu", "mps", "cuda"],
        help="needed for --full, otherwise cpu without it",
    )
    parser.add_argument("--network", default="free", choices=NETWORKS)
    parser.add_argument(
        "--suite", nargs="+", choices=["checks", *SUITES], help="all without it, checks always"
    )
    parser.add_argument("--label", default="", help="a name for the report")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    parser.add_argument(
        "--justify", metavar="REASON", help="why reports about other work can be compared"
    )
    options = parser.parse_args()
    if options.justify and not options.compare:
        parser.error("--justify belongs to --compare")
    if options.full and not options.device:
        parser.error("--full needs a --device, because its verdicts are only about that one")
    options.device = options.device or "cpu"
    if options.json and (options.json.is_dir() or not options.json.parent.is_dir()):
        parser.error(f"--json: cannot write a file at {options.json}")
    if options.compare:
        base, new = (json.loads(path.read_text()) for path in options.compare)
        try:
            result = compare(base, new, options.justify)
        except IncomparableError as error:
            raise SystemExit(str(error)) from None
        show_comparison(result)
        write(result, options.json)
        return
    if options.child:
        child_main(options.child)
        return
    found = report(options)
    if reasons := found.get("suitability", {}).get("reasons"):
        print(f"\nThis report is not suitable for decisions: {'; '.join(reasons)}.")
    for failure in found["failures"]:
        print(f"\nFAILED: {failure}")
    write(found, options.json)
    if found["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
