"""Whether a way to compute an update is correct, judged by 64-bit numbers from the CPU.

The reference is one batch, without groups, computed by the networks and the optimizer of the
learner with 64 bits. ``refer`` fails if any operation silently returns 32 bits. Two things have
32 bits on purpose, because they are data and no computation: the parameters and moments at the
start, together with the constant table of geometry in each network, are the numbers that every
variant starts from. Whole numbers, such as flags and counters, are exact in either type.

A variant may be twice as far from the reference as the learner itself is on the same device, or
``FLOOR`` if that is more. It must also pass the older checks of RinChess: those of values and
gradients between devices, and those of steps of the optimizer for given gradients, which compare
32 bits with 32 bits.
"""

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from rinchess_rl.learning import ChessTransitions, Learner, LearnerState, legal_argmax
from rinchess_rl.learning.targets import negamax_targets
from rinchess_rl.model import ModelInputs
from torch import Tensor
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from update_fixtures import agent_of, fresh_learner, reset
from update_variants import Variant, gradients, installed, successor_values

# `update_fixtures` has added the examples to the path.
from learner_check import CHANGE_TOLERANCE, MOMENT_TOLERANCE, STEPS, relative_error  # isort: skip
from model_check import ABSOLUTE, difference  # isort: skip

FLOOR = 1e-6
"""About eight roundings with 32 bits. Two correct computations can differ by that much even if
one of them happens to be closer to the reference."""
FACTOR = 2
"""How much further from the reference than the learner a variant may be."""
SHARE = 1e-3
"""A tensor counts as at least this large, relative to the largest one of its kind. Otherwise one
that is zero or nearly so would have no scale at all."""

LARGE = 4
"""How much larger the targets of ``with_large_targets`` are."""

KINDS = (
    "values",
    "successors",
    "targets",
    "gradients",
    "online changes",
    "target changes",
    "first moments",
    "second moments",
)
"""What is compared. The last four belong to the state after a complete update."""
COMPARED_BEFORE = KINDS[:4]
"""These also have to pass the older check between devices."""

type Tensors = Mapping[str, Tensor]


class PrecisionError(RuntimeError):
    """The reference would contain numbers that were rounded to 32 bits."""


# 64 bits


class _OnlyDouble(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Fails if an operation returns 32-bit numbers, unless they are whole and thus exact."""

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        found = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(found):
            if (
                isinstance(tensor, Tensor)
                and tensor.is_floating_point()
                and tensor.dtype != torch.float64
                and not bool((tensor == tensor.round()).all())
            ):
                raise PrecisionError(f"{func} returned {tensor.dtype} for the reference")
        return found


@contextmanager
def double_precision() -> Iterator[None]:
    """Let quotients of integers and scales of inputs have 64 bits too, not only parameters."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(before)


def widened(state: LearnerState, network: str) -> Learner[ModelInputs]:
    """Return a learner on the CPU with the same numbers in 64 bits."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)  # The constructor would draw other numbers.
    try:
        learner = fresh_learner(state, network, torch.device("cpu"))
    finally:
        torch.set_default_dtype(before)
    learner.online.double()
    learner.target.double()
    for moments in learner.optimizer.state.values():
        for name in ("exp_avg", "exp_avg_sq"):
            moments[name] = moments[name].double()
    return learner


def widened_rewards(transitions: ChessTransitions) -> ChessTransitions:
    """Return a batch whose targets are computed with 64 bits, because its rewards have them."""
    reward: np.ndarray = transitions.reward.astype(np.float64)
    return replace(transitions, reward=reward)


def with_large_targets(state: LearnerState) -> LearnerState:
    """Return a state whose target network has values beyond 1, so that targets are clamped.

    After a few steps no value is that large, and a missing clamp would not be seen.
    """
    tensors = dict(state.target.tensors)
    last = [name for name in tensors if re.search(r"head\.(value|advantage)\.3\.", name)]
    if len(last) != 4:
        raise ValueError(f"the head has other last layers: {last}")
    for name in last:
        tensors[name] = tensors[name] * LARGE
    return replace(state, target=replace(state.target, tensors=tensors))


# Errors


@dataclass(frozen=True, slots=True)
class Error:
    """How far some tensors are from the reference. Infinite if anything is not finite."""

    absolute: float
    normalized: float

    @property
    def is_finite(self) -> bool:
        """Whether both numbers mean something."""
        return math.isfinite(self.absolute) and math.isfinite(self.normalized)

    def or_worse(self, other: "Error") -> "Error":
        """Return the larger of both numbers."""
        return Error(max(self.absolute, other.absolute), max(self.normalized, other.normalized))


NOTHING = Error(0.0, 0.0)


def largest_error(found: Tensors, expected: Tensors) -> Error:
    """Compare tensors of one kind, each relative to its largest expected number, see ``SHARE``."""
    if found.keys() != expected.keys():
        raise ValueError(f"other tensors: {sorted(found.keys() ^ expected.keys())[:4]}")
    pairs = [(found[name].double(), expected[name].double()) for name in expected]
    pairs = [(one, two) for one, two in pairs if two.numel()]
    if not all(bool(one.isfinite().all() and two.isfinite().all()) for one, two in pairs):
        return Error(math.inf, math.inf)
    sizes = [two.abs().max().item() for _, two in pairs]
    least = SHARE * max(sizes, default=0.0)
    worst = NOTHING
    for (one, two), size in zip(pairs, sizes, strict=True):
        distance = (one - two).abs().max().item()
        scale = max(size, least)
        if distance:
            worst = worst.or_worse(Error(distance, distance / scale if scale else math.inf))
    return worst


def worst_alone(found: Tensors, expected: Tensors) -> tuple[float, str]:
    """Return the largest error of a tensor relative to that tensor alone, and its name.

    Such an error of a tiny tensor is no reason against a variant, but it should be known, because
    AdamW divides by the size of gradients.
    """
    errors = [(0.0, "")]
    for name, tensor in expected.items():
        if tensor.numel():
            one, two = found[name].double(), tensor.double()
            distance, size = (one - two).abs().max().item(), two.abs().max().item()
            if distance:
                errors.append((distance / size if size else math.inf, name))
    return max(errors)


@dataclass(frozen=True, slots=True)
class Flips:
    """Successors for which another action was chosen than by the reference."""

    count: int = 0
    unexplained: int = 0
    """Those whose actions are further apart than errors of the values can explain."""
    gap: float = 0.0
    """The largest distance of the two actions, as a difference of values."""
    target_difference: float = 0.0
    """How much such a choice changes a target at most, as a difference of values."""

    def plus(self, other: "Flips") -> "Flips":
        """Return the flips of two batches."""
        return Flips(
            self.count + other.count,
            self.unexplained + other.unexplained,
            max(self.gap, other.gap),
            max(self.target_difference, other.target_difference),
        )


def compare_choices(choice: Tensor, online: Tensor, target: Tensor, allowed: float) -> Flips:
    """Compare choices with those of the reference, whose values these are.

    ``allowed`` is how wrong a value may be, in the unit of values. Two such values can exchange
    their order if they are less than twice as much apart. Illegal actions must be ``-inf``.
    """
    if not len(choice):
        return Flips()
    best, flipped = online.max(dim=1).values, []
    for row, action in enumerate(choice.tolist()):
        first = int((online[row] == best[row]).nonzero()[0])
        if action != first:
            flipped.append((row, action, first))
    gaps = [(best[row] - online[row, action]).item() for row, action, _ in flipped]
    values = target.clamp(-1, 1)
    changes = [abs((values[r, one] - values[r, two]).item()) for r, one, two in flipped]
    return Flips(
        count=len(flipped),
        unexplained=sum(not gap <= 2 * allowed for gap in gaps),
        gap=max(gaps, default=0.0),
        target_difference=max(changes, default=0.0),
    )


# Outcomes


@dataclass(frozen=True, eq=False)
class Outcome:
    """Everything about one complete update that is compared, on the CPU."""

    numbers: Mapping[str, Tensors]
    """For each of ``KINDS``."""
    choice: Tensor
    online: Tensor
    """The values of successors, ``-inf`` for illegal actions."""
    target: Tensor
    steps: frozenset[float]
    updates: int
    clamped: int
    """How many values of successors are beyond 1."""

    @property
    def gradients(self) -> Tensors:
        """The gradients of all parameters by name."""
        return self.numbers["gradients"]


def _after(state: LearnerState, learner: Learner[ModelInputs]) -> dict[str, Any]:
    """Return what an update has changed, and the moments."""
    after = learner.capture()
    found: dict[str, Any] = {
        f"{part} changes": {
            name: tensor.double() - getattr(state, part).tensors[name].double()
            for name, tensor in getattr(after, part).tensors.items()
        }
        for part in ("online", "target")
    }
    found["first moments"] = after.optimizer.first
    found["second moments"] = after.optimizer.second
    return {
        "numbers": found,
        "steps": frozenset(step.item() for step in after.optimizer.steps.values()),
        "updates": after.updates,
    }


def _masked(online: Tensor, target: Tensor, legal: Tensor) -> tuple[Tensor, Tensor]:
    return tuple(one.masked_fill(~legal, -math.inf).double() for one in (online, target))  # type: ignore[return-value]


def _legal(online: Tensor, target: Tensor) -> dict[str, Tensor]:
    is_legal = online != -math.inf
    return {"online": online[is_legal], "target": target[is_legal]}


def refer(
    state: LearnerState,
    network: str,
    transitions: ChessTransitions,
    choice: Tensor | None = None,
) -> Outcome:
    """Compute one update with 64 bits on the CPU, in one batch.

    ``choice`` are the actions of successors that a variant has chosen. Otherwise the best ones
    are, as in the learner.
    """
    learner = widened(state, network)
    with double_precision(), _OnlyDouble():  # type: ignore[no-untyped-call]
        batch = widened_rewards(transitions).encode(agent_of(learner))
        with torch.no_grad():
            if batch.next_inputs is None or batch.next_legal is None:
                online = target = batch.reward.new_zeros(0, 1)
                legal = online.bool()
            else:
                legal = batch.next_legal
                online, target = (
                    learner.online(batch.next_inputs),
                    learner.target(batch.next_inputs),
                )
            if choice is None:
                choice = legal_argmax(online, legal)
            following = target.gather(1, choice[:, None])[:, 0]
            y = negamax_targets(batch.reward, batch.terminated, batch.truncated, following)
        q = learner.online(batch.inputs)
        played = q.gather(1, batch.action[:, None])[:, 0]
        loss = functional.huber_loss(played, y, delta=learner.config.huber_delta)
        loss.backward()  # type: ignore[no-untyped-call]
        found = {name: p.grad.clone() for name, p in _parameters(learner)}
        learner.apply_gradients(found)
        states = q.detach().masked_fill(~batch.legal, 0).sum(dim=1) / batch.legal.sum(dim=1)
    after = _after(state, learner)
    online, target = _masked(online, target, legal)
    values = {"loss": loss.detach(), "predictions": played.detach(), "state values": states}
    after["numbers"] |= {
        "values": values,
        "successors": _legal(online, target),
        "targets": {"targets": y},
        "gradients": found,
    }
    clamped = int((following.abs() > 1).sum())
    return Outcome(**after, choice=choice, online=online, target=target, clamped=clamped)


def _parameters(learner: Learner[ModelInputs]) -> Iterator[tuple[str, Any]]:
    return learner.online.named_parameters()


def observe(
    variant: Variant,
    learner: Learner[ModelInputs],
    state: LearnerState,
    transitions: ChessTransitions,
) -> Outcome:
    """Compute the same update in the way of a variant, on the device of the learner."""
    reset(learner, state)
    with installed(variant, learner):
        online, target, legal = successor_values(variant, learner, transitions)
        choice = legal_argmax(online, legal).cpu()
        evaluation = gradients(variant, learner, transitions)
        found = {name: p.grad.detach().cpu().clone() for name, p in _parameters(learner)}
        learner.apply_gradients()
    after = _after(state, learner)
    online, target = _masked(online.cpu().double(), target.cpu().double(), legal.cpu())
    values = {
        "loss": torch.tensor(evaluation.loss, dtype=torch.float64),
        "predictions": evaluation.predictions.cpu(),
        "state values": evaluation.state_values.cpu(),
    }
    after["numbers"] |= {
        "values": values,
        "successors": _legal(online, target),
        "targets": {"targets": evaluation.targets.cpu()},
        "gradients": found,
    }
    clamped = evaluation.clamped
    return Outcome(**after, choice=choice, online=online, target=target, clamped=clamped)


def step_errors(
    state: LearnerState,
    learner: Learner[ModelInputs],
    reference: Learner[ModelInputs],
    found: Tensors,
) -> tuple[float, float]:
    """Compare only the optimizer and the target network, for the same gradients.

    This is the comparison of ``learner_check``, whose tolerances are meant for it: ``STEPS``
    steps on the device and by ``reference`` on the CPU, both with 32 bits. The rounding of the
    parameters alone is almost as large as the tolerance, so 64 bits would hide the rest. Returns
    the largest relative errors of changes and of moments.
    """
    for one in (learner, reference):
        reset(one, state)
        for _ in range(STEPS):
            one.apply_gradients(found)
    here, there = (_after(state, one)["numbers"] for one in (learner, reference))

    def worst(*kinds: str) -> float:
        return max(
            relative_error(here[kind][name].double(), tensor.double())
            for kind in kinds
            for name, tensor in there[kind].items()
        )

    return worst("online changes", "target changes"), worst("first moments", "second moments")


# Verdicts


@dataclass(frozen=True, slots=True)
class Compared:
    """The errors of one kind over all batches."""

    found: Error
    baseline: Error
    limit: float
    """Of the normalized error."""


@dataclass(frozen=True)
class Check:
    """Whether a variant may be measured, and how far from the reference it is."""

    reasons: tuple[str, ...]
    """Why it is rejected."""
    errors: Mapping[str, Compared] = field(default_factory=dict)
    devices: float = 0.0
    """The largest difference as a share of what is allowed between two devices."""
    step_change: float = 0.0
    step_moments: float = 0.0
    """The errors of the step alone, see ``step_errors``."""
    choices: Flips = Flips()
    alone: tuple[float, str] = (0.0, "")
    """The gradient with the largest error relative to itself, see ``worst_alone``."""
    has_crashed: bool = False
    """Whether there was an exception instead of a result."""

    @property
    def is_passed(self) -> bool:
        """Whether there is no reason against it."""
        return not self.reasons

    @property
    def flips(self) -> int:
        """How many choices of successors differ."""
        return self.choices.count

    @property
    def unexplained_flips(self) -> int:
        """How many of them are no near-ties."""
        return self.choices.unexplained

    @property
    def flip_gap(self) -> float:
        """The largest distance of two actions that were exchanged."""
        return self.choices.gap


@dataclass
class _Sum:
    """What is known about one variant after some batches."""

    errors: dict[str, Error] = field(default_factory=lambda: dict.fromkeys(KINDS, NOTHING))
    devices: float = 0.0
    change: float = 0.0
    moments: float = 0.0
    problems: list[str] = field(default_factory=list)
    choices: list[tuple[Tensor, Outcome]] = field(default_factory=list)
    choosing: float = 0.0
    """The largest absolute error of the values by which successors are chosen."""
    alone: tuple[float, str] = (0.0, "")

    def add(
        self,
        steps: tuple[float, float],
        found: Outcome,
        best: Outcome,
        refer_to: Callable[[Tensor], Outcome],
    ) -> None:
        """Compare one batch with the reference for the same choices."""
        expected = best if torch.equal(found.choice, best.choice) else refer_to(found.choice)
        for kind in KINDS:
            error = largest_error(found.numbers[kind], expected.numbers[kind])
            self.errors[kind] = self.errors[kind].or_worse(error)
        for kind in COMPARED_BEFORE:
            for name, tensor in expected.numbers[kind].items():
                if tensor.numel():
                    share = difference(found.numbers[kind][name].double(), tensor)[1]
                    self.devices = max(self.devices, share)
        self.change, self.moments = max(self.change, steps[0]), max(self.moments, steps[1])
        if (found.steps, found.updates) != (expected.steps, expected.updates):
            self.problems.append(
                f"{found.updates} updates and steps {sorted(found.steps)}, "
                f"not {expected.updates} and {sorted(expected.steps)}"
            )
        self.alone = max(self.alone, worst_alone(found.gradients, expected.gradients))
        choosing = _legal(found.online, found.online), _legal(expected.online, expected.online)
        self.choosing = max(self.choosing, largest_error(*choosing).absolute)
        # Rounding may move values across the limit, but only those that are close to it.
        values = expected.target.gather(1, expected.choice[:, None]).abs()
        least, most = (int((values > 1 + side * ABSOLUTE).sum()) for side in (1, -1))
        if not least <= found.clamped <= most:
            self.problems.append(f"{found.clamped} clamped values, not {expected.clamped}")
        self.choices.append((found.choice, best))


def _judge(own: _Sum, baseline: _Sum, is_baseline: bool) -> Check:
    reasons = list(own.problems)
    errors = {}
    for kind in KINDS:
        found, usual = own.errors[kind], baseline.errors[kind]
        limit = max(FACTOR * usual.normalized, FLOOR)
        errors[kind] = Compared(found, usual, limit)
        if not found.is_finite:
            reasons.append(f"{kind}: numbers that are not finite, or no scale")
        elif found.normalized > limit:
            reasons.append(f"{kind}: error {found.normalized:.1e} above {limit:.1e}")
    if not own.devices <= 1:
        reasons.append(f"{own.devices:.1%} of what is allowed between devices")
    if not own.change <= CHANGE_TOLERANCE:
        reasons.append(f"changes by the step: error {own.change:.1e} above {CHANGE_TOLERANCE}")
    if not own.moments <= MOMENT_TOLERANCE:
        reasons.append(f"moments of the step: error {own.moments:.1e} above {MOMENT_TOLERANCE}")

    # The gate of the successors in the unit of values. The learner itself has the older one.
    allowed = ABSOLUTE if is_baseline else max(FACTOR * baseline.choosing, FLOOR)
    flips = Flips()
    for choice, best in own.choices:
        flips = flips.plus(compare_choices(choice, best.online, best.target, allowed))
    if flips.unexplained:
        reasons.append(
            f"{flips.unexplained} other choices of successors without a near-tie, "
            f"up to {flips.gap:.1e} apart where {2 * allowed:.1e} is allowed"
        )
    return Check(tuple(reasons), errors, own.devices, own.change, own.moments, flips, own.alone)


def verify(
    variants: Iterable[Variant],
    state: LearnerState,
    network: str,
    batches: Sequence[ChessTransitions],
    device: torch.device,
) -> dict[str, Check]:
    """Compare complete updates of variants with 64 bits. ``baseline`` must be the first.

    The first batch is computed once more ``with_large_targets``. An exception only rejects the
    variant that raised it, whatever it is.
    """
    variants = list(variants)
    if not variants or variants[0].name != "baseline":
        raise ValueError("the first variant must be the baseline")
    learner = fresh_learner(state, network, device)
    usual = fresh_learner(state, network, torch.device("cpu"))
    sums = {variant.name: _Sum() for variant in variants}
    failed: dict[str, str] = {}
    cases = [(state, one) for one in batches] + [(with_large_targets(state), batches[0])]
    for start, transitions in cases:
        best = refer(start, network, transitions)

        def refer_to(
            choice: Tensor, start: LearnerState = start, batch: ChessTransitions = transitions
        ) -> Outcome:
            return refer(start, network, batch, choice)

        for variant in variants:
            if variant.name in failed:
                continue
            try:
                found = observe(variant, learner, start, transitions)
                steps = step_errors(start, learner, usual, found.gradients)
                sums[variant.name].add(steps, found, best, refer_to)
            except Exception as error:
                failed[variant.name] = f"{type(error).__name__}: {error}"
                learner = fresh_learner(state, network, device)
    if "baseline" in failed:
        why = f"the baseline failed: {failed['baseline']}"
        return {name: Check((failed.get(name, why),), has_crashed=name in failed) for name in sums}
    return {
        name: Check((failed[name],), has_crashed=True)
        if name in failed
        else _judge(own, sums["baseline"], name == "baseline")
        for name, own in sums.items()
    }
