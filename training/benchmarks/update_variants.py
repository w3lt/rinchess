"""Experimental ways to compute one update. Only benchmarks use them, and nothing trains so.

All of them return the numbers of ``Learner.compute_gradients`` except for rounding. The rows of
a batch never see each other in the networks, so they can be computed in groups, and the padding
of a group only has to reach its own largest position. One batch remains one batch: its loss is
divided by all of its rows, and its gradients are clipped and used once.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from types import MappingProxyType, MethodType
from typing import Any, Literal, get_args

import numpy as np
import torch
from numpy.typing import NDArray
from rinchess_rl import Observation
from rinchess_rl.learning import (
    Agent,
    ChessTransitions,
    Learner,
    NonfiniteError,
    TransitionBatch,
    negamax_targets,
    select_values,
    take_rows,
)
from rinchess_rl.learning.learner import Evaluation, _Buffers
from rinchess_rl.learning.targets import require_finite
from rinchess_rl.model import ModelInputs
from rinchess_rl.model.layers import Read, join_heads, split_heads
from torch import Tensor, nn
from torch.nn import functional

type Kind = Literal["control", "split-full", "split", "preset"]
KINDS: tuple[Kind, ...] = get_args(Kind.__value__)
"""How to group a batch: not at all, into halves with the padding of the whole batch, into halves
with their own padding, or into two groups from a small set of shapes."""

PRESET_ROWS, PRESET_PIECES, PRESET_ACTIONS = 8, 4, 8
"""The sizes of the groups of ``preset`` are multiples of these."""

NO_SQUARE = 64
_PER_ACTION = {
    "from_square": NO_SQUARE,
    "to_square": NO_SQUARE,
    "promotion": 0,
    "action_kind": 0,
    "claim_rule": 0,
    "legal_mask": False,
}
"""What stands in the arrays of an observation where there is no action."""


@dataclass(frozen=True, slots=True)
class Group:
    """Some neighboring rows of an ordered batch, and the shapes in which they are computed."""

    rows: slice
    following: slice
    """The successors of these rows, which only games that go on have."""
    pieces: int
    actions: int
    next_pieces: int
    next_actions: int


@dataclass(frozen=True, slots=True, eq=False)
class Plan:
    """In which order the rows of a batch are computed, and in which groups."""

    order: NDArray[np.int64]
    groups: tuple[Group, ...]
    action_step: int = 1
    """The whole batch is padded to a multiple of this many actions."""


def up(number: int, step: int) -> int:
    """Return the next multiple of a step."""
    return -(-number // step) * step


def arrange(
    transitions: ChessTransitions,
    cuts: Sequence[int],
    *,
    is_full: bool = False,
    piece_step: int = 1,
    action_step: int = 1,
) -> Plan:
    """Order the rows by their pieces, stably, and cut them into groups before these rows.

    ``is_full`` keeps the padding of the whole batch.
    """
    before = (transitions.before.pieces > 0).sum(axis=1)
    order = np.argsort(before, kind="stable")
    live = ~transitions.terminated[order]
    pieces, actions = before[order], transitions.before.action_count[order]
    next_pieces = (transitions.after.pieces > 0).sum(axis=1)[order][live]
    next_actions = transitions.after.action_count[order][live]
    starts = np.concatenate([[0], np.cumsum(live)])

    def width(counts: NDArray[Any], part: slice, step: int) -> int:
        if part.start == part.stop:
            return 0
        return up(int(counts[slice(None) if is_full else part].max()), step)

    groups = []
    for start, stop in zip((0, *cuts), (*cuts, len(order)), strict=True):
        rows = slice(start, stop)
        following = slice(int(starts[start]), int(starts[stop]))
        if following.start == following.stop:
            following = slice(0, 0)
        groups.append(
            Group(
                rows=rows,
                following=following,
                pieces=width(pieces, rows, piece_step),
                actions=width(actions, rows, action_step),
                next_pieces=width(next_pieces, following, piece_step),
                next_actions=width(next_actions, following, action_step),
            )
        )
    return Plan(order, tuple(groups), action_step)


def plan(transitions: ChessTransitions, kind: Kind) -> Plan:
    """Choose the groups of a batch."""
    count = len(transitions.action)
    if kind == "control" or count < 2:
        return arrange(transitions, ())
    if kind != "preset":
        return arrange(transitions, (count // 2,), is_full=kind == "split-full")
    counts = np.sort((transitions.before.pieces > 0).sum(axis=1))
    pieces = [up(int(one), PRESET_PIECES) for one in counts]
    costs = {
        size: size * pieces[size - 1] ** 2 + (count - size) * pieces[-1] ** 2
        for size in range(PRESET_ROWS, count, PRESET_ROWS)
    }
    best = min(costs, key=lambda size: costs[size], default=0)
    # Without any saving, a second group would only cost.
    cuts = (best,) if costs and costs[best] < count * pieces[-1] ** 2 else ()
    return arrange(transitions, cuts, piece_step=PRESET_PIECES, action_step=PRESET_ACTIONS)


# Inputs


def reorder(transitions: ChessTransitions, order: NDArray[np.int64]) -> ChessTransitions:
    """Return some rows of a batch in this order."""
    values: dict[str, Any] = {}
    for field in fields(transitions):
        value = getattr(transitions, field.name)
        if isinstance(value, Observation):
            values[field.name] = take_rows(value, order)
        else:
            values[field.name] = value[order] if isinstance(value, np.ndarray) else value
    return ChessTransitions(**values)


def pad_actions(observation: Observation, step: int) -> Observation:
    """Add places for actions until there is a multiple of ``step``."""
    missing = up(observation.legal_mask.shape[1], step) - observation.legal_mask.shape[1]
    if not missing:
        return observation
    padded: dict[str, Any] = {
        name: np.pad(getattr(observation, name), ((0, 0), (0, missing)), constant_values=nothing)
        for name, nothing in _PER_ACTION.items()
    }
    return replace(observation, **padded)


def encode(
    transitions: ChessTransitions, chosen: Plan, agent: Agent
) -> TransitionBatch[ModelInputs]:
    """Prepare the ordered batch as a whole, with the checks of ``ChessTransitions.encode``."""
    ordered = reorder(transitions, chosen.order)
    if chosen.action_step == 1:
        return ordered.encode(agent)
    ordered._check()
    device = next(agent.parameters()).device
    before = pad_actions(ordered.before, chosen.action_step)
    inputs = agent.prepare(before, perspective=ordered.perspective)
    following = None
    if len(live := np.flatnonzero(~ordered.terminated)):
        after = pad_actions(take_rows(ordered.after, live), chosen.action_step)
        following = agent.prepare(after, perspective=ordered.perspective)
    action, reward, terminated, truncated = (
        torch.from_numpy(getattr(ordered, name)).to(device)
        for name in ("action", "reward", "terminated", "truncated")
    )
    return TransitionBatch(
        inputs=inputs,
        legal=inputs.legal_mask,
        action=action,
        reward=reward,
        terminated=terminated,
        truncated=truncated,
        next_inputs=following,
        next_legal=None if following is None else following.legal_mask,
    )


def cut(inputs: ModelInputs, rows: slice, pieces: int, actions: int) -> ModelInputs:
    """Return some rows with less padding, or with more places for pieces.

    The number of a square without a piece is the number of all places, so it changes too.
    """
    width = inputs.piece_mask.shape[1]
    more = max(pieces - width, 0)
    values: dict[str, Any] = {}
    for field in fields(inputs):
        tensor = getattr(inputs, field.name)
        if tensor is None:
            values[field.name] = None
            continue
        tensor = tensor[rows]
        if field.name in _PER_ACTION:
            tensor = tensor[:, :actions]
        elif field.name in ("piece_square", "piece_mask", "piece_to_square"):
            sides = (0, 0) * (tensor.dim() - 2) + (0, more)
            tensor = functional.pad(tensor[:, :pieces], sides)
        elif field.name == "piece_to_piece":
            tensor = functional.pad(tensor[:, :pieces, :pieces], (0, 0, 0, more, 0, more))
        elif field.name == "piece_slot":
            tensor = tensor.masked_fill(tensor >= min(pieces, width), pieces)
        values[field.name] = tensor.contiguous()
    return ModelInputs(**values)


# Updates


def grouped_gradients(
    learner: Learner[ModelInputs], transitions: ChessTransitions, chosen: Plan
) -> Evaluation:
    """Compute the loss and its gradients in groups, like ``Learner.compute_gradients``.

    ``Learner.apply_gradients`` comes next. All targets are computed and checked before the first
    gradient. If anything fails, no gradient is left. The results have the order of the batch.
    """
    learner._require_valid()
    learner._discard()
    buffers = _Buffers(learner._online, learner._target)
    try:
        batch = encode(transitions, chosen, _agent(learner))
        found = _evaluate(learner, batch, chosen)
        learner._pending = buffers
    except BaseException:
        learner._reject(buffers)
        raise
    return found


def _agent(learner: Learner[ModelInputs]) -> Agent:
    online = learner.online
    assert isinstance(online, Agent)
    return online


@torch.no_grad()
def _following(
    learner: Learner[ModelInputs], batch: TransitionBatch[ModelInputs], chosen: Plan
) -> Tensor:
    found = []
    for group in chosen.groups:
        if group.following.start == group.following.stop:
            continue
        assert batch.next_inputs is not None
        inputs = cut(batch.next_inputs, group.following, group.next_pieces, group.next_actions)
        online, target = learner._online(inputs), learner._target(inputs)
        found.append(select_values(online, target, inputs.legal_mask))
    return torch.cat(found) if found else batch.reward.new_zeros(0)


def _evaluate(
    learner: Learner[ModelInputs], batch: TransitionBatch[ModelInputs], chosen: Plan
) -> Evaluation:
    following = _following(learner, batch, chosen)
    targets = negamax_targets(batch.reward, batch.terminated, batch.truncated, following)
    count = len(batch.action)
    total, predictions, state_values = 0.0, [], []
    for group in chosen.groups:
        inputs = cut(batch.inputs, group.rows, group.pieces, group.actions)
        legal = inputs.legal_mask
        q = learner._online(inputs)
        require_finite(q, legal, "online network, current states")
        played = q.gather(1, batch.action[group.rows, None])[:, 0]
        # The mean over all rows of the batch and not over those of the group.
        loss = (
            functional.huber_loss(
                played, targets[group.rows], reduction="sum", delta=learner.config.huber_delta
            )
            / count
        )
        if not math.isfinite(value := loss.item()):
            raise NonfiniteError(f"the loss is {value}")
        loss.backward()  # type: ignore[no-untyped-call]
        total += value
        predictions.append(played.detach())
        state_values.append(q.detach().masked_fill(~legal, 0).sum(dim=1) / legal.sum(dim=1))
    back = torch.from_numpy(np.argsort(chosen.order, kind="stable")).to(targets.device)
    return Evaluation(
        loss=total,
        predictions=torch.cat(predictions)[back],
        targets=targets[back],
        clamped=int((following.abs() > 1).sum()),
        state_values=torch.cat(state_values)[back],
    )


# Attention to the global tokens


def explicit_attend(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Return what ``scaled_dot_product_attention`` does without a mask, step by step.

    The kernels of ``mps`` for that function compute with blocks of 32 keys and 32 numbers for
    each head. There are only four global tokens, and heads have at most eight numbers.
    """
    scale = 1 / math.sqrt(query.shape[-1])
    return ((query * scale) @ key.mT).softmax(dim=-1) @ value


GLOBAL_READS = (
    ".edge_update.feedback.attention",
    ".piece_feedback.attention",
    ".square_feedback.attention",
    ".reads.globals",
)
"""How the names of the layers end in which many queries read the global tokens."""


def _read_explicitly(
    self: Read,
    query: Tensor,
    source: tuple[Tensor, Tensor],
    mask: Tensor | None,
    bias: Tensor | None = None,
) -> Tensor:
    if mask is not None or bias is not None:
        raise ValueError("all global tokens exist, and none has a bias")
    return join_heads(explicit_attend(split_heads(self.query(query), self.heads), *source))


@contextmanager
def explicit_global_reads(*networks: nn.Module) -> Iterator[list[int]]:
    """Let these networks read global tokens with ``explicit_attend`` until the end.

    Gives the number of layers that were changed in each of them.
    """
    changed: list[list[nn.Module]] = [
        [
            module
            for name, module in network.named_modules()
            if isinstance(module, Read) and name.endswith(GLOBAL_READS)
        ]
        for network in networks
    ]
    try:
        for modules in changed:
            for module in modules:
                module.read = MethodType(_read_explicitly, module)  # type: ignore[assignment]
        yield [len(modules) for modules in changed]
    finally:
        for modules in changed:
            for module in modules:
                vars(module).pop("read", None)


# What is measured


@dataclass(frozen=True, slots=True)
class Variant:
    """One way to compute an update."""

    name: str
    kind: Kind | None = None
    """How rows are grouped, or ``None`` for the code of the learner."""
    is_explicit: bool = False


VARIANTS: Mapping[str, Variant] = MappingProxyType(
    {
        one.name: one
        for one in (
            Variant("baseline"),
            *(Variant(kind, kind) for kind in KINDS),
            Variant("explicit", is_explicit=True),
        )
    }
)


@contextmanager
def installed(variant: Variant, learner: Learner[ModelInputs]) -> Iterator[None]:
    """Prepare the networks of a learner for a variant until the end."""
    if not variant.is_explicit:
        yield
        return
    with explicit_global_reads(learner.online, learner.target) as counts:
        if 0 in counts:
            raise RuntimeError("there is no layer that reads global tokens")
        yield


def gradients(
    variant: Variant, learner: Learner[ModelInputs], transitions: ChessTransitions
) -> Evaluation:
    """Turn drawn transitions into gradients, with everything that this needs."""
    if variant.kind is None:
        return learner.compute_gradients(transitions.encode(_agent(learner)))
    return grouped_gradients(learner, transitions, plan(transitions, variant.kind))


def update(
    variant: Variant, learner: Learner[ModelInputs], transitions: ChessTransitions
) -> Evaluation:
    """Make one complete update from drawn transitions."""
    if variant.kind is None:
        return learner.update(transitions.encode(_agent(learner)))
    found = gradients(variant, learner, transitions)
    try:
        learner.apply_gradients()
    except BaseException:
        learner._reject(learner._pending)
        raise
    return found


@torch.no_grad()
def successor_values(
    variant: Variant, learner: Learner[ModelInputs], transitions: ChessTransitions
) -> tuple[Tensor, Tensor, Tensor]:
    """Return what both networks say about all successors, and which actions are legal.

    These are the numbers from which the variant chooses its targets, for checks. They have the
    order of the games that go on.
    """
    chosen = plan(transitions, variant.kind or "control")
    batch = encode(transitions, chosen, _agent(learner))
    if batch.next_inputs is None:
        nothing = batch.reward.new_zeros(0, 1)
        return nothing, nothing, nothing.bool()
    width = int(transitions.after.action_count[~transitions.terminated].max())
    parts = []
    for group in chosen.groups:
        if group.following.start == group.following.stop:
            continue
        inputs = cut(batch.next_inputs, group.following, group.next_pieces, group.next_actions)
        found = learner.online(inputs), learner.target(inputs), inputs.legal_mask
        parts.append([functional.pad(one, (0, width - one.shape[1])) for one in found])
    live = np.flatnonzero(~transitions.terminated[chosen.order])
    back = torch.from_numpy(np.argsort(chosen.order[live])).to(batch.reward.device)
    online, target, legal = (torch.cat(one)[back] for one in zip(*parts, strict=True))
    return online, target, legal
