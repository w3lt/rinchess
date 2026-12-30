"""One learner: two networks, an optimizer, and the order of an update.

The learner knows no chess. A network is any module that turns a batch of inputs into values
``[B, M]``, so that exact games can test the same code that learns chess.
"""

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from rinchess_rl.learning.state import (
    LearnerState,
    capture_network,
    capture_optimizer,
    check_network,
    check_optimizer,
    differences,
    plain_options,
    restore_network,
    restore_optimizer,
)
from rinchess_rl.learning.targets import (
    NonfiniteError,
    negamax_targets,
    require_finite,
    select_values,
)
from rinchess_rl.model.validity import Mark, invalid_reason, mark_invalid, mark_valid, require_valid
from rinchess_rl.strict import StateError


class LearnerInvalidError(RuntimeError):
    """A step left the learner in an unknown state. It has to be replaced."""


@dataclass(frozen=True, slots=True, kw_only=True)
class LearnerConfig:
    """How to learn. The defaults are the pilot values of phase IV-C.

    There is no option for a discount or for rewards along the way: a value is the expected
    result of the game.
    """

    first_rate: float = 3e-5
    """The learning rate of update 1."""
    last_rate: float = 3e-4
    """The learning rate of update ``warmup`` and all later ones."""
    warmup: int = 500
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    weight_decay: float = 0.01
    """Applies to all trainable parameters alike, also to biases and normalization."""
    gradient_limit: float = 1.0
    """The largest norm of all gradients together."""
    huber_delta: float = 1.0
    polyak: float = 0.005
    """The share of the online network in the target network after each update."""

    def __post_init__(self) -> None:
        """Reject what is out of range."""
        for name in ("first_rate", "last_rate", "epsilon", "gradient_limit", "huber_delta"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite, not {value!r}")
        if self.warmup < 1:
            raise ValueError(f"warmup must be at least 1, not {self.warmup!r}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0):
            raise ValueError(f"weight_decay must not be negative, not {self.weight_decay!r}")
        if not 0 < self.polyak <= 1:
            raise ValueError(f"polyak must be above 0 and at most 1, not {self.polyak!r}")

    def learning_rate(self, update: int) -> float:
        """Return the rate of an update. The first one has the number 1."""
        if update < 1:
            raise ValueError(f"updates are counted from 1, not {update}")
        if update >= self.warmup:
            return self.last_rate
        share = (update - 1) / (self.warmup - 1)
        return self.first_rate + share * (self.last_rate - self.first_rate)


@dataclass(frozen=True, slots=True, eq=False)
class TransitionBatch[Inputs]:
    """``B`` moves, seen by those who made them, and ``N`` successors.

    Successors exist for all rows that are not terminated, in the same order, and belong to
    the player who is then to move. A truncated row has one too: the last observation before
    the reset.
    """

    inputs: Inputs
    legal: Tensor
    """``[B, M]`` bool."""
    action: Tensor
    """``[B]`` int64: what was played, an index of ``legal``."""
    reward: Tensor
    """``[B]`` float: 1, 0, or -1 for the player who moved, and 0 unless terminated."""
    terminated: Tensor
    """``[B]`` bool: the game is over by its rules."""
    truncated: Tensor
    """``[B]`` bool: the game was cut off. That says nothing about its result."""
    next_inputs: Inputs | None
    """``None`` if all rows are terminated."""
    next_legal: Tensor | None
    """``[N, M']`` bool."""

    def __post_init__(self) -> None:
        """Raise ``ValueError`` if the parts contradict each other."""
        rows = len(self.action)
        if rows == 0:
            raise ValueError("a batch needs at least one transition")
        flat = (self.action, self.reward, self.terminated, self.truncated)
        if any(tensor.shape != (rows,) for tensor in flat) or self.legal.shape[0] != rows:
            shapes = [tuple(tensor.shape) for tensor in (self.legal, *flat)]
            raise ValueError(f"the parts of a batch have different shapes: {shapes}")
        if bool((self.terminated & self.truncated).any()):
            raise ValueError("a transition cannot be both terminated and truncated")
        width = self.legal.shape[1]
        if bool(((self.action < 0) | (self.action >= width)).any()):
            raise ValueError(f"an action is out of the range of {width} candidates")
        if not bool(self.legal.gather(1, self.action[:, None]).all()):
            raise ValueError("an action that was played is illegal")
        if bool(((self.reward != 0) & ~self.terminated).any()):
            raise ValueError("only the end of a game has rewards")
        if not bool(((self.reward == 0) | (self.reward.abs() == 1)).all()):
            raise ValueError("a reward must be -1, 0, or 1")
        live = int((~self.terminated).sum())
        found = 0 if self.next_legal is None else len(self.next_legal)
        if live and (self.next_inputs is None or self.next_legal is None):
            raise ValueError(f"{live} rows need a successor")
        if live != found or (not live and self.next_inputs is not None):
            raise ValueError(f"there are {live} live rows but {found} successors")


@dataclass(frozen=True, eq=False)
class Evaluation:
    """What a batch says about the online network, before anything changes."""

    loss: float
    predictions: Tensor
    """``[B]``: the values of what was played."""
    targets: Tensor
    """``[B]``."""
    clamped: int
    """How many targets were beyond a win or a loss."""
    state_values: Tensor
    """``[B]``: the mean of all legal values, which is V of the dueling head."""


@dataclass(frozen=True)
class Step:
    """What the optimizer did."""

    update: int
    """The number of this update, from 1."""
    learning_rate: float
    gradient_norm: float
    """The norm of all gradients before clipping."""


@dataclass(frozen=True, eq=False)
class UpdateReport(Evaluation, Step):
    """Both parts of an update."""


class _Buffers:
    """The buffers of some networks at one moment, to undo what forward passes do to them.

    Parameters are not copied, because no supported network changes them in a forward pass.
    """

    def __init__(self, *networks: nn.Module) -> None:
        self._saved = [
            (network.get_submodule(path.rpartition(".")[0]), path.rpartition(".")[2], tensor)
            for network in networks
            for path, tensor in network.named_buffers(remove_duplicate=False)
        ]
        self._copies = [tensor.clone() for _, _, tensor in self._saved]

    @torch.no_grad()
    def restore(self) -> None:
        """Put the same tensors back, with their old numbers."""
        for (owner, name, tensor), saved in zip(self._saved, self._copies, strict=True):
            tensor.copy_(saved)
            setattr(owner, name, tensor)


class Learner[Inputs]:
    """Trains one network from transitions, whoever chose the moves.

    Both networks belong to this learner and are used for both players. A batch with numbers
    that are not finite raises ``NonfiniteError`` before the optimizer runs and changes
    nothing. If the step itself breaks a number or is interrupted, the state is unknown, and
    every later use raises ``LearnerInvalidError``.

    From then on, all modules of both networks are marked, so agents refuse to work, whoever
    holds them. An ``nn.Module`` that does not look for the mark cannot be stopped.
    """

    def __init__(self, online: nn.Module, config: LearnerConfig | None = None) -> None:
        """Train a network, which is not copied. Move it to its device before."""
        require_valid(*online.modules())
        self.config = config or LearnerConfig()
        self.updates = 0
        """The number of successful updates."""
        self._damage: Mark | None = None
        self._pending: _Buffers | None = None
        """There are gradients of a completed computation that were not used yet. These are the
        buffers from before it."""
        self._online = online
        self._target = copy.deepcopy(online).requires_grad_(False)
        self._modules = [*self._online.modules(), *self._target.modules()]
        self._trainable = {
            name: parameter
            for name, parameter in online.named_parameters()
            if parameter.requires_grad
        }
        self.optimizer = torch.optim.AdamW(
            self._trainable.values(),
            lr=self.config.learning_rate(1),
            betas=self.config.betas,
            eps=self.config.epsilon,
            weight_decay=self.config.weight_decay,
        )

    @property
    def online(self) -> nn.Module:
        """The network that learns."""
        self._require_valid()
        return self._online

    @property
    def target(self) -> nn.Module:
        """The network that follows slowly and provides values for targets."""
        self._require_valid()
        return self._target

    def capture(self) -> LearnerState:
        """Return a copy of everything that later updates depend on, on the CPU.

        Raises ``StateError`` while gradients wait to be applied, because they are not a part of
        it, and ``LearnerInvalidError`` if the state is unknown.
        """
        self._require_valid()
        parameters = [*self._online.parameters(), *self._target.parameters()]
        if self._pending is not None or any(one.grad is not None for one in parameters):
            raise StateError("there are gradients that were not applied")
        if any(one.requires_grad for one in self._target.parameters()):
            raise StateError("the target network must not be trainable")
        return LearnerState(
            updates=self.updates,
            online=capture_network(self._online),
            target=capture_network(self._target),
            optimizer=capture_optimizer(self.optimizer, self._trainable, self.updates),
        )

    def restore(self, state: LearnerState) -> None:
        """Continue from the result of ``capture``. Only a new learner can do that.

        Both networks get their own tensors. Raises ``StateError`` before anything changes if the
        state does not fit. If the copy itself fails, the learner stays invalid.
        """
        self._require_valid()
        if self.updates or self.optimizer.state or self._pending is not None:
            raise StateError("only a new learner can be restored")
        if type(state.updates) is not int or state.updates < 0:
            raise StateError(f"there cannot be {state.updates!r} updates")
        self._load(state)

    def advance(self, state: LearnerState, updates: int) -> None:
        """Take over the state that a copy of this learner reached with so many more updates.

        Both networks stay the same objects, so whoever refers to one sees its new numbers. Raises
        ``StateError`` before anything changes if the state does not fit. If the copy itself
        fails, the learner stays invalid.
        """
        self._require_valid()
        if self._pending is not None:
            raise StateError("there are gradients that were not applied")
        if type(updates) is not int or updates < 1:
            raise StateError(f"there cannot be {updates!r} more updates")
        if type(state.updates) is not int or state.updates != self.updates + updates:
            raise StateError(
                f"the state has {state.updates!r} updates, not {self.updates} and {updates} more"
            )
        self._load(state)

    def _load(self, state: LearnerState) -> None:
        # Agents do not show their tensors while they are blocked, so this comes first.
        online = check_network(self._online, state.online, "online network")
        target = check_network(self._target, state.target, "target network")
        # The rate of the last update is still in the group. The next one replaces it.
        rate = self.config.learning_rate(max(state.updates, 1))
        options = plain_options(self.optimizer.param_groups[0]) | {"lr": rate}
        check_optimizer(state.optimizer, self.optimizer, self._trainable, state.updates, options)

        self._block("restoring a state was not completed")
        restore_network(self._online, online, state.online)
        restore_network(self._target, target, state.target)
        restore_optimizer(self.optimizer, state.optimizer)
        self.updates = state.updates
        self._release()
        if wrong := differences(self.capture(), state):
            self._block(f"the restored state differs: {wrong[:4]}")
            raise StateError(f"the device did not keep the restored state: {wrong[:4]}")

    def update(self, batch: TransitionBatch[Inputs]) -> UpdateReport:
        """Learn from one batch."""
        try:
            found = self.compute_gradients(batch)
            step = self.apply_gradients()
        except BaseException:
            self._reject(self._pending)
            raise
        return UpdateReport(
            update=step.update,
            learning_rate=step.learning_rate,
            gradient_norm=step.gradient_norm,
            loss=found.loss,
            predictions=found.predictions,
            targets=found.targets,
            clamped=found.clamped,
            state_values=found.state_values,
        )

    def compute_gradients(self, batch: TransitionBatch[Inputs]) -> Evaluation:
        """Compute the loss and its gradients, which replace earlier ones.

        If this fails or is interrupted, there is nothing that could be applied, and the buffers
        of both networks are as before.
        """
        self._require_valid()
        self._discard()
        buffers = _Buffers(self._online, self._target)
        try:
            found = self._evaluate(batch)
            self._pending = buffers
        except BaseException:
            self._reject(buffers)
            raise
        return found

    def _evaluate(self, batch: TransitionBatch[Inputs]) -> Evaluation:
        following = self._following(batch)
        targets = negamax_targets(batch.reward, batch.terminated, batch.truncated, following)
        q = self._online(batch.inputs)
        # The loss only shows what was played.
        require_finite(q, batch.legal, "online network, current states")
        predictions = q.gather(1, batch.action[:, None])[:, 0]
        loss = functional.huber_loss(predictions, targets, delta=self.config.huber_delta)
        if not math.isfinite(value := loss.item()):
            raise NonfiniteError(f"the loss is {value}")
        loss.backward()  # type: ignore[no-untyped-call]
        legal_sum = q.detach().masked_fill(~batch.legal, 0).sum(dim=1)
        return Evaluation(
            loss=value,
            predictions=predictions.detach(),
            targets=targets,
            clamped=int((following.abs() > 1).sum()),
            state_values=legal_sum / batch.legal.sum(dim=1),
        )

    def apply_gradients(self, gradients: Mapping[str, Tensor] | None = None) -> Step:
        """Clip the gradients, step, and let the target network follow.

        Uses the gradients of the last ``compute_gradients``, if it was completed, and only
        once. Others can be given by the names of all trainable parameters, to compare the steps
        of two devices for exactly the same gradients. Whatever happens, the computed gradients
        are used up.
        """
        self._require_valid()
        pending, self._pending = self._pending, None
        try:
            if gradients is not None:
                self._inject(gradients)
            elif pending is None:
                raise RuntimeError("there are no completed gradients; compute them first")
            total = nn.utils.get_total_norm(
                [p.grad for p in self._trainable.values() if p.grad is not None]
            )
            if not math.isfinite(norm := total.item()):
                raise NonfiniteError(f"the norm of the gradients is {norm}")
            limit = self.config.gradient_limit
            nn.utils.clip_grads_with_norm_(self._trainable.values(), limit, total)
            pairs = self._pairs()  # Agents do not show their state during a step.
        except BaseException:
            self._reject(pending)
            raise

        # Until everything has changed and is known to be finite, any error or interruption
        # leaves a state that must not be used.
        self._block("a step was not completed")
        rate = self.config.learning_rate(self.updates + 1)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.step()
        self._require_finite_state()
        self._follow(pairs)
        self._discard()
        self.updates += 1
        self._release()
        return Step(update=self.updates, learning_rate=rate, gradient_norm=norm)

    def _require_valid(self) -> None:
        reason = self._damage.reason if self._damage else invalid_reason(self._modules)
        if reason is not None:
            raise LearnerInvalidError(f"this learner cannot be used any more: {reason}")

    def _block(self, reason: str) -> None:
        """Make this learner and its networks invalid until ``_release``."""
        if self._damage is None:
            self._damage = Mark(reason)
        self._damage.reason = reason
        mark_invalid(self._modules, self._damage)

    def _release(self) -> None:
        """Take back what this learner has blocked, but nothing that another one has."""
        if self._damage is not None:
            mark_valid(self._modules, self._damage)
        self._damage = None

    def _discard(self) -> None:
        """Forget all gradients, so that nothing can be applied."""
        self._pending = None
        self.optimizer.zero_grad(set_to_none=True)

    def _reject(self, buffers: _Buffers | None) -> None:
        """Forget all gradients and what the forward passes did to buffers."""
        self._discard()
        if buffers is not None:
            self._block("restoring the buffers after a rejected step was interrupted")
            buffers.restore()
            self._release()

    @torch.no_grad()
    def _following(self, batch: TransitionBatch[Inputs]) -> Tensor:
        """Return the values of all successors, for those who are to move there."""
        if batch.next_inputs is None or batch.next_legal is None:
            return batch.reward.new_zeros(0)
        online, target = self._online(batch.next_inputs), self._target(batch.next_inputs)
        return select_values(online, target, batch.next_legal)

    def _inject(self, gradients: Mapping[str, Tensor]) -> None:
        if gradients.keys() != self._trainable.keys():
            names = sorted(gradients.keys() ^ self._trainable.keys())
            raise ValueError(f"unknown or missing gradients: {names}")
        for name, parameter in self._trainable.items():
            if gradients[name].shape != parameter.shape:
                raise ValueError(f"the gradient of {name} has the wrong shape")
        for name, parameter in self._trainable.items():
            parameter.grad = gradients[name].to(parameter, copy=True)

    def _require_finite_state(self) -> None:
        tensors: list[Tensor] = list(self._trainable.values())
        for state in self.optimizer.state.values():
            tensors += [value for value in state.values() if isinstance(value, Tensor)]
        # Joined, because a small operation for each tensor takes long on a GPU. AdamW counts its
        # steps on the CPU, whatever the device of the parameters is.
        groups: dict[tuple[torch.device, torch.dtype], list[Tensor]] = {}
        for tensor in tensors:
            groups.setdefault((tensor.device, tensor.dtype), []).append(tensor.detach().flatten())
        for group in groups.values():
            if not bool(torch.cat(group).isfinite().all()):
                reason = "parameters or moments were not finite after the step"
                self._block(reason)
                raise NonfiniteError(reason)

    def _pairs(self) -> list[tuple[Tensor, Tensor]]:
        """Return each tensor of the target network once, with the one that it follows.

        A tensor can have several names, for example if two layers share a weight.
        """
        source = self._online.state_dict(keep_vars=True)
        followers = self._target.state_dict(keep_vars=True)
        return list({id(old): (old, source[name]) for name, old in followers.items()}.values())

    @torch.no_grad()
    def _follow(self, pairs: list[tuple[Tensor, Tensor]]) -> None:
        """Move the target network by a small share, and copy what only counts."""
        share = self.config.polyak
        for old, new in pairs:
            if old.is_floating_point():
                old.mul_(1 - share).add_(new, alpha=share)
            else:
                old.copy_(new)
