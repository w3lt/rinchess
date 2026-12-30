"""Everything that a learner needs to go on, as names and independent tensors on the CPU.

A ``state_dict`` of an optimizer names parameters by numbers, says nothing about tied tensors,
and hides buffers that are not persistent. Here every tensor has the name of its parameter, a
tied tensor is stored once, and buffers that a constructor derives are represented by a hash,
so that a changed derivation is noticed. ``Learner.capture`` and ``Learner.restore`` use this.
"""

import hashlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from rinchess_rl.strict import StateError

OPTIMIZER = "AdamW"
"""The only optimizer of a learner, and the names of its moments below."""


@dataclass(frozen=True, slots=True, eq=False)
class NetworkState:
    """One network. Its class and its configuration are known elsewhere."""

    tensors: Mapping[str, Tensor]
    """Parameters and persistent buffers, each tensor once, under the first of its names."""
    ties: Mapping[str, str]
    """Every further name of a tensor, and the one that is in ``tensors``."""
    evaluating: tuple[str, ...]
    """The modules that are not in training mode."""
    derived: Mapping[str, str]
    """Hashes of the buffers that are not persistent. A constructor has to make them again."""


@dataclass(frozen=True, slots=True, eq=False)
class OptimizerState:
    """The state of ``AdamW`` with one group."""

    names: tuple[str, ...]
    """The trainable parameters in the order of the group."""
    options: Mapping[str, Any]
    """All options of the group as plain data, also those without any effect."""
    steps: Mapping[str, Tensor]
    """How many steps each parameter has made. Empty before the first one, like the moments."""
    first: Mapping[str, Tensor]
    second: Mapping[str, Tensor]


@dataclass(frozen=True, slots=True, eq=False)
class LearnerState:
    """Both networks, the optimizer, and the number of successful updates."""

    updates: int
    online: NetworkState
    target: NetworkState
    optimizer: OptimizerState

    def tensors(self) -> Iterator[tuple[str, Tensor]]:
        """Yield all tensors with different names, in a fixed order."""
        parts = (
            ("online", self.online.tensors),
            ("target", self.target.tensors),
            ("step", self.optimizer.steps),
            ("exp_avg", self.optimizer.first),
            ("exp_avg_sq", self.optimizer.second),
        )
        for part, tensors in parts:
            for name, tensor in tensors.items():
                yield f"{part}/{name}", tensor


def copies_on_cpu(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return copies of some tensors on the CPU, which share nothing with the originals.

    They leave the device together, because hundreds of small copies take seconds on ``mps``.
    """
    found: dict[str, Tensor] = {}
    for kind in {tensor.dtype for tensor in tensors.values()}:
        names = [name for name, tensor in tensors.items() if tensor.dtype == kind]
        joined = torch.cat([tensors[name].detach().flatten() for name in names]).cpu()
        parts = torch.split(joined, [tensors[name].numel() for name in names])
        found |= {n: part.view(tensors[n].shape) for n, part in zip(names, parts, strict=True)}
    return {name: found[name] for name in tensors}


def tensor_bytes(tensor: Tensor) -> bytes:
    """Return the numbers of a tensor on the CPU, bit for bit."""
    found: bytes = tensor.detach().contiguous().numpy().tobytes()
    return found


def tensor_hash(tensor: Tensor) -> str:
    """Return a hash of the type, the shape, and all bits of a tensor on the CPU."""
    head = f"{tensor.dtype} {tuple(tensor.shape)} ".encode()
    return hashlib.sha256(head + tensor_bytes(tensor)).hexdigest()


def _named(network: nn.Module) -> tuple[dict[str, Tensor], dict[str, str]]:
    """Return each persistent tensor once, and all other names of the same tensors."""
    first: dict[int, str] = {}
    tensors: dict[str, Tensor] = {}
    ties: dict[str, str] = {}
    for name, tensor in network.state_dict(keep_vars=True).items():
        known = first.setdefault(id(tensor), name)
        if known == name:
            tensors[name] = tensor
        else:
            ties[name] = known
    return tensors, ties


def _derived(network: nn.Module) -> dict[str, str]:
    """Return hashes of all buffers that no ``state_dict`` contains."""
    persistent = network.state_dict(keep_vars=True).keys()
    return {
        name: tensor_hash(buffer.detach().cpu())
        for name, buffer in network.named_buffers(remove_duplicate=False)
        if name not in persistent
    }


def capture_network(network: nn.Module) -> NetworkState:
    """Return an independent copy of a network."""
    tensors, ties = _named(network)
    return NetworkState(
        tensors=copies_on_cpu(tensors),
        ties=ties,
        evaluating=tuple(name for name, module in network.named_modules() if not module.training),
        derived=_derived(network),
    )


def check_network(network: nn.Module, state: NetworkState, label: str) -> dict[str, Tensor]:
    """Raise ``StateError`` unless a state fits a network of the same configuration.

    Returns the tensors of the network by name, for ``restore_network``.
    """
    tensors, ties = _named(network)
    if tensors.keys() != state.tensors.keys():
        names = sorted(tensors.keys() ^ state.tensors.keys())
        raise StateError(f"{label}: unknown or missing tensors: {names[:4]}")
    if ties != dict(state.ties):
        raise StateError(f"{label}: other tensors are tied")
    for name, tensor in tensors.items():
        _check_tensor(state.tensors[name], tensor, f"{label}: {name}")
    if unknown := set(state.evaluating) - {name for name, _ in network.named_modules()}:
        raise StateError(f"{label}: unknown modules: {sorted(unknown)[:4]}")
    if _derived(network) != dict(state.derived):
        raise StateError(f"{label}: this version derives other buffers than the one that saved")
    return tensors


def _check_tensor(found: Tensor, like: Tensor, label: str) -> None:
    if (found.dtype, found.shape) != (like.dtype, like.shape):
        raise StateError(
            f"{label} is {found.dtype} {tuple(found.shape)}, not {like.dtype} {tuple(like.shape)}"
        )
    if not bool(found.isfinite().all()):
        raise StateError(f"{label} is not finite")


@torch.no_grad()
def restore_network(network: nn.Module, tensors: Mapping[str, Tensor], state: NetworkState) -> None:
    """Copy a state into the tensors that ``check_network`` returned, and set all modes."""
    for name, tensor in tensors.items():
        tensor.copy_(state.tensors[name])
    evaluating = set(state.evaluating)
    for name, module in network.named_modules():
        module.training = name not in evaluating


def plain_options(group: Mapping[str, Any]) -> dict[str, Any]:
    """Return the options of a group of parameters as plain data for JSON."""
    return {
        name: list(value) if isinstance(value, tuple) else value
        for name, value in group.items()
        if name != "params"
    }


def capture_optimizer(
    optimizer: torch.optim.Optimizer, trainable: Mapping[str, nn.Parameter], updates: int
) -> OptimizerState:
    """Return an independent copy of the state of a learner's optimizer."""
    (group,) = optimizer.param_groups
    if [id(one) for one in group["params"]] != [id(one) for one in trainable.values()]:
        raise StateError("the optimizer has other parameters than the learner")
    if len(optimizer.state) != (len(trainable) if updates else 0):
        raise StateError(
            f"{len(optimizer.state)} of {len(trainable)} parameters have moments "
            f"after {updates} updates"
        )
    parts: dict[str, dict[str, Tensor]] = {"step": {}, "exp_avg": {}, "exp_avg_sq": {}}
    for name, parameter in trainable.items() if updates else ():
        state = optimizer.state[parameter]
        if state.keys() != parts.keys():
            raise StateError(f"the optimizer has an unknown state for {name}: {sorted(state)}")
        for key, value in state.items():
            parts[key][name] = value
    steps, first, second = (copies_on_cpu(parts[key]) for key in ("step", "exp_avg", "exp_avg_sq"))
    found = OptimizerState(tuple(trainable), plain_options(group), steps, first, second)
    check_optimizer(found, optimizer, trainable, updates, plain_options(group))
    return found


def check_optimizer(
    state: OptimizerState,
    optimizer: torch.optim.Optimizer,
    trainable: Mapping[str, nn.Parameter],
    updates: int,
    options: Mapping[str, Any],
) -> None:
    """Raise ``StateError`` unless a state fits an optimizer after this many updates."""
    if type(optimizer).__name__ != OPTIMIZER:
        raise StateError(f"the optimizer is no {OPTIMIZER}")
    if state.names != tuple(trainable):
        raise StateError("the optimizer has other parameters, or the same ones in another order")
    if dict(state.options) != dict(options):
        changed = [key for key in options if state.options.get(key) != options[key]]
        raise StateError(f"the optimizer has other options: {changed or sorted(state.options)}")
    expected = set(trainable) if updates else set()
    for kind, tensors in (("steps", state.steps), ("first", state.first), ("second", state.second)):
        if tensors.keys() != expected:
            raise StateError(
                f"the optimizer has {len(tensors)} instead of {len(expected)} {kind} "
                f"after {updates} updates"
            )
    count = torch.tensor(float(updates))
    for name in expected:
        _check_tensor(state.steps[name], count, f"the number of steps of {name}")
        if state.steps[name].item() != updates:
            raise StateError(f"{name} made {state.steps[name].item()} steps, not {updates}")
        _check_tensor(state.first[name], trainable[name], f"the first moment of {name}")
        _check_tensor(state.second[name], trainable[name], f"the second moment of {name}")
        if bool((state.second[name] < 0).any()):
            raise StateError(f"the second moment of {name} is negative")


def restore_optimizer(optimizer: torch.optim.Optimizer, state: OptimizerState) -> None:
    """Load a checked state. The numbers of parameters are those of the live group."""
    current = optimizer.state_dict()
    (group,) = current["param_groups"]
    options = {
        name: tuple(value) if isinstance(value, list) else value
        for name, value in state.options.items()
    }
    # The optimizer puts moments next to their parameter and leaves steps where AdamW needs
    # them. It may keep a tensor as it is, so it gets copies.
    numbered = {
        number: {
            "step": state.steps[name].clone(),
            "exp_avg": state.first[name].clone(),
            "exp_avg_sq": state.second[name].clone(),
        }
        for number, name in zip(group["params"], state.names, strict=True)
        if name in state.steps
    }
    groups = [{**options, "params": group["params"]}]
    optimizer.load_state_dict({"state": numbered, "param_groups": groups})


def state_hash(state: LearnerState) -> str:
    """Return a hash of the number of updates, and of the name and all bits of every tensor."""
    found = hashlib.sha256(f"{state.updates}".encode())
    for name, tensor in state.tensors():
        found.update(f" {name} {tensor.dtype} {tuple(tensor.shape)} ".encode())
        found.update(tensor_bytes(tensor))
    return found.hexdigest()


def differences(one: LearnerState, two: LearnerState) -> list[str]:
    """Return the names of everything in which two states differ in any bit."""
    found = []
    if one.updates != two.updates:
        found.append("updates")
    for part in ("online", "target"):
        first, second = getattr(one, part), getattr(two, part)
        found += [
            f"{part} {name}"
            for name in ("ties", "evaluating", "derived")
            if getattr(first, name) != getattr(second, name)
        ]
    found += [
        f"optimizer {name}"
        for name in ("names", "options")
        if getattr(one.optimizer, name) != getattr(two.optimizer, name)
    ]
    tensors, others = dict(one.tensors()), dict(two.tensors())
    found += sorted(tensors.keys() ^ others.keys())
    found += [
        name
        for name in tensors.keys() & others.keys()
        if tensor_hash(tensors[name]) != tensor_hash(others[name])
    ]
    return found
