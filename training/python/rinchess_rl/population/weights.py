"""Whether networks are equal in every bit, and whether they are really apart."""

import hashlib
from collections.abc import Mapping

from torch import Tensor, nn

from rinchess_rl.learning.learner import Learner
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.population.probes import state_on_cpu


def fingerprint(network: nn.Module) -> str:
    """Return a hash of all parameters and buffers, bit for bit."""
    found = hashlib.sha256()
    for name, tensor in state_on_cpu(network).items():
        found.update(f"{name} {tensor.dtype} {tuple(tensor.shape)}".encode())
        found.update(tensor.numpy().tobytes())
    return found.hexdigest()


def require_separate(learners: Mapping[str, Learner[ModelInputs]]) -> None:
    """Raise ``RuntimeError`` if two networks or optimizers share the memory of a tensor."""
    owners: dict[int, str] = {}
    for name, learner in learners.items():
        moments = [
            value
            for state in learner.optimizer.state.values()
            for value in state.values()
            if isinstance(value, Tensor)
        ]
        groups: dict[str, list[Tensor]] = {"moments": moments}
        for kind, network in (("online", learner.online), ("target", learner.target)):
            groups[kind] = [*network.parameters(), *network.buffers()]
            groups[kind] += [p.grad for p in network.parameters() if p.grad is not None]
        for kind, tensors in groups.items():
            owner = f"{name} {kind}"
            for place in {tensor.untyped_storage().data_ptr() for tensor in tensors} - {0}:
                if owners.setdefault(place, owner) != owner:
                    raise RuntimeError(f"{owner} shares memory with {owners[place]}")
