"""What the two changed mechanisms do on fixed positions, for equal weights.

These numbers describe the computation and nothing that a network has learned. Everything runs
on copies on the CPU and uses no random numbers.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cache
from typing import Any

import torch
from torch import Tensor, nn

from rinchess_rl.env import Observation, Start, VectorChessEnv
from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.targets import legal_argmax
from rinchess_rl.model.backbone import RelationalBlock
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.inputs import ModelInputs, prepare
from rinchess_rl.model.layers import split_heads
from rinchess_rl.model.network import QNetwork, build_model
from rinchess_rl.model.sparse import entmax15, scaled_logits

GROUPS = ("all", "own", "opposing")
"""The groups of heads with which squares read pieces."""

_POSITIONS = (
    Start(),
    Start(moves="e2e4"),
    Start(moves="e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    Start(moves="d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8 f1d3 d7d5 g1f3 c7c5 e1g1"),
    Start("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
    Start("8/5pk1/6p1/8/3Q4/8/5PPP/6K1 b - - 0 1"),
    Start("8/8/4k3/8/8/3QK3/8/8 b - - 0 1"),
    Start("7k/P7/8/8/8/8/8/K7 w - - 0 1"),
)


@cache
def probe_observation(history: int) -> Observation:
    """Return the fixed positions, from 3 to 32 pieces. None of them is ever a training game."""
    env = VectorChessEnv(len(_POSITIONS), history=history, workers=1)  # type: ignore[arg-type]
    return env.reset(_POSITIONS)


def state_on_cpu(network: nn.Module) -> dict[str, Tensor]:
    """Return copies of all parameters and buffers on the CPU.

    They leave the device together, because hundreds of small copies take seconds on ``mps``.
    """
    state = {name: tensor.detach() for name, tensor in network.state_dict().items()}
    found: dict[str, Tensor] = {}
    for kind in {tensor.dtype for tensor in state.values()}:
        names = [name for name, tensor in state.items() if tensor.dtype == kind]
        joined = torch.cat([state[name].flatten() for name in names]).cpu()
        parts = torch.split(joined, [state[name].numel() for name in names])
        found |= {n: part.view(state[n].shape) for n, part in zip(names, parts, strict=True)}
    return {name: found[name] for name in state}


def with_weights(network: QNetwork, config: ModelConfig) -> QNetwork:
    """Return a network on the CPU with the same parameters and another configuration."""
    found = build_model(config, seed=0)
    found.load_state_dict(state_on_cpu(network))
    return found.eval()


@contextmanager
def _arguments(network: QNetwork, name: str) -> Iterator[list[tuple[Any, ...]]]:
    """Collect the arguments of one part of every block."""
    seen: list[tuple[Any, ...]] = []
    parts = [getattr(block, name) for block in network.blocks]
    handles = [part.register_forward_pre_hook(lambda _, args: seen.append(args)) for part in parts]
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def _rms(tensor: Tensor) -> float | None:
    return tensor.square().mean().sqrt().item() if tensor.numel() else None


@torch.no_grad()
def influence_report(network: QNetwork, inputs: ModelInputs) -> list[dict[str, Any]]:
    """Return sizes of the mean and of the gated sum by block, group, and visible pieces."""
    with _arguments(network, "influence") as seen:
        network(inputs)
    everyone, own, opposing = network.config.influence_heads
    rows = []
    for index, (block, arguments) in enumerate(zip(network.blocks, seen, strict=True)):
        assert isinstance(block, RelationalBlock)
        mean, total = block.influence.parts(*arguments)
        counts = arguments[2].sum(dim=-1)  # [B, 3]
        heads = zip(GROUPS, torch.split(torch.arange(8), [everyone, own, opposing]), strict=True)
        for group, (name, chosen) in enumerate(heads):
            for count in counts[:, group].unique().tolist():
                boards = counts[:, group] == count
                parts = (mean[boards][:, chosen], total[boards][:, chosen])
                rows.append(
                    {
                        "block": index,
                        "heads": name,
                        "pieces": count,
                        "relative_rms": _rms(parts[0]),
                        "gated_rms": _rms(parts[1]),
                        "nonfinite": int(sum((~one.isfinite()).sum() for one in parts)),
                    }
                )
    return rows


@torch.no_grad()
def inspection_logits(network: QNetwork, inputs: ModelInputs) -> list[Tensor]:
    """Return the complete logits with which pieces read squares, for each block."""
    with _arguments(network, "inspection") as seen:
        network(inputs)
    found = []
    for block, (query, tokens, _, bias) in zip(network.blocks, seen, strict=True):
        assert isinstance(block, RelationalBlock)
        read = block.inspection.attention
        heads = split_heads(read.query(block.inspection.norm(query)), read.heads)
        found.append(scaled_logits(heads, read.source(tokens)[0], bias))
    return found


@torch.no_grad()
def inspection_report(network: QNetwork, inputs: ModelInputs) -> list[dict[str, Any]]:
    """Return how many squares a piece weighs, and the entropy, by block.

    Only heads of pieces that exist count.
    """
    rows = []
    exists = inputs.piece_mask[:, None].expand(-1, network.config.heads, -1)
    for index, logits in enumerate(inspection_logits(network, inputs)):
        is_sparse = network.config.inspection == "entmax15"
        weights = (entmax15(logits) if is_sparse else logits.softmax(dim=-1))[exists]
        support = (weights > 0).sum(dim=-1).float()
        entropy = torch.special.entr(weights).sum(dim=-1)
        rows.append(
            {
                "block": index,
                "support_mean": support.mean().item(),
                "support_min": support.min().item(),
                "support_max": support.max().item(),
                "entropy_mean": entropy.mean().item(),
                "nonfinite": int((~weights.isfinite()).sum()),
            }
        )
    return rows


@torch.no_grad()
def architecture_report(agent: Agent, base: ModelConfig) -> dict[str, Any]:
    """Compare the common network with both changes, all with the weights of this agent."""
    inputs = prepare(probe_observation(base.history), base, perspective="actor")
    inputs = agent.policy.apply(inputs)
    usual = with_weights(agent.network, base)
    plain = with_weights(usual, base.replace(gated_sum="plain"))
    sparse = with_weights(usual, base.replace(inspection="entmax15"))
    return {
        "influence": {
            "scaled": influence_report(usual, inputs),
            "plain": influence_report(plain, inputs),
        },
        "inspection": {
            "softmax": inspection_report(usual, inputs),
            "entmax15": inspection_report(sparse, inputs),
        },
    }


@torch.no_grad()
def greedy_agreement(agents: Mapping[str, Agent], names: Sequence[str]) -> dict[str, Any]:
    """Compare the values and best actions of two agents on the fixed positions.

    With equal weights, ``free`` and ``exploratory`` agree exactly. After training, a difference
    comes from other weights and never from the schedule itself.
    """
    values = []
    for name in names:
        network = agents[name].network
        agent = Agent(with_weights(network, network.config), agents[name].policy)
        history = agent.network.config.history
        inputs = agent.prepare(probe_observation(history), perspective="actor")
        q, legal = agent(inputs), inputs.legal_mask
        values.append((q[legal], legal_argmax(q, legal)))
    (one, first), (two, second) = values
    return {
        "agents": list(names),
        "positions": len(first),
        "equal_choices": int((first == second).sum()),
        "largest_difference": (one - two).abs().max().item(),
    }
