"""Clipped one-step targets of double DQN for two players who move in turn.

A value belongs to the player who is to move. After a move that is the opponent, so what is
good for the successor is bad for the actor, and its value counts with a minus sign:

    y = clamp(reward,                                                      -1, 1)  if terminated
    y = clamp(reward - target(next)[argmax over legal a of online(next)[a]], -1, 1)  otherwise

There is no discount. A cutoff is no end of the game, so it is a row like any other whose
successor is the last observation before the reset. Nothing here knows chess.
"""

import torch
from torch import Tensor

from rinchess_rl.tensors import length


class NonfiniteError(ArithmeticError):
    """A number that decides about learning is infinite or not a number."""


def legal_argmax(q: Tensor, legal: Tensor) -> Tensor:
    """Return the index ``[B]`` of the best legal action of ``[B, M]`` values.

    Of equal actions, the one with the lowest index is chosen, on every device. For chess
    that is the first in the order of the tensor contract, so moves come before claims.
    Every row needs a legal action, and legal values must be finite. Exported agents contain
    this function.
    """
    masked = q.masked_fill(~legal, -torch.inf)
    is_best = legal & (masked == masked.amax(dim=1, keepdim=True))
    index = torch.arange(q.shape[1], device=q.device)
    return torch.where(is_best, index, length(index)).amin(dim=1)


def require_finite(q: Tensor, legal: Tensor, source: str) -> None:
    """Raise ``NonfiniteError`` if any legal value is not finite. Padding may be anything."""
    if not bool((q.isfinite() | ~legal).all()):
        raise NonfiniteError(f"{source}: legal actions have values that are not finite")


@torch.no_grad()
def select_values(online_q: Tensor, target_q: Tensor, legal: Tensor) -> Tensor:
    """Return the values ``[N]`` of ``N`` successors for the players to move there.

    The online network chooses the action, and the target network values it. Raises
    ``ValueError`` if a row has no legal action and ``NonfiniteError`` if any legal value is
    not finite, whether or not it would be chosen.
    """
    if not bool((has_action := legal.any(dim=1)).all()):
        rows = (~has_action).nonzero()[:, 0].tolist()
        raise ValueError(f"the successors in rows {rows} have no legal action")
    require_finite(online_q, legal, "online network, successors")
    require_finite(target_q, legal, "target network, successors")
    return target_q.gather(1, legal_argmax(online_q, legal)[:, None])[:, 0]


@torch.no_grad()
def negamax_targets(
    reward: Tensor, terminated: Tensor, truncated: Tensor, following: Tensor
) -> Tensor:
    """Return the target ``[B]`` of each transition, between -1 and 1.

    ``following`` contains the values of the successors of all rows that are not terminated,
    in their order. Truncated rows are among them.
    """
    if bool((terminated & truncated).any()):
        raise ValueError("a transition cannot be both terminated and truncated")
    live = ~terminated
    if (count := int(live.sum())) != len(following):
        raise ValueError(f"there are {count} live rows but {len(following)} successors")
    y = reward.clone()
    y[live] -= following
    return y.clamp(-1, 1)
