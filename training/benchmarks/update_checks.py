"""Whether a way to compute an update is correct, judged by 64-bit numbers from the CPU."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import torch
from rinchess_rl.learning import ChessTransitions, Learner, LearnerState
from rinchess_rl.model import ModelInputs
from update_fixtures import fresh_learner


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
