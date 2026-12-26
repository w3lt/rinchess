"""Learning action values from games. Needs PyTorch.

``Agent`` combines a network with what it may see, and ``targets`` defines what it learns.
"""

from rinchess_rl.learning.agent import Agent, InputPolicy, load_agent, save_agent
from rinchess_rl.learning.targets import (
    NonfiniteError,
    legal_argmax,
    negamax_targets,
    select_values,
)

__all__ = [
    "Agent",
    "InputPolicy",
    "NonfiniteError",
    "legal_argmax",
    "load_agent",
    "negamax_targets",
    "save_agent",
    "select_values",
]
