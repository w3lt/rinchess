"""Learning action values from games. Needs PyTorch.

``Agent`` combines a network with what it may see, ``targets`` defines what it learns, and
``Learner`` performs the updates.
"""

from rinchess_rl.learning.agent import Agent, InputPolicy, load_agent, save_agent
from rinchess_rl.learning.learner import (
    Learner,
    LearnerConfig,
    LearnerInvalidError,
    TransitionBatch,
    UpdateReport,
)
from rinchess_rl.learning.targets import (
    NonfiniteError,
    legal_argmax,
    negamax_targets,
    select_values,
)

__all__ = [
    "Agent",
    "InputPolicy",
    "Learner",
    "LearnerConfig",
    "LearnerInvalidError",
    "NonfiniteError",
    "TransitionBatch",
    "UpdateReport",
    "legal_argmax",
    "load_agent",
    "negamax_targets",
    "save_agent",
    "select_values",
]
