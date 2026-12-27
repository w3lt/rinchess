"""Learning action values from games. Needs PyTorch.

``Agent`` combines a network with what it may see, ``targets`` defines what it learns,
``Learner`` performs the updates, and ``record_step`` turns moves into batches for it.
"""

from rinchess_rl.learning.agent import Agent, InputPolicy, load_agent, save_agent
from rinchess_rl.learning.learner import (
    Learner,
    LearnerConfig,
    LearnerInvalidError,
    TransitionBatch,
    UpdateReport,
)
from rinchess_rl.learning.state import LearnerState
from rinchess_rl.learning.targets import (
    NonfiniteError,
    legal_argmax,
    negamax_targets,
    select_values,
)
from rinchess_rl.learning.transitions import (
    ChessTransitions,
    ColorMeans,
    mean_by_color,
    record_step,
    take_rows,
)
from rinchess_rl.model.validity import InvalidNetworkError
from rinchess_rl.strict import StateError

__all__ = [
    "Agent",
    "ChessTransitions",
    "ColorMeans",
    "InputPolicy",
    "InvalidNetworkError",
    "Learner",
    "LearnerConfig",
    "LearnerInvalidError",
    "LearnerState",
    "NonfiniteError",
    "StateError",
    "TransitionBatch",
    "UpdateReport",
    "legal_argmax",
    "load_agent",
    "mean_by_color",
    "negamax_targets",
    "record_step",
    "save_agent",
    "select_values",
    "take_rows",
]
