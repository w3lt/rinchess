"""Four different agents that learn from games against each other. Needs PyTorch."""

from rinchess_rl.population.budget import Budget
from rinchess_rl.population.collect import CollectionError
from rinchess_rl.population.policy import Exploration, Schedule, action_probabilities, choose
from rinchess_rl.population.variants import AGENTS, ALL_FREE, PILOT_VARIANTS, VARIANTS, Variant

__all__ = [
    "AGENTS",
    "ALL_FREE",
    "PILOT_VARIANTS",
    "VARIANTS",
    "Budget",
    "CollectionError",
    "Exploration",
    "Schedule",
    "Variant",
    "action_probabilities",
    "choose",
]
