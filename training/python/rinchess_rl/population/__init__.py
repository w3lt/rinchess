"""Different agents that learn from games against each other. Needs PyTorch.

``Population`` runs complete generations: it freezes the agents, plays all planned games,
commits them, and updates every learner equally often from its own memory. ``POPULATION.md``
defines all of this.
"""

from rinchess_rl.population.budget import Budget
from rinchess_rl.population.collect import CollectionError
from rinchess_rl.population.config import (
    EXPLICIT_RULES,
    POPULATION_RULES,
    PopulationConfig,
    pilot8_config,
    smoke8_config,
    smoke_config,
)
from rinchess_rl.population.manifest import manifest
from rinchess_rl.population.policy import (
    Exploration,
    Schedule,
    action_probabilities,
    choose,
)
from rinchess_rl.population.runner import Population, PopulationInvalidError
from rinchess_rl.population.state import (
    Ancestor,
    Boundary,
    GenerationReport,
    PopulationState,
)
from rinchess_rl.population.storage import ExportedAgent, load_exported, save_exported
from rinchess_rl.population.tournament import (
    EIGHT,
    EIGHT_FREE,
    EIGHT_VARIANTS,
    Member,
    Tournament,
)
from rinchess_rl.population.variants import (
    AGENTS,
    ALL_FREE,
    PILOT_VARIANTS,
    VARIANTS,
    Variant,
)

__all__ = [
    "AGENTS",
    "ALL_FREE",
    "EIGHT",
    "EIGHT_FREE",
    "EIGHT_VARIANTS",
    "EXPLICIT_RULES",
    "PILOT_VARIANTS",
    "POPULATION_RULES",
    "VARIANTS",
    "Ancestor",
    "Boundary",
    "Budget",
    "CollectionError",
    "Exploration",
    "ExportedAgent",
    "GenerationReport",
    "Member",
    "Population",
    "PopulationConfig",
    "PopulationInvalidError",
    "PopulationState",
    "Schedule",
    "Tournament",
    "Variant",
    "action_probabilities",
    "choose",
    "load_exported",
    "manifest",
    "pilot8_config",
    "save_exported",
    "smoke8_config",
    "smoke_config",
]
