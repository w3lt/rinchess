"""Experience replay and generated starts. Needs PyTorch.

``Recorder`` turns steps of an environment into games, and ``rebuild`` turns games into the
transitions that a learner would have seen while they were played.
"""

from rinchess_rl.replay.episodes import (
    Ending,
    Episode,
    EpisodeError,
    Lineage,
    PlannedGame,
    PlannedStart,
    from_uci,
    rebuild,
    to_uci,
    verify,
)
from rinchess_rl.replay.identity import (
    PILOT_RULES,
    GameId,
    GameRules,
    Pair,
    Source,
    TransitionId,
    canonical_pair,
    stream,
    stream_key,
)
from rinchess_rl.replay.memory import (
    AgentStats,
    CommitReport,
    Draws,
    MemoryStats,
    ParentView,
    ReplayConfig,
    ReplayMemory,
    StaleHandleError,
)
from rinchess_rl.replay.recorder import Recorder

__all__ = [
    "PILOT_RULES",
    "AgentStats",
    "CommitReport",
    "Draws",
    "Ending",
    "Episode",
    "EpisodeError",
    "GameId",
    "GameRules",
    "Lineage",
    "MemoryStats",
    "Pair",
    "ParentView",
    "PlannedGame",
    "PlannedStart",
    "Recorder",
    "ReplayConfig",
    "ReplayMemory",
    "Source",
    "StaleHandleError",
    "TransitionId",
    "canonical_pair",
    "from_uci",
    "rebuild",
    "stream",
    "stream_key",
    "to_uci",
    "verify",
]
