"""Experience replay and generated starts. Needs PyTorch.

``Planner`` chooses where games start, ``Recorder`` turns steps of an environment into games,
``ReplayMemory`` retains them for each agent, and its batches contain the transitions that a
learner would have seen while the games were played. ``REPLAY.md`` defines all of this.
"""

from rinchess_rl.replay.config import ReplayConfig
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
    ReplayMemory,
    StaleHandleError,
)
from rinchess_rl.replay.recorder import Recorder
from rinchess_rl.replay.report import (
    DrawReport,
    GameReport,
    Range,
    StartReport,
    describe_draws,
    describe_games,
    describe_starts,
)
from rinchess_rl.replay.starts import Planner, StartConfig, pair_games

__all__ = [
    "PILOT_RULES",
    "AgentStats",
    "CommitReport",
    "DrawReport",
    "Draws",
    "Ending",
    "Episode",
    "EpisodeError",
    "GameId",
    "GameReport",
    "GameRules",
    "Lineage",
    "MemoryStats",
    "Pair",
    "ParentView",
    "PlannedGame",
    "PlannedStart",
    "Planner",
    "Range",
    "Recorder",
    "ReplayConfig",
    "ReplayMemory",
    "Source",
    "StaleHandleError",
    "StartConfig",
    "StartReport",
    "TransitionId",
    "canonical_pair",
    "describe_draws",
    "describe_games",
    "describe_starts",
    "from_uci",
    "pair_games",
    "rebuild",
    "stream",
    "stream_key",
    "to_uci",
    "verify",
]
