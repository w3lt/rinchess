"""Games between frozen agents that measure and never teach. Needs PyTorch.

A definition and the number of completed generations decide which games there are. ``play`` plays
them, ``score`` counts them, and ``report`` writes them down for people. Nothing here knows the
directory of a run: ``rinchess_rl.checkpoint.evaluations`` stores the results and goes on after a
crash. ``EVALUATION.md`` defines all of this.
"""

from rinchess_rl.evaluation.definition import (
    Cadence,
    EvaluationDefinition,
    RunEvaluation,
    pilot_evaluation,
    smoke_evaluation,
)
from rinchess_rl.evaluation.play import EvaluationError, play_pairs
from rinchess_rl.evaluation.results import PairResult, PlayedGame, Side
from rinchess_rl.evaluation.schedule import Contestant, Pairing, plan_exhibition, plan_round

__all__ = [
    "Cadence",
    "Contestant",
    "EvaluationDefinition",
    "EvaluationError",
    "PairResult",
    "Pairing",
    "PlayedGame",
    "RunEvaluation",
    "Side",
    "pilot_evaluation",
    "plan_exhibition",
    "plan_round",
    "play_pairs",
    "smoke_evaluation",
]
