"""Players of known lines and results of known games for the tests of the evaluation."""

from collections.abc import Mapping, Sequence
from typing import Any

import chess
import numpy as np
from numpy.typing import NDArray
from population_cases import Scripted
from rinchess_rl import Observation
from rinchess_rl.evaluation import (
    Contestant,
    EvaluationDefinition,
    Pairing,
    PairResult,
    PlayedGame,
    Side,
    pilot_evaluation,
    play_pairs,
)
from rinchess_rl.evaluation.play import Games
from rinchess_rl.evaluation.results import DrawnPly, _actions
from rinchess_rl.learning.transitions import ACTION_FIELDS
from rinchess_rl.population import EIGHT
from rinchess_rl.replay import GameRules

IDS = tuple(sorted(EIGHT))

WHITE_WINS = "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7"
BLACK_WINS = "f2f3 e7e5 g2g4 d8h4"
DRAW = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
"""The initial position for the third time."""
CUT = "a2a3 a7a6 b2b3 b7b6 c2c3 c7c6 d2d3 d7d6 e2e3 e7e6"
"""Ten plies, after which nothing has ended."""

ENDINGS = {
    "1-0": (WHITE_WINS, "checkmate"),
    "0-1": (BLACK_WINS, "checkmate"),
    "1/2-1/2": (DRAW, "threefold-repetition"),
    "*": (CUT, "max-plies"),
}


def rules(max_plies: int = 400) -> GameRules:
    """Return the usual rules with another cap."""
    return GameRules(draw_policy="auto", max_plies=max_plies, perspective="actor", history=8)


def definition(**changes: Any) -> EvaluationDefinition:
    """Return the protocol of the pilot, on the CPU."""
    return pilot_evaluation(**{"seed": 1, "device": "cpu", **changes})


class Line:
    """A player that knows one move for each position of some lines, for both colors."""

    def __init__(self, *lines: str, gap: float = 100.0) -> None:
        self.gap = gap
        self.moves: dict[tuple[bytes, int], tuple[int, int, int]] = {}
        for line in lines:
            board = chess.Board()
            for text in line.split():
                move, flip = chess.Move.from_uci(text), 0 if board.turn else 56
                promotion = move.promotion - 1 if move.promotion else 0
                known = (move.from_square ^ flip, move.to_square ^ flip, promotion)
                assert self.moves.setdefault(_key(board), known) == known
                board.push(move)

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Return 0 for the known move, a low value for others, and no numbers as padding."""
        q = np.where(observation.legal_mask, -self.gap, np.nan)
        for row in range(len(q)):
            found = self.moves[observation.pieces[row].tobytes(), int(observation.context[row, 0])]
            columns = (observation.from_square, observation.to_square, observation.promotion)
            for column, legal in enumerate(observation.legal_mask[row]):
                if legal and tuple(int(one[row, column]) for one in columns) == found:
                    q[row, column] = 0
        assert (q == 0).any(axis=1).all()
        return q


def _key(board: chess.Board) -> tuple[bytes, int]:
    moves = [move.uci() for move in board.move_stack]
    env = rules().environment(1, 1)
    codes = np.frombuffer(_actions(moves), np.uint8).reshape(-1, 5)
    seen = env.reset()
    for code in codes:
        rows = np.stack([getattr(seen, name)[0] for name in ACTION_FIELDS], axis=-1)
        action = np.flatnonzero((rows == code).all(axis=1) & seen.legal_mask[0])[0]
        seen = env.step(np.array([action]), seen.generation).observation
    return seen.pieces[0].tobytes(), int(seen.context[0, 0])


def league_pair(mode: str = "greedy", number: int = 0, completed: int = 10) -> Pairing:
    """Return a pairing of alpha1, which has White in leg 0, and beta1."""
    one, two = Contestant("alpha1", completed), Contestant("beta1", completed)
    return Pairing("league", completed, one, two, mode, number)  # type: ignore[arg-type]


def play_line(line: str, mode: str = "greedy", **changes: Any) -> Games:
    """Play a line in both games of a pair."""
    pairing = league_pair(mode, 0 if mode == "greedy" else 1)
    found: list[Games] = []
    play_pairs(
        [pairing],
        dict.fromkeys(pairing.contestants, Line(line)),
        definition(**changes),
        lambda _, games: found.append(games),
        workers=1,
    )
    return found[0]


def scripted_actors(pairings: Sequence[Pairing]) -> dict[Contestant, Scripted]:
    """Return one player for each contestant. Earlier selves have other values."""
    everybody = {one for pairing in pairings for one in pairing.contestants}
    actors = {}
    for one in sorted(everybody):
        actors[one] = Scripted(one.agent)
        actors[one].weight += one.completed / 1000
    return actors


def side(contestant: Contestant) -> Side:
    """Return a contestant with invented weights."""
    export = f"e{contestant.completed:08d}-000000000000"
    return Side(contestant.agent, contestant.completed, "run", export, "0" * 64, "1" * 64, "x", 5)


def result(pairing: Pairing, first: str, second: str) -> PairResult:
    """Return a result whose games ended like this, with White's result first as in a PGN."""
    games = []
    for leg, outcome in enumerate((first, second)):
        moves, reason = ENDINGS[outcome]
        found = tuple(moves.split())
        drawn = DrawnPly(20, None, None)
        if pairing.mode == "sampled":
            drawn = DrawnPly(20, 0.5, 1.0)
        opening = (drawn,) * min(6, len(found))
        games.append(PlayedGame(leg, found, outcome, reason, opening))  # type: ignore[arg-type]
    one, two = pairing.contestants
    sides = (side(one), side(two))
    return PairResult(pairing, "definition", "config", "snapshot", sides, (games[0], games[1]))


def results(
    plan: Sequence[Pairing], outcomes: Mapping[Pairing, tuple[str, str]], other: str = "1/2-1/2"
) -> dict[Pairing, PairResult | None]:
    """Return results for a whole plan, all draws where nothing else is said."""
    return {one: result(one, *outcomes.get(one, (other, other))) for one in plan}
