"""Playing pairs of games with frozen contestants.

Nothing here learns, records a game for training, or uses a global random number. Every game
begins with the initial position and no moves. All positions in which the same contestant is to
move are evaluated together.
"""

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from rinchess_rl import _native
from rinchess_rl._native import NO_ACTION
from rinchess_rl.env import CONTEXT_FIELDS, END_REASONS, Observation
from rinchess_rl.evaluation.definition import EvaluationDefinition
from rinchess_rl.evaluation.results import DrawnPly, PlayedGame, outcome_of
from rinchess_rl.evaluation.schedule import Contestant, Pairing
from rinchess_rl.learning.targets import legal_argmax
from rinchess_rl.learning.transitions import ACTION_FIELDS, take_rows
from rinchess_rl.population.collect import Actor, Clock
from rinchess_rl.population.policy import action_probabilities, choose
from rinchess_rl.replay.episodes import to_uci

_SIDE = CONTEXT_FIELDS.index("side_to_move")

type Games = tuple[PlayedGame, PlayedGame]


class EvaluationError(RuntimeError):
    """A fixture cannot be played. Nobody has lost, and the work remains to be done."""


@dataclass(slots=True)
class _Open:
    """A game in a slot."""

    pairing: Pairing
    leg: int
    actions: bytearray = field(default_factory=bytearray)
    opening: list[DrawnPly] = field(default_factory=list)

    @property
    def plies(self) -> int:
        return len(self.actions) // len(ACTION_FIELDS)


@dataclass(slots=True)
class Effort:
    """What the games took, which is no part of any result."""

    evaluations: int = 0
    positions: int = 0
    steps: int = 0
    begun: int = 0
    finished: int = 0


def play_pairs(
    pairings: Iterable[Pairing],
    actors: Mapping[Contestant, Actor],
    definition: EvaluationDefinition,
    finished: Callable[[Pairing, Games], None],
    *,
    may_begin: Callable[[], bool] = lambda: True,
    workers: int | None = None,
    clock: Clock | None = None,
) -> Effort:
    """Play pairs in their order, and call ``finished`` for each one as soon as both games end.

    ``may_begin`` is asked before each pair. Once it says no, no other pair begins, and those that
    are being played are finished. Raises ``EvaluationError`` if a position cannot be decided.
    """
    clock, effort = clock or Clock(), Effort()
    waiting = deque(pairings)
    count = min(definition.slots, 2 * len(waiting))
    if not count:
        return effort
    env = definition.rules.environment(count, workers)
    observation = env.observe()
    free, playing = deque(range(count)), dict[int, _Open]()
    done: dict[Pairing, dict[int, PlayedGame]] = {}
    while waiting or playing:
        begun = []
        while waiting and len(free) > 1:
            if not may_begin():
                waiting.clear()
                break
            pairing = waiting.popleft()
            done[pairing] = {}
            for leg in (0, 1):
                begun.append(slot := free.popleft())
                playing[slot] = _Open(pairing, leg)
        effort.begun += len(begun) // 2
        if not playing:
            break
        with clock.phase("environment"):
            if begun:
                observation = env.reset(slots=begun)  # The initial position, without any moves.
        actions = np.full(count, NO_ACTION)
        for contestant, rows in _to_move(playing, observation).items():
            for part in np.split(
                rows, range(definition.inference_batch, len(rows), definition.inference_batch)
            ):
                with clock.phase("inference"):
                    seen = take_rows(observation, part)
                    q = actors[contestant].values(seen)
                effort.evaluations += 1
                effort.positions += len(part)
                with clock.phase("choice"):
                    games = [playing[slot] for slot in part.tolist()]
                    actions[part] = _choose(q, seen, games, definition)
        with clock.phase("environment"):
            codes = np.stack([getattr(observation, name) for name in ACTION_FIELDS], axis=-1)
            result = env.step(actions, observation.generation)
            observation = result.observation
            effort.steps += 1
        for slot in sorted(playing):
            game = playing[slot]
            game.actions += codes[slot, actions[slot]].tobytes()
            if not result.done[slot]:
                continue
            del playing[slot]
            free.append(slot)
            both = done[game.pairing]
            both[game.leg] = _finish(
                game,
                definition,
                reward=float(result.reward[slot]),
                is_terminated=bool(result.terminated[slot]),
                reason=END_REASONS[int(result.reason[slot])],
            )
            if len(both) == 2:
                del done[game.pairing]
                effort.finished += 1
                with clock.phase("publication"):
                    finished(game.pairing, (both[0], both[1]))
    return effort


def _to_move(
    playing: Mapping[int, _Open], observation: Observation
) -> dict[Contestant, NDArray[np.int64]]:
    """Return the slots in which each contestant has to choose now, all in ascending order."""
    found: dict[Contestant, list[int]] = {}
    for slot in sorted(playing):
        game = playing[slot]
        side = game.pairing.black if observation.context[slot, _SIDE] else game.pairing.white
        found.setdefault(side(game.leg), []).append(slot)
    return {one: np.array(found[one], np.int64) for one in sorted(found)}


def _choose(
    q: NDArray[np.floating],
    seen: Observation,
    games: list[_Open],
    definition: EvaluationDefinition,
) -> NDArray[np.int64]:
    """Return an action for each row, and note how those of the opening were chosen."""
    legal = seen.legal_mask
    if q.shape != legal.shape:
        raise EvaluationError(f"values {q.shape} for actions {legal.shape}")
    problems = {
        "has no legal action": ~legal.any(axis=1),
        "has a legal value that is not finite": (~np.isfinite(q) & legal).any(axis=1),
    }
    for text, rows in problems.items():
        if rows.any():
            game = games[int(np.flatnonzero(rows)[0])]
            raise EvaluationError(f"{game.pairing.name}, leg {game.leg}, ply {game.plies}: {text}")
    values = torch.from_numpy(np.where(legal, q, 0))
    actions = legal_argmax(values, torch.from_numpy(legal.copy())).numpy().copy()
    for row, game in enumerate(games):
        ply = game.plies
        if ply >= definition.sampled_plies:
            continue
        count = int(legal[row].sum())
        if game.pairing.mode == "greedy":
            game.opening.append(DrawnPly(count, None, None))
            continue
        # Without the padding, whose width depends on the batch and changes the last bit of a sum.
        columns = np.flatnonzero(legal[row])
        chances = action_probabilities(
            q[row : row + 1, columns], legal[row : row + 1, columns], [definition.exploration]
        )[0]
        chosen = choose(chances, game.pairing.draw(definition.seed, game.leg, ply).unit())
        positive = chances[chances > 0]
        entropy = float(-(positive * np.log(positive)).sum()) + 0.0  # Never -0.
        game.opening.append(DrawnPly(count, float(chances[chosen]), entropy))
        actions[row] = columns[chosen]
    return np.asarray(actions, np.int64)


def _finish(
    game: _Open,
    definition: EvaluationDefinition,
    *,
    reward: float,
    is_terminated: bool,
    reason: str,
) -> PlayedGame:
    moves = to_uci(
        _native.continuation((b"", bytes(game.actions)), game.plies, definition.rules.native())
    )
    return PlayedGame(
        game.leg,
        tuple(moves.split()),
        outcome_of(game.plies, reward, is_terminated),
        reason,
        tuple(game.opening),
    )
