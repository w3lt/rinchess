"""From steps of an environment to complete games."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from rinchess_rl._native import NO_ACTION
from rinchess_rl.env import Observation, StepResult, VectorChessEnv
from rinchess_rl.learning.transitions import ACTION_FIELDS
from rinchess_rl.replay.episodes import Ending, Episode, EpisodeError, PlannedGame, verify
from rinchess_rl.replay.identity import GameRules


@dataclass(slots=True)
class _Open:
    """A game that is being played in a slot."""

    game: PlannedGame
    generation: int
    """That of the observation for which the next action has to be chosen."""
    actions: bytearray = field(default_factory=bytearray)
    end: Ending | None = None


class Recorder:
    """Plays and records the games of one environment.

    Each slot is bound to its planned start by ``begin``, every action is executed by ``step``,
    and ``finish`` returns the game before its slot can begin another one. The recorder executes
    the actions itself, so what it records is what was played. Everything that does not
    continue the game of a slot is an error that changes nothing.
    """

    def __init__(self, env: VectorChessEnv, rules: GameRules) -> None:
        """Record an environment, which must have these rules."""
        names = ("draw_policy", "max_plies", "perspective", "history")
        if any(getattr(env, name) != getattr(rules, name) for name in names):
            raise EpisodeError("the environment has other rules")
        self.rules = rules
        self._env = env
        self._open: dict[int, _Open] = {}
        self._codes: NDArray[np.uint8] = np.zeros((env.slots, 0, len(ACTION_FIELDS)), np.uint8)
        """``[slots, A, 5]``: all actions of the current observation. A copy, because the caller
        can write to the observation."""

    def begin(self, games: Mapping[int, PlannedGame]) -> Observation:
        """Reset some slots, given with their games, and return the new observation."""
        for slot, game in games.items():
            if slot in self._open:
                raise EpisodeError(f"slot {slot} has a game that was not finished")
            if game.start.rules != self.rules:
                raise EpisodeError(f"{game.id} was planned for other rules")
        starts = [game.env_start for game in games.values()]
        observation = self._env.reset(starts, games)
        self._see(observation)
        for slot, game in games.items():
            self._open[slot] = _Open(game, int(observation.generation[slot]))
        return observation

    def step(self, actions: NDArray[np.integer], generations: NDArray[np.int64]) -> StepResult:
        """Perform and record one action in every slot whose action is not ``NO_ACTION``.

        The arguments and the result are those of ``VectorChessEnv.step``.
        """
        actions, generations = np.array(actions), np.asarray(generations)
        count = self._env.slots
        if not actions.shape == generations.shape == (count,):
            raise EpisodeError(f"each of the {count} slots needs an action and a generation")
        acting = np.flatnonzero(actions != NO_ACTION).tolist()
        for slot in acting:
            if slot not in self._open:
                raise EpisodeError(f"there is no game in slot {slot}, which should act")
            game = self._open[slot]
            if generations[slot] != game.generation:
                raise EpisodeError(f"slot {slot}: this step does not continue {game.game.id}")
        # The environment compares the generations with its own, so a slot that anybody else
        # has changed since it was recorded is an error here.
        result = self._env.step(actions, generations)
        codes = self._codes[acting, actions[acting].astype(np.int64)]
        self._see(result.observation)
        for slot, code in zip(acting, codes, strict=True):
            game = self._open[slot]
            game.actions += code.tobytes()
            if result.done[slot]:
                game.end = Ending(
                    reward=float(result.reward[slot]),
                    terminated=bool(result.terminated[slot]),
                    truncated=bool(result.truncated[slot]),
                    reason=int(result.reason[slot]),
                )
            game.generation += 1  # Last, so an interrupted slot cannot go on without an action.
        return result

    def _see(self, observation: Observation) -> None:
        self._codes = np.stack([getattr(observation, name) for name in ACTION_FIELDS], axis=-1)

    def finish(self, slot: int) -> Episode:
        """Return the verified game of a slot, which is then free."""
        if slot not in self._open:
            raise EpisodeError(f"there is no game in slot {slot}")
        found = self._open[slot]
        if found.end is None:
            raise EpisodeError(f"{found.game.id} is not over")
        episode = Episode(found.game.start, found.game.leg, bytes(found.actions), found.end)
        verify([episode], workers=1)
        del self._open[slot]
        return episode
