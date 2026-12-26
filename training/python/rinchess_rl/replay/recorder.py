"""From steps of an environment to complete games."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from rinchess_rl.env import CONTEXT_FIELDS, Observation, StepResult, VectorChessEnv
from rinchess_rl.learning.transitions import action_codes
from rinchess_rl.replay.episodes import Ending, Episode, EpisodeError, PlannedGame, verify
from rinchess_rl.replay.identity import GameRules

_SIDE = CONTEXT_FIELDS.index("side_to_move")


@dataclass(slots=True)
class _Open:
    """A game that is being played in a slot."""

    game: PlannedGame
    generation: int
    """That of the observation for which the next action has to be chosen."""
    actions: bytearray = field(default_factory=bytearray)
    end: Ending | None = None


class Recorder:
    """Records the games of one environment.

    Each slot is bound to its planned start by ``begin``, every step is given to ``record``,
    and ``finish`` returns the game before its slot can begin another one. Everything that
    does not continue the game of a slot is an error that changes nothing.
    """

    def __init__(self, env: VectorChessEnv, rules: GameRules) -> None:
        """Record an environment, which must have these rules."""
        names = ("draw_policy", "max_plies", "perspective", "history")
        if any(getattr(env, name) != getattr(rules, name) for name in names):
            raise EpisodeError("the environment has other rules")
        self.rules = rules
        self._env = env
        self._open: dict[int, _Open] = {}

    def begin(self, games: Mapping[int, PlannedGame]) -> Observation:
        """Reset some slots, given with their games, and return the new observation."""
        for slot, game in games.items():
            if slot in self._open:
                raise EpisodeError(f"slot {slot} has a game that was not finished")
            if game.start.rules != self.rules:
                raise EpisodeError(f"{game.id} was planned for other rules")
        starts = [game.env_start for game in games.values()]
        observation = self._env.reset(starts, games)
        for slot, game in games.items():
            self._open[slot] = _Open(game, int(observation.generation[slot]))
        return observation

    def record(self, before: Observation, actions: NDArray[np.integer], result: StepResult) -> None:
        """Record what all slots did in one step.

        ``before`` is the observation for which the actions were chosen. Slots that did not
        act are ignored.
        """
        stepped = np.flatnonzero(result.stepped).tolist()
        for slot in stepped:
            if slot not in self._open:
                raise EpisodeError(f"there is no game in slot {slot}, which has acted")
        for slot, game in self._open.items():
            following = game.generation + bool(result.stepped[slot])
            if (
                before.generation[slot] != game.generation
                or result.observation.generation[slot] != following
                or (result.stepped[slot] and game.end is not None)
            ):
                raise EpisodeError(f"slot {slot}: this step does not continue {game.game.id}")
        if not stepped:
            return
        chosen = np.where(result.stepped, actions, 0)
        codes = action_codes(before, chosen)
        is_legal = before.legal_mask[np.arange(len(chosen)), chosen]
        if not (is_legal & (result.actor == before.context[:, _SIDE]))[stepped].all():
            raise EpisodeError("the actions do not belong to this observation")
        for slot in stepped:
            game = self._open[slot]
            game.generation += 1
            game.actions += codes[slot].tobytes()
            if result.done[slot]:
                game.end = Ending(
                    reward=float(result.reward[slot]),
                    terminated=bool(result.terminated[slot]),
                    truncated=bool(result.truncated[slot]),
                    reason=int(result.reason[slot]),
                )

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
