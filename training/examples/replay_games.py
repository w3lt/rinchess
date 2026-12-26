"""Play planned games with random or scripted moves, and rebuild rows the slow way.

Shared by ``replay_check.py``, the benchmark, and the tests. ``reference_rows`` is the
definition that the fast path has to equal: it plays every game again in an environment and
records the step, one row at a time.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields

import numpy as np
from rinchess_rl import NO_ACTION, Observation, Start, VectorChessEnv
from rinchess_rl.learning import ChessTransitions, record_step
from rinchess_rl.learning.transitions import ACTION_FIELDS
from rinchess_rl.replay import Episode, GameId, GameRules, PlannedGame, Recorder, stream, to_uci


class Driver:
    """Chooses legal actions: named ones if there is a script for a game, and random ones.

    Each game has its own random numbers, so neither the slots nor the order of the games
    matter.
    """

    def __init__(self, seed: int, scripts: Mapping[GameId, Sequence[str]] | None = None) -> None:
        """Use a seed and the names of the first actions of some games."""
        self.seed = seed
        self.scripts = scripts or {}

    def play(
        self,
        games: Iterable[PlannedGame],
        rules: GameRules,
        *,
        slots: int = 64,
        order: Sequence[int] | None = None,
        workers: int | None = None,
    ) -> list[Episode]:
        """Play all games to their end. ``order`` is a permutation of the slots."""
        waiting = list(games)[::-1]
        slots = min(slots, len(waiting))
        env = rules.environment(slots, workers=workers)
        recorder = Recorder(env, rules)
        playing: dict[int, PlannedGame] = {}
        finished: list[Episode] = []
        free = list(range(slots)) if order is None else [slot for slot in order if slot < slots]
        randoms = {}
        plies = [0] * slots
        while waiting or playing:
            begun = {slot: waiting.pop() for slot in free[: len(waiting)]}
            if begun:
                observation = recorder.begin(begun)
                playing |= begun
                for slot, game in begun.items():
                    key = (game.id.generation, *game.id.pair, game.id.start, game.id.leg)
                    randoms[slot] = stream(self.seed, "play", *key)
                    plies[slot] = 0
            actions = np.full(slots, NO_ACTION)
            for slot, game in playing.items():
                script = self.scripts.get(game.id, ())
                if plies[slot] < len(script):
                    actions[slot] = env.action_names(slot).index(script[plies[slot]])
                else:
                    count = int(observation.action_count[slot])
                    actions[slot] = randoms[slot].below(count)
                plies[slot] += 1
            result = env.step(actions, observation.generation)
            recorder.record(observation, actions, result)
            free = np.flatnonzero(result.done & result.stepped).tolist()
            for slot in free:
                finished.append(recorder.finish(slot))
                del playing[slot]
            observation = result.observation
        return finished


def reference_rows(rows: Sequence[tuple[Episode, int]], rules: GameRules) -> ChessTransitions:
    """Rebuild transitions with nothing but the environment and ``record_step``."""
    return stack([reference_row(episode, ply, rules) for episode, ply in rows])


def reference_row(episode: Episode, ply: int, rules: GameRules) -> ChessTransitions:
    """Play one game again up to a ply and record that step."""
    env = VectorChessEnv(
        1,
        draw_policy=rules.draw_policy,
        max_plies=rules.max_plies,
        perspective=rules.perspective,
        history=rules.history,
    )
    before = env.reset(Start(moves=to_uci(episode.start.moves)))
    codes = np.frombuffer(episode.actions, np.uint8).reshape(-1, len(ACTION_FIELDS))
    for code in codes[: ply + 1]:
        seen = np.stack([getattr(before, name)[0] for name in ACTION_FIELDS], axis=1)
        (action,) = np.flatnonzero((seen == code).all(axis=1))
        previous, actions = before, np.array([action])
        result = env.step(actions, before.generation)
        before = result.observation
    return record_step(previous, actions, result, perspective=env.perspective)


def stack(rows: Sequence[ChessTransitions]) -> ChessTransitions:
    """Join single rows, with padding for those with fewer actions."""
    values = {
        name: np.concatenate([getattr(row, name) for row in rows])
        for name in ("action", "codes", "reward", "terminated", "truncated", "reason")
    }
    return ChessTransitions(
        before=stack_observations([row.before for row in rows]),
        after=stack_observations([row.after for row in rows]),
        perspective=rows[0].perspective,
        **values,
    )


def stack_observations(rows: Sequence[Observation]) -> Observation:
    """Join observations. Squares are padded with 64 and everything else with 0."""
    width = max(row.legal_mask.shape[1] for row in rows)
    values = {}
    for field in fields(Observation):
        arrays = [getattr(row, field.name) for row in rows]
        if field.name in (*ACTION_FIELDS, "legal_mask"):
            padding = 64 if field.name in ("from_square", "to_square") else 0
            arrays = [
                np.pad(array, ((0, 0), (0, width - array.shape[1])), constant_values=padding)
                for array in arrays
            ]
        values[field.name] = np.concatenate(arrays)
    return Observation(**values)
