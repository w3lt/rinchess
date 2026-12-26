"""From a step of the environment to a batch for the learner."""

from dataclasses import dataclass, fields

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from rinchess_rl.env import CONTEXT_FIELDS, Observation, StepResult
from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.learner import TransitionBatch
from rinchess_rl.model.inputs import ModelInputs

ACTION_FIELDS = ("action_kind", "claim_rule", "from_square", "to_square", "promotion")
"""What identifies an action, in the order of the tensor contract."""

_SIDE = CONTEXT_FIELDS.index("side_to_move")


@dataclass(frozen=True, slots=True, eq=False)
class ChessTransitions:
    """What ``B`` players saw and did, and what the next player sees.

    The index of an action means nothing without its observation. Therefore the five numbers
    that identify the action are recorded too, and ``encode`` compares them.
    """

    before: Observation
    action: NDArray[np.int64]
    """``[B]``: an index of the actions in ``before``."""
    codes: NDArray[np.uint8]
    """``[B, 5]``: ``ACTION_FIELDS`` of what was played."""
    reward: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]
    reason: NDArray[np.uint8]
    """``[B]``: why the episode ended, see ``END_REASONS``, or 0. Only for diagnostics."""
    after: Observation
    """The state after the step and before any reset, also for games that are over."""
    perspective: str
    """That of the environment."""

    @property
    def side(self) -> NDArray[np.int32]:
        """Who acted, 0 White and 1 Black. Only for diagnostics, as agents do not see it."""
        return self.before.context[:, _SIDE]

    def encode(self, agent: Agent) -> TransitionBatch[ModelInputs]:
        """Prepare both observations for an agent, on its device.

        Raises ``ValueError`` if an action is not the one that was recorded, or if a game
        goes on with the same player.
        """
        self._check()
        live = np.flatnonzero(~self.terminated)
        device = next(agent.parameters()).device

        def move(array: NDArray[np.generic]) -> Tensor:
            return torch.from_numpy(array).to(device)

        inputs = agent.prepare(self.before, perspective=self.perspective)
        following = None
        if len(live):
            after = take_rows(self.after, live)
            following = agent.prepare(after, perspective=self.perspective)
        return TransitionBatch(
            inputs=inputs,
            legal=inputs.legal_mask,
            action=move(self.action),
            reward=move(self.reward),
            terminated=move(self.terminated),
            truncated=move(self.truncated),
            next_inputs=following,
            next_legal=None if following is None else following.legal_mask,
        )

    def _check(self) -> None:
        width = self.before.legal_mask.shape[1]
        if ((self.action < 0) | (self.action >= width)).any() or not np.array_equal(
            action_codes(self.before, self.action), self.codes
        ):
            raise ValueError("an action does not have the recorded descriptor")
        live = ~self.terminated
        if (self.side[live] == self.after.context[live, _SIDE]).any():
            raise ValueError("a game that goes on must go on with the other player")


def action_codes(observation: Observation, action: NDArray[np.int64]) -> NDArray[np.uint8]:
    """Return ``ACTION_FIELDS`` of one action for each row, ``[B, 5]``."""
    rows = np.arange(len(action))
    return np.stack([getattr(observation, name)[rows, action] for name in ACTION_FIELDS], axis=1)


def record_step(
    before: Observation, actions: NDArray[np.int64], result: StepResult, *, perspective: str
) -> ChessTransitions:
    """Record the slots that acted. ``perspective`` is ``VectorChessEnv.perspective``."""
    rows = np.flatnonzero(result.stepped)
    if len(rows) == 0:
        raise ValueError("no slot has acted")
    seen = take_rows(before, rows)
    action = np.asarray(actions)[rows].astype(np.int64)
    return ChessTransitions(
        before=seen,
        action=action,
        codes=action_codes(seen, action),
        reward=result.reward[rows],
        terminated=result.terminated[rows],
        truncated=result.truncated[rows],
        reason=result.reason[rows],
        after=take_rows(result.observation, rows),
        perspective=perspective,
    )


def take_rows(observation: Observation, rows: NDArray[np.integer]) -> Observation:
    """Return copies of some rows, without places for actions that none of them has."""
    values = {field.name: getattr(observation, field.name)[rows] for field in fields(observation)}
    width = max(1, int(values["action_count"].max(initial=0)))
    for name in (*ACTION_FIELDS, "legal_mask"):
        values[name] = values[name][:, :width]
    return Observation(**values)


@dataclass(frozen=True, slots=True)
class ColorMeans:
    """The mean value for the players of each color, or ``None`` without any.

    By symmetry, neither color is better in itself. Different means can come from different
    positions, but a difference that grows without results to explain it is a warning: values
    of +c for White and -c for Black satisfy every target that is not the end of a game.
    """

    white: float | None
    black: float | None
    white_rows: int
    black_rows: int


def mean_by_color(values: Tensor, side: NDArray[np.integer]) -> ColorMeans:
    """Average ``[B]`` values, such as ``Evaluation.state_values``, for each color."""
    found = values.detach().cpu().double().numpy()
    means = [
        float(found[side == color].mean()) if (side == color).any() else None for color in (0, 1)
    ]
    return ColorMeans(means[0], means[1], int((side == 0).sum()), int((side == 1).sum()))
