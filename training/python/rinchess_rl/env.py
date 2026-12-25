"""Many chess episodes behind one call."""

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from rinchess_rl import _native
from rinchess_rl._native import BatchError
from rinchess_rl.dataset import Dataset

type DrawPolicy = Literal["auto", "explicit"]
type Perspective = Literal["actor", "absolute"]

CONTEXT_FIELDS: tuple[str, ...] = tuple(_native.CONTEXT_FIELDS)
"""The names of the columns of ``Observation.context``."""

END_REASONS: Mapping[int, str] = MappingProxyType(dict(_native.END_REASONS))
"""The names of the values of ``StepResult.reason``."""

MODEL_INPUTS: tuple[str, ...] = (
    "pieces",
    "history_pieces",
    "history_valid",
    "context",
    "from_square",
    "to_square",
    "promotion",
    "action_kind",
    "claim_rule",
    "legal_mask",
)
"""The fields of an observation that a model may see. All others are bookkeeping."""


@dataclass(frozen=True, slots=True)
class Start:
    """Where an episode starts: a position and the legal moves that follow.

    The moves are part of the history, so they count for repetitions, but not for the
    length of the episode.
    """

    fen: str | None = None
    """The position before the moves, or ``None`` for the initial position."""
    moves: str = ""
    """Moves in UCI notation, separated by spaces."""


@dataclass(frozen=True, slots=True, eq=False)
class Observation:
    """What is visible in each of ``B`` slots, with ``H`` positions and ``M`` actions.

    Rows of inactive slots are empty: no pieces, no valid history, no actions. A game
    that is over has a position but no actions. See the table in ``README.md``.
    """

    pieces: NDArray[np.uint8]
    """``[B, 64]``: 0 empty, 1-6 own and 7-12 opposing pawn to king."""
    history_pieces: NDArray[np.uint8]
    """``[B, H, 64]``: the same for the newest positions, the current one first."""
    history_valid: NDArray[np.bool_]
    """``[B, H]``: whether there is such a position."""
    context: NDArray[np.int32]
    """``[B, 11]``: see ``CONTEXT_FIELDS``."""
    from_square: NDArray[np.uint8]
    """``[B, M]``: 0-63, or 64 without a square."""
    to_square: NDArray[np.uint8]
    """``[B, M]``: 0-63, or 64 without a square."""
    promotion: NDArray[np.uint8]
    """``[B, M]``: 0 none, 1 knight, 2 bishop, 3 rook, 4 queen."""
    action_kind: NDArray[np.uint8]
    """``[B, M]``: 0 padding, 1 move, 2 claim, 3 claim by declaring a move."""
    claim_rule: NDArray[np.uint8]
    """``[B, M]``: 0 none, 1 threefold repetition, 2 fifty moves."""
    legal_mask: NDArray[np.bool_]
    """``[B, M]``: whether the action exists."""
    action_count: NDArray[np.int32]
    """``[B]``: the number of actions."""
    generation: NDArray[np.int64]
    """``[B]``: identifies the state of each slot, for ``VectorChessEnv.step``."""

    def model_inputs(self) -> dict[str, NDArray[Any]]:
        """Return the arrays that a model may see."""
        return {name: getattr(self, name) for name in MODEL_INPUTS}

    def nbytes(self) -> int:
        """Return the memory of all arrays."""
        return sum(getattr(self, field.name).nbytes for field in fields(self))


@dataclass(frozen=True, slots=True, eq=False)
class StepResult:
    """What a step did. All arrays have the shape ``[B]``.

    Where ``stepped`` is false, the slot was left alone and the other arrays are 0.
    """

    observation: Observation
    """The state after the step, seen by the player who is now to move."""
    stepped: NDArray[np.bool_]
    """Whether the slot acted."""
    actor: NDArray[np.uint8]
    """Who acted: 0 White, 1 Black."""
    reward: NDArray[np.float32]
    """The reward of that player: 1 for a win, -1 for a loss, otherwise 0."""
    terminated: NDArray[np.bool_]
    """The game is over. The next state has no value and no actions."""
    truncated: NDArray[np.bool_]
    """The episode was cut off. The next state has a value and legal actions."""
    reason: NDArray[np.uint8]
    """Why the episode ended, see ``END_REASONS``, or 0."""

    @property
    def done(self) -> NDArray[np.bool_]:
        """Whether the slot has to be reset before it can act again."""
        return self.terminated | self.truncated


def default_workers() -> int:
    """Return the number of threads that is used by default, at most 4."""
    return min(4, os.cpu_count() or 1)


class VectorChessEnv:
    """A fixed number of slots with one episode each.

    Slots are inactive until they are reset, and episodes that are over stay as they
    are until then. Nothing is reset automatically. A call that raises ``BatchError``
    has changed nothing.

    Returned arrays belong to the caller and are never changed. An environment may be
    used by one thread at a time; other Python threads run while it works.
    """

    def __init__(
        self,
        slots: int,
        *,
        draw_policy: DrawPolicy = "auto",
        max_plies: int | None = None,
        perspective: Perspective = "actor",
        history: Literal[1, 4, 8] = 1,
        workers: int | None = None,
    ) -> None:
        """Create an environment.

        ``draw_policy="auto"`` ends a game as soon as a draw can be claimed.
        ``"explicit"`` offers claims as actions. ``max_plies`` cuts episodes off,
        without counting the moves before the start. ``workers`` limits the threads
        and never influences results.
        """
        self.slots = slots
        self.draw_policy = draw_policy
        self.max_plies = max_plies
        self.perspective = perspective
        self.history = history
        self.workers = default_workers() if workers is None else workers
        self._native = _native.VectorEnv(
            slots,
            draw_policy=draw_policy,
            max_plies=max_plies,
            perspective=perspective,
            history=history,
            workers=self.workers,
        )

    def _slots(self, slots: Iterable[int] | None) -> list[int]:
        return list(range(self.slots)) if slots is None else [int(slot) for slot in slots]

    def reset(
        self,
        starts: Start | Sequence[Start] | None = None,
        slots: Iterable[int] | None = None,
        *,
        allow_terminal: bool = False,
    ) -> Observation:
        """Start new episodes in the given slots, by default in all.

        ``starts`` is one start for all of them or a sequence with one for each. The
        default is the initial position. A start where the game is over, or drawn under
        automatic claims, is an error unless ``allow_terminal`` is set for debugging.
        Such a slot has no actions.
        """
        chosen = self._slots(slots)
        if starts is None or isinstance(starts, Start):
            starts = [starts or Start()] * len(chosen)
        pairs = [(start.fen, start.moves) for start in starts]
        return Observation(**self._native.reset(chosen, pairs, allow_terminal))

    def reset_from(
        self, dataset: Dataset, indices: Iterable[int], slots: Iterable[int] | None = None
    ) -> Observation:
        """Start new episodes from a dataset, one index for each slot."""
        chosen = [int(index) for index in indices]
        return Observation(**self._native.reset_from(self._slots(slots), dataset.native, chosen))

    def deactivate(self, slots: Iterable[int]) -> Observation:
        """Empty some slots until they are reset."""
        return Observation(**self._native.deactivate(self._slots(slots)))

    def step(self, actions: NDArray[np.integer[Any]], generations: NDArray[np.int64]) -> StepResult:
        """Perform one action in every slot whose action is not ``NO_ACTION``.

        ``generations`` is ``Observation.generation`` of the observation for which the
        actions were chosen. An action for an outdated observation is an error, even if
        its index would be valid now.
        """
        actions = np.asarray(actions)
        if not np.issubdtype(actions.dtype, np.integer):
            raise TypeError(f"actions must be integers, not {actions.dtype}")
        generations = np.asarray(generations)
        if generations.dtype != np.int64:
            raise TypeError(f"generations must be int64, not {generations.dtype}")
        indices = actions.astype(np.int64)
        if actions.dtype.kind == "u" and (indices < 0).any():
            # Numbers from 2**63 become negative, and the largest one NO_ACTION.
            slots = np.flatnonzero(indices < 0).tolist()
            raise BatchError(
                f"nothing was changed because the actions of slots {slots} exceed int64"
            )
        transition, observation = self._native.step(indices, generations)
        return StepResult(observation=Observation(**observation), **transition)

    def observe(self) -> Observation:
        """Return the current state of all slots again."""
        return Observation(**self._native.observe())

    def random_actions(self, seed: int) -> NDArray[np.int64]:
        """Choose uniformly among the legal actions, or ``NO_ACTION`` without any.

        The choice depends on the seed, the slot, and the generation of the slot.
        """
        return self._native.random_actions(seed)

    def action_names(self, slot: int) -> list[str]:
        """Return the actions of a slot, such as ``e2e4`` or ``claim:fifty-move-rule``.

        Moves are in UCI notation, whatever the perspective.
        """
        return self._native.action_names(slot)

    def diagnostics(self, slot: int) -> dict[str, Any]:
        """Return the complete state of a slot, which is not for models."""
        return self._native.diagnostics(slot)
