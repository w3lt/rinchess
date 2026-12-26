"""Small games whose exact values are known, to test the learner without chess.

A game maps every position that is not over to its moves, always seen by the player who is
to move. The solutions are oracles: they judge what was learned and are never a target.
Networks trained here are thrown away.
"""

from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType

import torch
from rinchess_rl.learning import Learner, LearnerConfig, TransitionBatch, legal_argmax, targets
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class Edge:
    """A move."""

    label: int
    """The index of the action."""
    reward: float
    """The result for the player who moves, 0 if the game goes on."""
    following: Hashable | None
    """The next position, or ``None`` if the game is over."""
    is_cutoff: bool = False
    """Whether an episode is cut off here, although the game goes on."""


type Game = Mapping[Hashable, tuple[Edge, ...]]
type Solution = dict[Hashable, tuple[float, ...]]


def solve(game: Game) -> Solution:
    """Return the exact value of every move by backward induction, in plain Python.

    A cutoff is ignored, because it is no part of the game.
    """
    found: Solution = {}

    def value(state: Hashable) -> float:
        if state not in found:
            found[state] = tuple(
                edge.reward if edge.following is None else -value(edge.following)
                for edge in game[state]
            )
        return max(found[state])

    for state in game:
        value(state)
    return found


def encode(
    game: Game, log: Sequence[tuple[Hashable, int]] | None = None
) -> tuple[list[Hashable], TransitionBatch[Tensor]]:
    """Return all positions and a batch whose inputs are their indices.

    The batch contains every move of the game once, or the moves in ``log``, each given by
    its position and the index of its action.
    """
    states = list(game)
    index = {state: row for row, state in enumerate(states)}
    width = 1 + max(edge.label for edges in game.values() for edge in edges)
    legal = torch.zeros(len(states), width, dtype=torch.bool)
    for state, edges in game.items():
        legal[index[state], [edge.label for edge in edges]] = True
    if log is None:
        log = [(state, edge.label) for state, edges in game.items() for edge in edges]
    moves = [next(edge for edge in game[state] if edge.label == label) for state, label in log]
    rows = torch.tensor([index[state] for state, _ in log])
    following = [index[edge.following] for edge in moves if edge.following is not None]
    after = torch.tensor(following) if following else None
    return states, TransitionBatch(
        inputs=rows,
        legal=legal[rows],
        action=torch.tensor([label for _, label in log]),
        reward=torch.tensor([edge.reward for edge in moves]),
        terminated=torch.tensor([edge.following is None for edge in moves]),
        truncated=torch.tensor([edge.is_cutoff for edge in moves]),
        next_inputs=after,
        next_legal=None if after is None else legal[after],
    )


class Table(nn.Module):
    """A number for every action in every position."""

    def __init__(self, states: int, actions: int) -> None:
        """Begin with zeros."""
        super().__init__()
        self.q = nn.Parameter(torch.zeros(states, actions))

    def forward(self, index: Tensor) -> Tensor:
        """Return the rows of some positions."""
        return self.q[index]


def sweep(q: Tensor, batch: TransitionBatch[Tensor], module: ModuleType = targets) -> Tensor:
    """Back all moves of a batch up at once, from values that stay as they are meanwhile.

    ``module`` provides the calculation of the targets, so that wrong ones can be tried.
    """
    following = torch.zeros(0)
    if batch.next_inputs is not None:
        after = q[batch.next_inputs]
        following = module.select_values(after, after, batch.next_legal)
    found = q.clone()
    found[batch.inputs, batch.action] = module.negamax_targets(
        batch.reward, batch.terminated, batch.truncated, following
    )
    return found


def chain(length: int, result: float, cutoffs: Collection[int] = ()) -> Game:
    """Return positions with one move each. The last move ends the game with a result."""
    return {
        n: (Edge(0, 0.0, n + 1, n in cutoffs) if n < length - 1 else Edge(0, result, None),)
        for n in range(length)
    }


def trap() -> Game:
    """Return a tempting move that loses to one reply, next to a certain draw."""
    return {
        "root": (Edge(0, 0.0, "trapped"), Edge(1, 0.0, "quiet")),
        "trapped": (Edge(0, 0.0, "won"), Edge(1, 1.0, None)),  # A blunder, and the refutation.
        "won": (Edge(0, 1.0, None),),
        "quiet": (Edge(0, 0.0, None),),
    }


_LINES = [0o007, 0o070, 0o700, 0o111, 0o222, 0o444, 0o421, 0o124]
_FULL = 0o777


def tic_tac_toe() -> Game:
    """Return all positions that can be reached and are not over.

    A position consists of the squares of the player to move and those of the opponent.
    """
    game: dict[Hashable, tuple[Edge, ...]] = {}
    waiting = [(0, 0)]
    while waiting:
        state = waiting.pop()
        if state in game:
            continue
        own, other = state
        edges = []
        for square in range(9):
            if (own | other) >> square & 1:
                continue
            after = own | 1 << square
            if any(after & line == line for line in _LINES):
                edges.append(Edge(square, 1.0, None))
            elif after | other == _FULL:
                edges.append(Edge(square, 0.0, None))
            else:
                edges.append(Edge(square, 0.0, (other, after)))
                waiting.append((other, after))
        game[state] = tuple(edges)
    return game


@dataclass(frozen=True, slots=True)
class Judgement:
    """How far values are from the exact ones."""

    agreement: float
    """The share of positions whose greedy move is optimal. All tied moves are."""
    error: float
    """The mean absolute error of all legal moves."""


def judge(q: Tensor, game: Game, solution: Solution) -> Judgement:
    """Compare values, one row for each position of the game, with the solution."""
    legal = torch.zeros_like(q, dtype=torch.bool)
    exact = torch.zeros_like(q)
    for row, (state, edges) in enumerate(game.items()):
        labels = [edge.label for edge in edges]
        legal[row, labels] = True
        exact[row, labels] = torch.tensor(solution[state])
    chosen = exact.gather(1, legal_argmax(q, legal)[:, None])[:, 0]
    best = exact.masked_fill(~legal, -torch.inf).amax(dim=1)
    return Judgement(
        agreement=(chosen == best).double().mean().item(),
        error=(q - exact)[legal].abs().double().mean().item(),
    )


def train_tic_tac_toe(seed: int, updates: int, size: int = 64) -> Judgement:
    """Train a small network on uniformly drawn moves with the pilot values, and judge it."""
    game = tic_tac_toe()
    states, moves = encode(game)
    squares = torch.tensor(
        [[mask >> n & 1 for mask in state for n in range(9)] for state in states]  # type: ignore[attr-defined]
    ).float()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        network = nn.Sequential(
            nn.Linear(18, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 9)
        )
    learner: Learner[Tensor] = Learner(network, LearnerConfig())
    generator = torch.Generator().manual_seed(seed)
    # Which successor belongs to a move, or -1 if it ends the game.
    live = ~moves.terminated
    successor = torch.where(live, live.cumsum(0) - 1, -1)
    assert moves.next_inputs is not None
    assert moves.next_legal is not None
    for _ in range(updates):
        rows = torch.randint(len(moves.action), (size,), generator=generator)
        after = successor[rows]
        after = after[after >= 0]
        learner.update(
            TransitionBatch(
                inputs=squares[moves.inputs[rows]],
                legal=moves.legal[rows],
                action=moves.action[rows],
                reward=moves.reward[rows],
                terminated=moves.terminated[rows],
                truncated=moves.truncated[rows],
                next_inputs=squares[moves.next_inputs[after]] if len(after) else None,
                next_legal=moves.next_legal[after] if len(after) else None,
            )
        )
    with torch.no_grad():
        return judge(learner.online(squares), game, solve(game))
