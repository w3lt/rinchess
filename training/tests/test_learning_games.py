"""Exact games: solved independently, and learned with the code that learns chess."""

from collections import Counter
from functools import cache
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from rinchess_rl.learning import Learner, LearnerConfig, legal_argmax, targets  # noqa: E402
from toy_games import (  # noqa: E402
    Edge,
    Game,
    Table,
    chain,
    encode,
    judge,
    solve,
    sweep,
    tic_tac_toe,
    train_tic_tac_toe,
    trap,
)
from torch import Tensor  # noqa: E402

TIC_TAC_TOE = tic_tac_toe()
LINES = ["012", "345", "678", "036", "147", "258", "048", "246"]


def values(game: Game, sweeps: int, module: ModuleType = targets) -> dict[object, float]:
    """Return the value of each position after some synchronous backups from zero."""
    states, batch = encode(game)
    q = torch.zeros(len(states), batch.legal.shape[1])
    for _ in range(sweeps):
        q = sweep(q, batch, module)
    legal = torch.zeros_like(q, dtype=torch.bool)
    legal[batch.inputs, batch.action] = True
    best = q.gather(1, legal_argmax(q, legal)[:, None])[:, 0]
    return dict(zip(states, best.tolist(), strict=True))


# Forced lines


@pytest.mark.parametrize(
    ("result", "expected"), [(1.0, [1.0, -1.0, 1.0, -1.0, 1.0]), (0.0, [0.0] * 5)]
)
def test_forced_results_change_their_sign_with_every_ply(
    result: float, expected: list[float]
) -> None:
    game = chain(5, result)
    # Position 4 is the last one. One ply earlier, the other player is to move.
    assert [max(solve(game)[n]) for n in (4, 3, 2, 1, 0)] == expected
    assert [values(game, 5)[n] for n in (4, 3, 2, 1, 0)] == expected


def test_a_result_moves_one_ply_with_every_sweep() -> None:
    game = chain(6, 1.0)
    for sweeps in range(7):
        known = [n for n, value in values(game, sweeps).items() if value != 0]
        assert set(known) == set(range(6 - sweeps, 6))


def test_a_cutoff_passes_the_result_on() -> None:
    assert values(chain(6, 1.0, cutoffs={2}), 6) == values(chain(6, 1.0), 6)


def test_forced_lines_catch_wrong_targets() -> None:
    expected = values(chain(5, 1.0, cutoffs={2}), 5)
    no_sign = mutant(targets, "y[live] -= following", "y[live] += following")
    assert values(chain(5, 1.0, cutoffs={2}), 5, no_sign)[3] == 1.0 != expected[3]
    draws = mutant(
        targets, "return y.clamp(-1, 1)", "return y.masked_fill(truncated, 0).clamp(-1, 1)"
    )
    assert values(chain(5, 1.0, cutoffs={2}), 5, draws)[0] == 0.0 != expected[0]


# The trap


def test_the_oracle_refuses_the_trap() -> None:
    assert solve(trap())["root"] == (-1.0, 0.0)


def test_a_learner_refuses_a_trap_that_worked_in_most_games() -> None:
    game = trap()
    # The opponent usually blundered, so the average result speaks for the trap.
    log = [("root", 0), ("trapped", 0), ("won", 0)] * 20
    log += [("root", 0), ("trapped", 1)] + [("root", 1), ("quiet", 0)] * 21
    results = {"trap": (20 * 1 + 1 * -1) / 21, "safe": 0.0}
    assert results["trap"] > 0.9 > results["safe"]

    states, batch = encode(game, log)
    table = Table(len(states), batch.legal.shape[1])
    config = LearnerConfig(first_rate=0.02, last_rate=0.02, polyak=0.1, weight_decay=0.0)
    learner: Learner[Tensor] = Learner(table, config)
    for _ in range(600):
        learner.update(batch)
    root = table.q[states.index("root")].tolist()
    assert root[0] == pytest.approx(-1.0, abs=0.05)
    assert root[1] == pytest.approx(0.0, abs=0.05)


# Tic-tac-toe


@cache
def minimax(board: str) -> int:
    """Return the result for X, who maximizes while O minimizes. Knows nothing of the rest."""
    for line in LINES:
        marks = {board[int(square)] for square in line}
        if marks in ({"X"}, {"O"}):
            return 1 if marks == {"X"} else -1
    if "." not in board:
        return 0
    mark = "X" if board.count("X") == board.count("O") else "O"
    children = [board[:n] + mark + board[n + 1 :] for n in range(9) if board[n] == "."]
    return (max if mark == "X" else min)(map(minimax, children))


def boards(state: tuple[int, int]) -> tuple[str, int]:
    """Return a position as text, and 1 if X is to move or -1 for O."""
    own, other = state
    is_x = own.bit_count() == other.bit_count()
    marks = ("X", "O") if is_x else ("O", "X")
    text = "".join(
        marks[0] if own >> n & 1 else marks[1] if other >> n & 1 else "." for n in range(9)
    )
    return text, 1 if is_x else -1


def test_tic_tac_toe_has_the_known_size() -> None:
    # 5,478 positions, of which 626 are won by X, 316 by O, and 16 drawn on a full board.
    assert len(TIC_TAC_TOE) == 5478 - 626 - 316 - 16
    ends: Counter[str] = Counter()
    seen = set()
    for state, edges in TIC_TAC_TOE.items():
        text, sign = boards(state)  # type: ignore[arg-type]
        for edge in edges:
            if edge.following is None:
                after = text[: edge.label] + ("X" if sign > 0 else "O") + text[edge.label + 1 :]
                if after not in seen:
                    seen.add(after)
                    ends["draw" if edge.reward == 0 else "X" if sign > 0 else "O"] += 1
    assert ends == {"X": 626, "O": 316, "draw": 16}


def test_an_independent_minimax_agrees_everywhere() -> None:
    solution = solve(TIC_TAC_TOE)
    for state, q in solution.items():
        text, sign = boards(state)  # type: ignore[arg-type]
        assert max(q) == sign * minimax(text), text
    assert max(solution[0, 0]) == 0
    assert set(solution[0, 0]) == {0.0}  # Every first move draws.


def test_the_solution_is_a_fixed_point_of_every_backup() -> None:
    solution = solve(TIC_TAC_TOE)
    states, batch = encode(TIC_TAC_TOE)
    assert len(batch.action) == sum(len(edges) for edges in TIC_TAC_TOE.values())
    q = torch.zeros(len(states), 9)
    for row, state in enumerate(states):
        for edge, value in zip(TIC_TAC_TOE[state], solution[state], strict=True):
            q[row, edge.label] = value
    assert torch.equal(sweep(q, batch), q)
    wrong = mutant(targets, "y[live] -= following", "y[live] += following")
    assert not torch.equal(sweep(q, batch, wrong), q)


def test_sweeps_from_zero_solve_tic_tac_toe() -> None:
    found = values(TIC_TAC_TOE, 9)
    assert found == {state: max(q) for state, q in solve(TIC_TAC_TOE).items()}


def test_a_small_learner_improves_reproducibly() -> None:
    # A smoke test. How well it learns is reported by examples/learner_check.py.
    # The first 500 updates are the warm-up of the learning rate.
    before = train_tic_tac_toe(seed=0, updates=0)
    after = train_tic_tac_toe(seed=0, updates=1500)
    assert after == train_tic_tac_toe(seed=0, updates=1500)
    assert after.agreement > before.agreement + 0.05
    assert after.error < before.error - 0.1


def test_all_tied_moves_count_as_optimal() -> None:
    game: Game = {
        0: (Edge(0, 0.0, None), Edge(1, 0.0, None), Edge(2, -1.0, None)),
        1: (Edge(0, 1.0, None), Edge(1, 0.0, None)),
    }
    solution = solve(game)
    second = judge(torch.tensor([[0.1, 0.2, 0.0], [0.5, 0.0, 9.0]]), game, solution)
    assert second.agreement == 1.0
    assert second.error == pytest.approx((0.1 + 0.2 + 1.0 + 0.5 + 0.0) / 5)
    wrong = judge(torch.tensor([[0.1, 0.0, 0.2], [0.5, 0.0, 9.0]]), game, solution)
    assert wrong.agreement == 0.5
