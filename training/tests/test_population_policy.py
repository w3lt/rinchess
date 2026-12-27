"""From values to actions, schedules, and the exact budget."""

import math
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    PILOT_VARIANTS,
    Budget,
    Exploration,
    Schedule,
    action_probabilities,
    choose,
)
from rinchess_rl.population import budget as budget_module  # noqa: E402
from rinchess_rl.population.collect import play_stream  # noqa: E402
from rinchess_rl.population.policy import schedule  # noqa: E402
from rinchess_rl.replay import GameId, stream  # noqa: E402

COLD = Exploration(0.0, 1e-3)
AGENTS = ("alpha", "beta", "gamma", "delta")
BELOW_ONE = math.nextafter(1.0, 0.0)


def chances(
    q: Sequence[float], epsilon: float, temperature: float, legal: Sequence[bool] | None = None
) -> list[float]:
    mask = np.ones(len(q), np.bool_) if legal is None else np.array(legal)
    found = action_probabilities(
        np.array([q], np.float32), mask[None], [Exploration(epsilon, temperature)]
    )
    row: list[float] = found[0].tolist()
    return row


@pytest.mark.parametrize(
    ("updates", "epsilon", "usual", "delta"),
    [
        (0, 1.0, 1.0, 1.0),
        (2_500, 0.55, 0.6, 0.7),
        (4_999, 0.10018, 0.20016, 0.40012),
        (5_000, 0.10, 0.20, 0.40),
        (15_000, 0.06, 0.125, 0.25),
        (25_000, 0.02, 0.05, 0.10),
        (37_500, 0.02, 0.05, 0.10),
        (50_000, 0.02, 0.05, 0.10),
        (10**9, 0.02, 0.05, 0.10),
    ],
)
def test_the_schedule_of_the_pilot(
    updates: int, epsilon: float, usual: float, delta: float
) -> None:
    for name in AGENTS:
        found = PILOT_VARIANTS[name].schedule.at(updates)
        assert found.epsilon == pytest.approx(epsilon, abs=1e-12)
        temperature = delta if name == "delta" else usual
        assert found.temperature == pytest.approx(temperature, abs=1e-12)


def test_knots_are_exact_and_ordered() -> None:
    for name in ("alpha", "delta"):
        for updates, expected in PILOT_VARIANTS[name].schedule.knots:
            assert PILOT_VARIANTS[name].schedule.at(updates) == expected
    with pytest.raises(ValueError, match="ascend"):
        schedule("late", (1, 1.0, 1.0))
    with pytest.raises(ValueError, match="ascend"):
        schedule("twice", (0, 1.0, 1.0), (5, 0.5, 1.0), (5, 0.1, 1.0))
    with pytest.raises(ValueError, match="ascend"):
        Schedule("empty", ())
    with pytest.raises(ValueError, match="-1 updates"):
        PILOT_VARIANTS["alpha"].schedule.at(-1)


@pytest.mark.parametrize(
    ("epsilon", "temperature"),
    [(-0.1, 1), (1.1, 1), (math.nan, 1), (0.5, 0), (0.5, -1), (0.5, math.inf), (0.5, math.nan)],
)
def test_impossible_explorations_are_errors(epsilon: float, temperature: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        Exploration(epsilon, temperature)


def test_probabilities_follow_the_formula() -> None:
    q, epsilon, temperature = [-0.5, 0.25, -2.0, 0.1], 0.3, 0.4
    weights = [math.exp(one / temperature) for one in q]
    expected = [(1 - epsilon) * one / sum(weights) + epsilon / 4 for one in weights]
    assert chances(q, epsilon, temperature) == pytest.approx(expected, rel=1e-7)


def test_padding_and_illegal_actions_never_count() -> None:
    legal = [True, False, True, False, False]
    expected = chances([0.1, 0.4], 0.2, 0.5)
    for wrong in (math.nan, math.inf, -math.inf, 1e30):
        found = chances([0.1, wrong, 0.4, wrong, wrong], 0.2, 0.5, legal)
        assert found == [expected[0], 0, expected[1], 0, 0]


def test_edges_of_the_distribution() -> None:
    assert chances([-3.0], 0.02, 0.05) == [1.0]
    assert chances([-1.0, -1.0, -1.0, -1.0], 0.0, 0.05) == [0.25] * 4
    # Without exploration at 1, values and temperatures do not matter at all.
    for temperature in (0.05, 1.0):
        assert chances([5.0, -3.0, 0.0, 1.0], 1.0, temperature) == [0.25] * 4
    huge = float(np.finfo(np.float32).max)
    assert chances([huge, -huge, huge], 0.0, 0.05) == [0.5, 0, 0.5]
    assert chances([huge, -huge], 0.5, 0.05) == [0.75, 0.25]
    # Values beyond a win are no error and are not cut off.
    assert chances([3.0, 2.0], 0.0, 1.0)[0] == pytest.approx(1 / (1 + math.exp(-1)))


def test_invalid_values_are_errors() -> None:
    with pytest.raises(ValueError, match=r"rows \[0\] have no legal action"):
        chances([1.0, 2.0], 0.5, 1.0, [False, False])
    for wrong in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="not finite"):
            chances([0.0, wrong], 1.0, 1.0)
    with pytest.raises(ValueError, match="shapes"):
        action_probabilities(np.zeros((1, 3)), np.ones((1, 2), np.bool_), [COLD])
    with pytest.raises(ValueError, match="2 rows"):
        action_probabilities(np.zeros((1, 2)), np.ones((1, 2), np.bool_), [COLD, COLD])


def test_each_row_has_its_own_exploration() -> None:
    q = np.array([[0.0, 1.0], [0.0, 1.0]])
    found = action_probabilities(q, np.ones((2, 2), np.bool_), [Exploration(1.0, 1.0), COLD])
    assert found.tolist() == [[0.5, 0.5], [0.0, 1.0]]


def test_a_draw_chooses_by_the_strict_cumulative_bound() -> None:
    chance = np.array([0.0, 0.25, 0.0, 0.5, 0.25, 0.0])
    draws = {0.0: 1, 0.2499: 1, 0.25: 3, 0.7499: 3, 0.75: 4, BELOW_ONE: 4}
    assert {draw: choose(chance, draw) for draw in draws} == draws
    # The sum can stay below a draw because of rounding.
    assert choose(np.array([0.5, 0.4999999, 0.0]), BELOW_ONE) == 1
    for wrong in (-0.1, 1.0, math.nan):
        with pytest.raises(ValueError, match=r"\[0, 1\)"):
            choose(chance, wrong)


def test_frequencies_agree_with_the_probabilities() -> None:
    q = [0.2, -0.1, 0.4, 9.0, 0.0]
    expected = np.array(chances(q, 0.1, 0.2, [True, True, True, False, True]))
    random, count = stream(0, "test-frequencies"), 40_000
    found = Counter(choose(expected, random.unit()) for _ in range(count))
    assert found[3] == 0
    positive = expected > 0
    observed = np.array([found[index] for index in range(5)])[positive]
    statistic = ((observed - count * expected[positive]) ** 2 / (count * expected[positive])).sum()
    assert statistic < 16.27  # The 99.9% quantile of chi square with 3 degrees of freedom.


def test_streams_of_players_are_independent_and_named_by_the_game() -> None:
    game = GameId("one", 3, ("alpha", "beta"), 7, 0)
    first = [play_stream(5, game, "alpha").unit() for _ in range(2)]
    assert first[0] == first[1]
    renamed = GameId("two", 3, ("alpha", "beta"), 7, 0)
    assert play_stream(5, renamed, "alpha").unit() == first[0]
    others = [
        play_stream(5, game, "beta"),
        play_stream(6, game, "alpha"),
        play_stream(5, GameId("one", 4, ("alpha", "beta"), 7, 0), "alpha"),
        play_stream(5, GameId("one", 3, ("alpha", "delta"), 7, 0), "alpha"),
        play_stream(5, GameId("one", 3, ("alpha", "beta"), 8, 0), "alpha"),
        play_stream(5, GameId("one", 3, ("alpha", "beta"), 7, 1), "alpha"),
        stream(5, "play", 3, "alpha", "beta", 7, 0),
    ]
    assert len({first[0], *(one.unit() for one in others)}) == 8


@pytest.mark.parametrize(
    ("ratio", "insertions", "expected"),
    [
        (Fraction(1), [48_000, 48_000], [(187, 32), (188, 0)]),
        (Fraction(1), [130, 126], [(0, Fraction(65, 2)), (1, 0)]),
        (Fraction(1, 2), [48_000], [(93, 48)]),
        (Fraction(1), [132_172], [(516, 19)]),
        (Fraction(1), [0], [(0, 0)]),
    ],
)
def test_the_budget_of_the_specification(
    ratio: Fraction, insertions: list[int], expected: list[tuple[int, Any]]
) -> None:
    budget, carry, found = Budget(ratio, 64, 4), 0, []
    for count in insertions:
        steps, carry = budget.spend(carry, count)
        found.append((steps, budget.rows(carry)))
    assert found == expected


RATIOS = [Fraction(1), Fraction(1, 3), Fraction(7, 5), Fraction(3, 64), Fraction(997, 1000)]


def irregular(count: int = 400) -> list[int]:
    random = np.random.default_rng(0)
    return [int(one) for one in random.choice([0, 1, 3, 95, 130, 4_097, 33_333], count)]


@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("batch", [1, 7, 64])
def test_nothing_is_lost_over_many_generations(ratio: Fraction, batch: int) -> None:
    budget, carry, steps, owed = Budget(ratio, batch, 4), 0, 0, Fraction(0)
    for insertions in irregular():
        now, carry = budget.spend(carry, insertions)
        steps += now
        owed += ratio * insertions / (4 * batch)
        assert steps == math.floor(owed)
        assert 0 <= carry < budget.units_per_step
        assert Fraction(carry, budget.units_per_step) == owed - steps


def test_a_forgotten_carry_is_found() -> None:
    wrong = mutant(budget_module, "return divmod(carry + ", "return divmod(0 * carry + ")
    budget, carry, found = wrong.Budget(Fraction(1), 64, 4), 0, 0
    for insertions in irregular():
        steps, carry = budget.spend(carry, insertions)
        found += steps
    assert found < sum(irregular()) // 256


def test_impossible_budgets_are_errors() -> None:
    for ratio in (Fraction(0), Fraction(-1), 1.0, 1):
        with pytest.raises(ValueError, match="positive Fraction"):
            Budget(ratio, 64, 4)  # type: ignore[arg-type]
    for batch in (0, 1.5, True):
        with pytest.raises(ValueError, match="batch_size"):
            Budget(Fraction(1), batch, 4)  # type: ignore[arg-type]
    budget = Budget(Fraction(1), 64, 4)
    for carry in (-1, 256):
        with pytest.raises(ValueError, match="carry"):
            budget.spend(carry, 1)
    with pytest.raises(ValueError, match="insertions"):
        budget.spend(0, -1)
