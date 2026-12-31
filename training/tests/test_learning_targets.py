"""One-step targets of double DQN for two players."""

import math

import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from rinchess_rl.learning import NonfiniteError, targets  # noqa: E402
from rinchess_rl.learning.targets import (  # noqa: E402
    legal_argmax,
    negamax_targets,
    select_values,
)
from rinchess_rl.model import select_greedy  # noqa: E402
from target_cases import CASES  # noqa: E402
from torch import Tensor  # noqa: E402

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize("name", CASES)
def test_exact_targets(name: str) -> None:
    CASES[name](targets)


MUTANTS = {
    "the minus sign is missing": (
        "y[live] -= following",
        "y[live] += following",
        {"double_q", "cutoff"},
    ),
    "the maximum of the target network": (
        "target_q.gather(1, legal_argmax(online_q, legal)[:, None])",
        "target_q.masked_fill(~legal, -torch.inf).max(1, keepdim=True).values",
        {"double_q"},
    ),
    "the online network values its own choice": (
        "target_q.gather(1, legal_argmax",
        "online_q.gather(1, legal_argmax",
        {"double_q"},
    ),
    "padding can be chosen": (
        "legal_argmax(online_q, legal)[",
        "legal_argmax(online_q, torch.ones_like(legal))[",
        {"negative_values"},
    ),
    "cutoffs are draws": (
        "return y.clamp(-1, 1)",
        "return y.masked_fill(truncated, 0).clamp(-1, 1)",
        {"cutoff"},
    ),
    "targets are not clamped": ("return y.clamp(-1, 1)", "return y", {"clamped"}),
    "rewards are ignored": ("y = reward.clone()", "y = torch.zeros_like(reward)", {"mate"}),
}


@pytest.mark.parametrize("name", MUTANTS)
def test_exact_targets_catch(name: str) -> None:
    old, new, intended = MUTANTS[name]
    broken = mutant(targets, old, new)
    failed = set()
    for case, check in CASES.items():
        try:
            check(broken)
        except AssertionError:
            failed.add(case)
    assert intended <= failed, failed


def reference(
    reward: list[float], online: list[list[float]], frozen: list[list[float]], legal: list[int]
) -> list[float]:
    """Compute targets one by one. ``legal`` is the number of actions, 0 for terminal rows."""
    found = []
    for r, chooser, judge, count in zip(reward, online, frozen, legal, strict=True):
        value = r
        if count:
            best = 0
            for action in range(count):
                if chooser[action] > chooser[best]:
                    best = action
            value = r - judge[best]
        found.append(min(1.0, max(-1.0, value)))
    return found


@pytest.mark.parametrize("device", DEVICES)
def test_batches_equal_a_loop(device: str) -> None:
    generator = torch.Generator().manual_seed(0)
    size, width = 500, 7
    # Few different numbers, so that ties are common.
    online = torch.randint(-3, 4, (size, width), generator=generator) / 2
    frozen = torch.randn(size, width, generator=generator)
    legal = torch.randint(0, width + 1, (size,), generator=generator)
    terminated = legal == 0
    truncated = ~terminated & (torch.rand(size, generator=generator) < 0.3)
    reward = terminated * torch.randint(0, 2, (size,), generator=generator).float()
    mask = torch.arange(width) < legal[:, None]
    # Padding contains numbers that would win if they were seen.
    online, frozen = online.masked_fill(~mask, 9), frozen.masked_fill(~mask, 9)
    live = ~terminated
    following = select_values(
        online[live].to(device), frozen[live].to(device), mask[live].to(device)
    )
    found = negamax_targets(
        reward.to(device), terminated.to(device), truncated.to(device), following
    )
    expected = reference(reward.tolist(), online.tolist(), frozen.tolist(), legal.tolist())
    assert found.cpu().tolist() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_the_first_of_equal_legal_actions_is_chosen(device: str) -> None:
    q = torch.tensor([[9.0, 1.0, 2.0, 2.0], [0.0, 0.0, 0.0, 0.0], [-1.0, -1.0, 0.0, -1.0]])
    legal = torch.tensor([[False, True, True, True], [True] * 4, [True, True, False, True]])
    assert legal_argmax(q.to(device), legal.to(device)).tolist() == [2, 0, 0]


def test_the_best_action_is_the_one_of_the_first_definition() -> None:
    def first_definition(q: Tensor, legal: Tensor) -> Tensor:
        masked = q.masked_fill(~legal, -torch.inf)
        is_best = legal & (masked == masked.amax(dim=1, keepdim=True))
        index = torch.arange(q.shape[1], device=q.device)
        best: Tensor = index.expand_as(q).masked_fill(~is_best, q.shape[1]).amin(dim=1)
        return best

    generator = torch.Generator().manual_seed(2)
    q = torch.randint(-2, 3, (1000, 9), generator=generator).float()
    legal = torch.rand(1000, 9, generator=generator) < 0.3
    assert not legal.any(dim=1).all()  # Rows without a legal action count too.
    found, expected = legal_argmax(q, legal), first_definition(q, legal)
    assert found.dtype == expected.dtype
    assert torch.equal(found, expected)


def test_greedy_play_chooses_the_same_actions() -> None:
    generator = torch.Generator().manual_seed(1)
    q = torch.randint(-2, 3, (1000, 9), generator=generator).float()
    legal = torch.rand(1000, 9, generator=generator) < 0.5
    legal[:, 4] = True
    assert torch.equal(legal_argmax(q, legal), select_greedy(q, legal))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("which", ["online", "target"])
def test_legal_values_must_be_finite(which: str, value: float) -> None:
    # The wrong number is not the chosen one, and clamping would hide an infinite one.
    good, bad = torch.tensor([[1.0, 0.5, 0.0]]), torch.tensor([[1.0, value, 0.0]])
    legal = torch.tensor([[True, True, False]])
    values: tuple[Tensor, Tensor] = (bad, good) if which == "online" else (good, bad)
    with pytest.raises(NonfiniteError, match=which):
        select_values(*values, legal)


def test_padding_may_contain_anything() -> None:
    q = torch.tensor([[0.25, math.nan, math.inf]])
    assert select_values(q, q, torch.tensor([[True, False, False]])).tolist() == [0.25]


def test_a_live_row_needs_a_legal_action() -> None:
    q = torch.zeros(2, 3)
    legal = torch.tensor([[True, False, False], [False, False, False]])
    with pytest.raises(ValueError, match=r"rows \[1\]"):
        select_values(q, q, legal)


def test_a_transition_is_not_terminated_and_truncated() -> None:
    yes = torch.tensor([True])
    with pytest.raises(ValueError, match="both"):
        negamax_targets(torch.zeros(1), yes, yes, torch.zeros(0))


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_every_live_row_needs_one_successor(count: int) -> None:
    # One number would otherwise be spread over all rows.
    terminated = torch.tensor([False, False, False, False, True])
    with pytest.raises(ValueError, match="4 live rows"):
        negamax_targets(torch.zeros(5), terminated, ~terminated, torch.zeros(count))


def test_arguments_stay_as_they_are() -> None:
    reward, terminated = torch.tensor([1.0, 0.0]), torch.tensor([True, False])
    negamax_targets(reward, terminated, ~terminated, torch.tensor([0.5]))
    assert reward.tolist() == [1.0, 0.0]


def test_targets_carry_no_gradient() -> None:
    q = torch.randn(1, 3, requires_grad=True)
    following = select_values(q, q, torch.ones(1, 3, dtype=torch.bool))
    no = torch.tensor([False])
    assert not following.requires_grad
    assert not negamax_targets(torch.zeros(1), no, no, following).requires_grad


def test_a_color_that_is_always_better_contradicts_only_results() -> None:
    # Why agents do not see the color: +c for White and -c for Black has no error at all
    # while games go on.
    value = torch.tensor([0.3, -0.3, 0.3, -0.3])  # White, Black, White, Black to move.
    no = torch.zeros(4, dtype=torch.bool)
    assert torch.equal(negamax_targets(torch.zeros(4), no, no, -value), value)
    assert not torch.equal(negamax_targets(torch.zeros(4), ~no, no, torch.zeros(0)), value)
