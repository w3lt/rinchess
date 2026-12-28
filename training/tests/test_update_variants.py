"""Every way to compute an update gives the same numbers as the learner itself."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import update_checks  # noqa: E402
import update_fixtures  # noqa: E402
import update_variants  # noqa: E402
from rinchess_rl import VectorChessEnv  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    ChessTransitions,
    Learner,
    NonfiniteError,
    record_step,
)
from rinchess_rl.learning.learner import Evaluation  # noqa: E402
from rinchess_rl.learning.state import differences  # noqa: E402
from rinchess_rl.model import ModelInputs  # noqa: E402
from torch import Tensor  # noqa: E402

CPU = torch.device("cpu")
EXACT = 1e-12
"""Allowed difference between two orders of the same sums with 64 bits."""


@pytest.fixture(scope="module")
def batches() -> list[ChessTransitions]:
    return update_fixtures.make_batches(3, rows=16)


def finished(batch: ChessTransitions, rows: Any) -> ChessTransitions:
    """Return the batch as if the games of these rows had been won."""
    terminated, truncated = batch.terminated.copy(), batch.truncated.copy()
    reward = batch.reward.copy()
    terminated[rows], truncated[rows], reward[rows] = True, False, 1
    return replace(batch, terminated=terminated, truncated=truncated, reward=reward)


def by_pieces(batch: ChessTransitions) -> Any:
    return np.argsort((batch.before.pieces > 0).sum(axis=1), kind="stable")


def openings(rows: int) -> ChessTransitions:
    env = VectorChessEnv(rows, history=8, draw_policy="auto")
    observation = env.reset()
    actions = env.random_actions(0)
    result = env.step(actions, observation.generation)
    return record_step(observation, actions, result, perspective=env.perspective)


type Found = tuple[Evaluation, dict[str, Tensor]]


def exact(
    batch: ChessTransitions,
    compute: Callable[[Learner[ModelInputs], ChessTransitions], Evaluation],
    network: str = "free",
) -> Found:
    """Compute gradients with 64 bits."""
    state = update_fixtures.start_state(network)
    with update_checks.double_precision():
        learner = update_checks.widened(state, network)
        found = compute(learner, update_checks.widened_rewards(batch))
        gradients = {}
        for name, parameter in learner.online.named_parameters():
            assert parameter.grad is not None, name
            assert parameter.grad.dtype == torch.float64
            gradients[name] = parameter.grad.clone()
    return found, gradients


def by_the_learner(learner: Learner[ModelInputs], batch: ChessTransitions) -> Evaluation:
    return learner.compute_gradients(batch.encode(update_fixtures.agent_of(learner)))


def require_equal(one: Found, two: Found) -> None:
    assert abs(one[0].loss - two[0].loss) < EXACT
    assert one[0].clamped == two[0].clamped
    for name in ("predictions", "targets", "state_values"):
        first, second = getattr(one[0], name), getattr(two[0], name)
        assert first.dtype == second.dtype == torch.float64
        assert (first - second).abs().max() < EXACT, name
    assert one[1].keys() == two[1].keys()
    for name, gradient in one[1].items():
        assert (gradient - two[1][name]).abs().max() < EXACT, name


def grouped(kind: update_variants.Kind) -> Callable[..., Evaluation]:
    return lambda learner, batch: update_variants.grouped_gradients(
        learner, batch, update_variants.plan(batch, kind)
    )


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
@pytest.mark.parametrize("kind", update_variants.KINDS)
def test_groups_equal_one_batch(
    kind: update_variants.Kind, network: str, batches: list[ChessTransitions]
) -> None:
    batch = finished(batches[0], [3])
    require_equal(exact(batch, grouped(kind), network), exact(batch, by_the_learner, network))


def test_unequal_groups_use_the_original_size(batches: list[ChessTransitions]) -> None:
    def compute(learner: Learner[ModelInputs], batch: ChessTransitions) -> Evaluation:
        plan = update_variants.arrange(batch, (5,))
        assert [one.rows for one in plan.groups] == [slice(0, 5), slice(5, 16)]
        return update_variants.grouped_gradients(learner, batch, plan)

    require_equal(exact(batches[1], compute), exact(batches[1], by_the_learner))


@pytest.mark.parametrize("count", [8, 16])
def test_groups_of_finished_games_have_no_successors(
    count: int, batches: list[ChessTransitions]
) -> None:
    batch = finished(batches[0], by_pieces(batches[0])[:count])
    plan = update_variants.plan(batch, "split")
    assert plan.groups[0].following == slice(0, 0)
    require_equal(exact(batch, grouped("split")), exact(batch, by_the_learner))


@pytest.mark.parametrize("kind", update_variants.KINDS)
def test_equal_piece_counts(kind: update_variants.Kind) -> None:
    batch = openings(16)
    assert ((batch.before.pieces > 0).sum(axis=1) == 32).all()
    require_equal(exact(batch, grouped(kind)), exact(batch, by_the_learner))


def test_a_single_row_is_one_group(batches: list[ChessTransitions]) -> None:
    batch = update_variants.reorder(batches[0], np.array([2]))
    for kind in update_variants.KINDS:
        assert len(update_variants.plan(batch, kind).groups) == 1
    require_equal(exact(batch, grouped("split")), exact(batch, by_the_learner))


def test_the_kinds_have_their_shapes() -> None:
    (batch,) = update_fixtures.make_batches(1)
    pieces = np.sort((batch.before.pieces > 0).sum(axis=1))
    widest = int(batch.before.action_count.max())

    (whole,) = update_variants.plan(batch, "control").groups
    assert (whole.rows, whole.pieces, whole.actions) == (slice(0, 64), pieces[-1], widest)

    full = update_variants.plan(batch, "split-full").groups
    assert [one.rows for one in full] == [slice(0, 32), slice(32, 64)]
    assert {(one.pieces, one.actions) for one in full} == {(pieces[-1], widest)}

    natural = update_variants.plan(batch, "split").groups
    assert [one.rows for one in natural] == [slice(0, 32), slice(32, 64)]
    assert [one.pieces for one in natural] == [pieces[31], pieces[63]]
    assert natural[0].pieces < natural[1].pieces

    preset = update_variants.plan(batch, "preset").groups
    assert len(preset) == 2
    assert preset[0].rows.stop % 8 == 0
    assert preset[0].pieces % 4 == 0
    assert all(one.actions % 8 == 0 and one.next_actions % 8 == 0 for one in preset)
    # The split saves at least as much work on pairs as any other multiple of eight.
    costs = [k * pieces[k - 1] ** 2 + (64 - k) * pieces[-1] ** 2 for k in range(8, 64, 8)]
    chosen = preset[0].rows.stop
    assert costs[chosen // 8 - 1] == min(costs)


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_cut_inputs_have_the_same_values(network: str, batches: list[ChessTransitions]) -> None:
    batch = update_variants.reorder(batches[0], by_pieces(batches[0]))
    state = update_fixtures.start_state(network)
    with update_checks.double_precision(), torch.no_grad():
        learner = update_checks.widened(state, network)
        inputs = batch.encode(update_fixtures.agent_of(learner)).inputs
        pieces = int(inputs.piece_mask[:6].sum(dim=1).max())
        actions = int(inputs.legal_mask[:6].sum(dim=1).max())
        assert pieces < inputs.piece_mask.shape[1]
        part = update_variants.cut(inputs, slice(0, 6), pieces, actions)
        assert part.piece_to_piece is not None
        assert part.piece_to_piece.shape[:3] == (6, pieces, pieces)
        expected = learner.online(inputs)[:6]
        assert not expected[:, actions:].any()
        assert (learner.online(part) - expected[:, :actions]).abs().max() < EXACT


def test_a_late_failure_leaves_nothing(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    learner = update_fixtures.fresh_learner(state, "free", CPU)
    passes = []

    def spoil(_: object, __: object, q: Tensor) -> Tensor:
        if torch.is_grad_enabled():
            passes.append(len(q))
        return q * torch.nan if len(passes) == 2 else q

    handle = learner.online.register_forward_hook(spoil)
    with pytest.raises(NonfiniteError, match="current states"):
        update_variants.grouped_gradients(
            learner, batches[0], update_variants.plan(batches[0], "split")
        )
    handle.remove()
    assert passes == [8, 8]
    assert all(parameter.grad is None for parameter in learner.online.parameters())
    assert differences(learner.capture(), state) == []
    with pytest.raises(RuntimeError, match="no completed gradients"):
        learner.apply_gradients()
    learner.update(batches[0].encode(update_fixtures.agent_of(learner)))


def test_targets_are_checked_before_any_gradient(batches: list[ChessTransitions]) -> None:
    learner = update_fixtures.fresh_learner(update_fixtures.start_state("free"), "free", CPU)
    calls: list[bool] = []

    def spoil(_: object, __: object, q: Tensor) -> Tensor:
        calls.append(torch.is_grad_enabled())
        return q * torch.nan if len(calls) == 2 else q

    handle = learner.online.register_forward_hook(spoil)
    with pytest.raises(NonfiniteError, match="successors"):
        update_variants.grouped_gradients(
            learner, batches[0], update_variants.plan(batches[0], "split")
        )
    handle.remove()
    assert calls == [False, False]


def test_one_step_for_each_batch(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    learner = update_fixtures.fresh_learner(state, "free", CPU)
    update_variants.grouped_gradients(
        learner, batches[0], update_variants.plan(batches[0], "split")
    )
    learner.apply_gradients()
    after = learner.capture()
    assert after.updates == state.updates + 1
    assert {step.item() for step in after.optimizer.steps.values()} == {state.updates + 1}


def test_nothing_is_random(batches: list[ChessTransitions]) -> None:
    learner = update_fixtures.fresh_learner(update_fixtures.start_state("free"), "free", CPU)
    before = torch.get_rng_state(), str(np.random.get_state())  # noqa: NPY002
    for kind in update_variants.KINDS:
        update_variants.grouped_gradients(
            learner, batches[0], update_variants.plan(batches[0], kind)
        )
    assert torch.equal(torch.get_rng_state(), before[0])
    assert str(np.random.get_state()) == before[1]  # noqa: NPY002
