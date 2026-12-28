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
from learner_check import CHANGE_TOLERANCE, MOMENT_TOLERANCE  # noqa: E402
from rinchess_rl import VectorChessEnv  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    ChessTransitions,
    Learner,
    NonfiniteError,
    record_step,
    select_values,
)
from rinchess_rl.learning.learner import Evaluation  # noqa: E402
from rinchess_rl.learning.state import differences  # noqa: E402
from rinchess_rl.model import ModelInputs  # noqa: E402
from rinchess_rl.model.layers import Read  # noqa: E402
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
    assert all(one.actions % 8 == 0 and one.next_actions % 8 == 0 for one in preset)
    # The split saves at least as much work on pairs as any other multiple of eight.
    pieces = np.array([update_variants.up(int(one), 4) for one in pieces])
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


# Explicit attention


@pytest.mark.parametrize(
    ("queries", "width"), [(1024, 1), (64, 4), (49, 8)], ids=["pairs", "squares", "actions"]
)
def test_explicit_attention_is_equal(queries: int, width: int) -> None:
    generator = torch.Generator().manual_seed(0)

    def tokens(count: int) -> Tensor:
        found: Tensor = torch.randn(3, 8, count, width, generator=generator, dtype=torch.float64)
        return found.requires_grad_()

    parts = tokens(queries), tokens(4), tokens(4)
    results = []
    for attend in (
        update_variants.explicit_attend,
        torch.nn.functional.scaled_dot_product_attention,
    ):
        found: Tensor = attend(*parts)
        results.append([found, *torch.autograd.grad(found.square().sum(), parts)])
    for one, two in zip(*results, strict=True):
        assert (one - two).abs().max() < EXACT


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_ten_reads_are_replaced_and_restored(network: str) -> None:
    learner = update_fixtures.fresh_learner(update_fixtures.start_state(network), network, CPU)
    networks = learner.online, learner.target

    def replaced() -> list[int]:
        return [
            sum("read" in vars(one) for one in net.modules() if isinstance(one, Read))
            for net in networks
        ]

    def fail_inside() -> None:
        with update_variants.explicit_global_reads(*networks) as counts:
            assert counts == [10, 10]
            assert replaced() == [10, 10]
            raise KeyError

    with pytest.raises(KeyError):
        fail_inside()
    assert replaced() == [0, 0]


def with_at_most(batch: ChessTransitions, pieces: int) -> ChessTransitions:
    """Keep only rows whose positions have at most so many pieces."""
    counts = (batch.before.pieces > 0).sum(axis=1)
    return update_variants.reorder(batch, np.flatnonzero(counts <= pieces))


def test_presets_round_every_group(batches: list[ChessTransitions]) -> None:
    # Also the group with the most pieces, for which the batch itself has no such padding.
    for limit in (32, 31, 27, 22, 13):
        for batch in batches:
            for one in update_variants.plan(with_at_most(batch, limit), "preset").groups:
                assert one.pieces % 4 == 0
                assert one.next_pieces % 4 == 0


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_more_padding_changes_nothing(network: str, batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state(network)
    learner = update_fixtures.fresh_learner(state, network, CPU)
    batch = with_at_most(batches[0], 31)
    inputs = batch.encode(update_fixtures.agent_of(learner)).inputs
    width = inputs.piece_mask.shape[1]
    assert width % 4
    rows, actions = slice(0, len(batch.action)), inputs.legal_mask.shape[1]
    wider = update_variants.cut(inputs, rows, width + 3, actions)
    assert wider.piece_mask.shape[1] == width + 3
    with torch.no_grad():
        one, two = learner.online(inputs), learner.online(wider)
    torch.testing.assert_close(two, one, atol=2e-6, rtol=0)


# The gate


@pytest.fixture(scope="module")
def judged(batches: list[ChessTransitions]) -> list[ChessTransitions]:
    return [finished(batches[0], [3]), batches[1]]


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_every_variant_passes_on_the_cpu(network: str, judged: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state(network)
    found = update_checks.verify(update_variants.VARIANTS.values(), state, network, judged, CPU)
    assert found.keys() == update_variants.VARIANTS.keys()
    for name, check in found.items():
        assert check.is_passed, (name, check.reasons)
        assert check.unexplained_flips == 0
        assert set(check.errors) == set(update_checks.KINDS)
        for compared in check.errors.values():
            assert 0 <= compared.found.absolute < 1e-3
            assert compared.found.normalized <= compared.limit
    # Grouping rounds differently, so the comparison sees something.
    assert found["split"].errors != found["baseline"].errors


def verdict(judged: list[ChessTransitions], name: str = "split") -> update_checks.Check:
    state = update_fixtures.start_state("free")
    chosen = [update_variants.VARIANTS[one] for one in ("baseline", name)]
    return update_checks.verify(chosen, state, "free", judged[:1], CPU)[name]


def spoil_gradients(monkeypatch: pytest.MonkeyPatch, change: Callable[[Any], None]) -> None:
    original = update_variants.grouped_gradients

    def spoiled(learner: Any, *arguments: Any) -> Evaluation:
        found = original(learner, *arguments)
        change(learner)
        return found

    monkeypatch.setattr(update_variants, "grouped_gradients", spoiled)


def test_wrong_gradients_are_rejected(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    def scale(learner: Any) -> None:
        for parameter in learner.online.parameters():
            parameter.grad.mul_(1 + 1e-4)

    spoil_gradients(monkeypatch, scale)
    found = verdict(judged)
    assert not found.is_passed
    assert any("gradients" in reason for reason in found.reasons)
    # The optimizer did nothing wrong with these gradients.
    assert found.step_change <= CHANGE_TOLERANCE
    assert found.step_moments <= MOMENT_TOLERANCE


def test_means_of_groups_are_rejected(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = torch.nn.functional.huber_loss

    def mean(found: Tensor, expected: Tensor, *, reduction: str = "mean", delta: float) -> Tensor:
        loss = original(found, expected, reduction="mean", delta=delta)
        # As if groups of 5 and 11 rows had the same weight.
        same: Tensor = loss * 8 if reduction == "sum" else loss
        return same

    monkeypatch.setattr(torch.nn.functional, "huber_loss", mean)
    arrange = update_variants.arrange
    monkeypatch.setattr(update_variants, "arrange", lambda batch, cuts, **_: arrange(batch, (5,)))
    assert not verdict(judged).is_passed


@pytest.mark.parametrize("wrong", [torch.nan, torch.inf])
def test_numbers_that_are_not_finite_are_rejected(
    wrong: float, judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    def spoil(learner: Any) -> None:
        next(learner.online.parameters()).grad.view(-1)[0] = wrong

    spoil_gradients(monkeypatch, spoil)
    found = verdict(judged)
    assert not found.is_passed
    assert "NonfiniteError" in found.reasons[0]


def test_exchanged_networks_are_rejected(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "update_variants.select_values",
        lambda online, _, legal: select_values(online, online, legal),
    )
    found = verdict(judged)
    assert any("targets" in reason for reason in found.reasons)


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_some_checked_targets_are_clamped(network: str, judged: list[ChessTransitions]) -> None:
    state = update_checks.with_large_targets(update_fixtures.start_state(network))
    found = update_checks.refer(state, network, judged[0])
    assert 0 < found.clamped < len(found.choice)


def test_a_missing_clamp_is_rejected(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unlimited(reward: Any, terminated: Any, truncated: Any, following: Any) -> Any:
        found = reward.clone()
        found[~terminated] -= following
        return found

    monkeypatch.setattr(update_variants, "negamax_targets", unlimited)
    found = verdict(judged)
    assert any(reason.startswith("targets") for reason in found.reasons)


def test_a_wrong_count_of_clamped_values_is_rejected(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = update_variants.grouped_gradients

    def silent(*arguments: Any) -> Evaluation:
        return replace(original(*arguments), clamped=0)

    monkeypatch.setattr(update_variants, "grouped_gradients", silent)
    assert any("clamped" in reason for reason in verdict(judged).reasons)


def test_any_error_rejects_only_its_variant(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: Any) -> Evaluation:
        raise TypeError("Cannot convert a MPS Tensor to float64 dtype")

    monkeypatch.setattr(update_variants, "grouped_gradients", broken)
    state = update_fixtures.start_state("free")
    chosen = [update_variants.VARIANTS[one] for one in ("baseline", "split", "explicit")]
    found = update_checks.verify(chosen, state, "free", judged[:1], CPU)
    assert [found[one].is_passed for one in ("baseline", "split", "explicit")] == [
        True,
        False,
        True,
    ]
    assert found["split"].has_crashed
    assert not found["explicit"].has_crashed


def test_the_worst_gradient_has_a_name() -> None:
    expected = {"large": torch.tensor([1.0]), "tiny": torch.tensor([1e-9]), "none": torch.zeros(2)}
    found = expected | {"tiny": torch.tensor([0.0])}
    # Such an error is small for the whole network, so it is no reason, but it is reported.
    assert update_checks.largest_error(found, expected).normalized < 1e-6
    error, name = update_checks.worst_alone(found, expected)
    assert (error, name) == (1.0, "tiny")
    assert update_checks.worst_alone(expected, expected)[0] == 0


def test_another_choice_needs_a_near_tie(
    judged: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = update_variants.successor_values

    def worst(variant: Any, learner: Any, batch: Any) -> Any:
        online, target, legal = original(variant, learner, batch)
        if variant.name == "split":
            online = online.clone()
            online[0] = -online[0]
        return online, target, legal

    monkeypatch.setattr(update_checks, "successor_values", worst)
    found = verdict(judged)
    # One for each state from which the updates start.
    assert found.flips == 2
    assert found.unexplained_flips == 2
    assert found.flip_gap > 0
    assert not found.is_passed


def test_a_near_tie_is_no_error_but_reported(judged: list[ChessTransitions]) -> None:
    expected = torch.tensor([[0.5, 0.5 - 1e-8, 0.1]], dtype=torch.float64)
    values = torch.tensor([[-0.2, 0.3, 0.0]], dtype=torch.float64)
    flips = update_checks.compare_choices(torch.tensor([1]), expected, values, allowed=1e-6)
    assert (flips.count, flips.unexplained) == (1, 0)
    assert flips.gap == pytest.approx(1e-8)
    assert flips.target_difference == pytest.approx(0.5)
    flips = update_checks.compare_choices(torch.tensor([2]), expected, values, allowed=1e-6)
    assert (flips.count, flips.unexplained) == (1, 1)
    flips = update_checks.compare_choices(torch.tensor([0]), expected, values, allowed=1e-6)
    assert (flips.count, flips.unexplained, flips.target_difference) == (0, 0, 0)


def test_zero_and_tiny_tensors_have_a_safe_scale() -> None:
    big, zero = torch.tensor([1.0, -2.0]).double(), torch.zeros(2).double()
    error = update_checks.largest_error({"a": big, "b": zero}, {"a": big, "b": zero})
    assert (error.absolute, error.normalized) == (0, 0)
    # A zero tensor is judged by the scale of the others, 2 * 1e-3.
    error = update_checks.largest_error({"a": big, "b": zero + 1e-6}, {"a": big, "b": zero})
    assert error.absolute == pytest.approx(1e-6)
    assert error.normalized == pytest.approx(5e-4)
    # If everything is zero, only zero is right.
    assert update_checks.largest_error({"b": zero}, {"b": zero}).normalized == 0
    assert update_checks.largest_error({"b": zero + 1e-30}, {"b": zero}).normalized == torch.inf
    for wrong in (torch.nan, torch.inf):
        error = update_checks.largest_error({"a": big * wrong}, {"a": big})
        assert (error.absolute, error.normalized) == (torch.inf, torch.inf)
        assert not error.is_finite
    with pytest.raises(ValueError, match="other tensors"):
        update_checks.largest_error({"a": big}, {"b": big})


def test_the_reference_has_no_hidden_32_bits(
    batches: list[ChessTransitions], monkeypatch: pytest.MonkeyPatch
) -> None:
    state = update_fixtures.start_state("free")
    found = update_checks.refer(state, "free", batches[0])
    assert {one.dtype for one in found.gradients.values()} == {torch.float64}
    original = Read.read

    def narrow(self: Any, *arguments: Any) -> Tensor:
        return original(self, *arguments).float().double()

    monkeypatch.setattr(Read, "read", narrow)
    with pytest.raises(update_checks.PrecisionError, match="float32"):
        update_checks.refer(state, "free", batches[0])


def test_the_reference_is_the_learner_with_64_bits(batches: list[ChessTransitions]) -> None:
    found = update_checks.refer(update_fixtures.start_state("free"), "free", batches[0])
    evaluation, gradients = exact(batches[0], by_the_learner)
    assert abs(found.numbers["values"]["loss"].item() - evaluation.loss) < EXACT
    for name, gradient in gradients.items():
        assert (gradient - found.gradients[name]).abs().max() < EXACT


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("name", ["baseline", "split", "explicit"])
def test_a_whole_update_is_what_was_checked(name: str, batches: list[ChessTransitions]) -> None:
    variant = update_variants.VARIANTS[name]
    state = update_fixtures.start_state("free")
    one, two = (update_fixtures.fresh_learner(state, "free", CPU) for _ in range(2))
    with update_variants.installed(variant, one), update_variants.installed(variant, two):
        update_variants.update(variant, one, batches[0])
        update_variants.gradients(variant, two, batches[0])
        two.apply_gradients()
    assert one.updates == state.updates + 1
    assert differences(one.capture(), two.capture()) == []


@pytest.mark.usefixtures("one_thread")
def test_a_wrong_step_is_not_blamed_on_gradients(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    learner, usual = (update_fixtures.fresh_learner(state, "free", CPU) for _ in range(2))
    found = update_checks.refer(state, "free", batches[0]).gradients
    narrow = {name: one.float() for name, one in found.items()}
    # The same device rounds alike, so only a real difference is seen.
    assert update_checks.step_errors(state, learner, usual, narrow) == (0, 0)

    learner.config = replace(learner.config, polyak=0.0051)
    change, moments = update_checks.step_errors(state, learner, usual, narrow)
    assert change > CHANGE_TOLERANCE
    assert moments <= MOMENT_TOLERANCE
