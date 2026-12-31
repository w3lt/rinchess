"""The order and the arithmetic of one update, and what happens when a number breaks."""

import copy
import math
from collections.abc import Callable
from dataclasses import replace
from types import ModuleType
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from mutants import mutant  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    Learner,
    LearnerConfig,
    LearnerInvalidError,
    NonfiniteError,
    TransitionBatch,
    learner,
)
from torch import Tensor, nn  # noqa: E402
from torch.nn import functional  # noqa: E402


class Small(nn.Module):
    """Values of three actions, with a buffer that counts and one that does not train."""

    count: Tensor
    scale: Tensor

    def __init__(self) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            self.net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 3))
        self.frozen = nn.Parameter(torch.ones(1), requires_grad=False)
        self.register_buffer("count", torch.tensor(0))
        self.register_buffer("scale", torch.ones(1))

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ``[B, 3]``."""
        found: Tensor = self.net(inputs) * self.scale * self.frozen
        return found


def batch(seed: int = 0, size: int = 16) -> TransitionBatch[Tensor]:
    """Return random transitions: every fourth is terminal, and every fourth a cutoff."""
    generator = torch.Generator().manual_seed(seed)
    row = torch.arange(size)
    terminated, truncated = row % 4 == 0, row % 4 == 1
    live = int((~terminated).sum())
    return TransitionBatch(
        inputs=torch.randn(size, 4, generator=generator),
        legal=torch.ones(size, 3, dtype=torch.bool),
        action=torch.randint(0, 3, (size,), generator=generator),
        reward=(row % 8 == 0).float(),
        terminated=terminated,
        truncated=truncated,
        next_inputs=torch.randn(live, 4, generator=generator),
        next_legal=torch.ones(live, 3, dtype=torch.bool),
    )


def make(config: LearnerConfig | None = None, network: Small | None = None) -> Learner[Tensor]:
    return Learner(network or Small(), config)


def terminal(size: int = 4) -> TransitionBatch[Tensor]:
    """Return transitions that all end a game."""
    yes = torch.ones(size, dtype=torch.bool)
    return TransitionBatch(
        inputs=torch.ones(size, 4),
        legal=torch.ones(size, 3, dtype=torch.bool),
        action=torch.zeros(size, dtype=torch.long),
        reward=torch.ones(size),
        terminated=yes,
        truncated=~yes,
        next_inputs=None,
        next_legal=None,
    )


def values(module: nn.Module) -> dict[str, Tensor]:
    return {name: tensor.clone() for name, tensor in module.state_dict().items()}


def same(one: dict[str, Tensor], two: dict[str, Tensor]) -> bool:
    return one.keys() == two.keys() and all(torch.equal(one[name], two[name]) for name in one)


# The configuration


def test_the_pilot_values() -> None:
    config = LearnerConfig()
    assert (config.first_rate, config.last_rate, config.warmup) == (3e-5, 3e-4, 500)
    assert (config.betas, config.epsilon, config.weight_decay) == ((0.9, 0.999), 1e-8, 0.01)
    assert (config.gradient_limit, config.huber_delta, config.polyak) == (1.0, 1.0, 0.005)
    trained = make()
    (group,) = trained.optimizer.param_groups
    assert isinstance(trained.optimizer, torch.optim.AdamW)
    assert (group["betas"], group["eps"], group["weight_decay"]) == ((0.9, 0.999), 1e-8, 0.01)
    # One group with everything that can be trained, and nothing else.
    expected = [p for p in trained.online.parameters() if p.requires_grad]
    assert [id(p) for p in group["params"]] == [id(p) for p in expected]


def test_the_learning_rate_is_linear_between_two_exact_ends() -> None:
    rate = LearnerConfig().learning_rate
    assert rate(1) == 3e-5
    assert rate(500) == rate(501) == rate(10**6) == 3e-4
    assert rate(2) == pytest.approx(3e-5 + 2.7e-4 / 499, rel=1e-12)
    assert rate(250) == pytest.approx(3e-5 + 249 / 499 * 2.7e-4, rel=1e-12)
    steps = [rate(update + 1) - rate(update) for update in range(1, 500)]
    assert max(steps) == pytest.approx(min(steps), rel=1e-6)
    assert LearnerConfig(warmup=1).learning_rate(1) == 3e-4
    with pytest.raises(ValueError, match="1"):
        rate(0)


@pytest.mark.parametrize(
    "changes",
    [
        {"first_rate": 0.0},
        {"last_rate": math.nan},
        {"warmup": 0},
        {"polyak": 0.0},
        {"polyak": 1.5},
        {"gradient_limit": math.inf},
        {"huber_delta": -1.0},
        {"weight_decay": -0.1},
    ],
)
def test_impossible_configurations_are_errors(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(changes))):
        LearnerConfig(**changes)


# The batch


def test_batches_with_contradictions_are_errors() -> None:
    good = batch()
    illegal = good.legal.clone()
    illegal[2, good.action[2]] = False
    wrong: dict[str, dict[str, Any]] = {
        "illegal": {"legal": illegal},
        "range": {"action": good.action + 3},
        "both": {"truncated": good.terminated},
        "rewards": {"reward": torch.ones(16)},
        "-1, 0, or 1": {"reward": 0.5 * good.reward},
        "successor": {"next_inputs": None, "next_legal": None},
        "live rows": {"next_legal": torch.ones(3, 3, dtype=torch.bool)},
        "shape": {"action": good.action[:3]},
        "at least one": {
            name: getattr(good, name)[:0]
            for name in ("inputs", "legal", "action", "reward", "terminated", "truncated")
        },
    }
    for message, changes in wrong.items():
        with pytest.raises(ValueError, match=message):
            replace(good, **changes)


def test_terminal_batches_have_no_successors() -> None:
    with pytest.raises(ValueError, match="live rows"):
        replace(terminal(), next_inputs=torch.ones(1, 4), next_legal=torch.ones(1, 3).bool())


# One update


def test_the_target_begins_as_an_exact_frozen_copy() -> None:
    trained = make()
    assert same(values(trained.online), values(trained.target))
    assert not any(p.requires_grad for p in trained.target.parameters())
    ours = {id(tensor) for tensor in trained.online.state_dict(keep_vars=True).values()}
    assert not ours & {id(tensor) for tensor in trained.target.state_dict(keep_vars=True).values()}


def reference_update(
    network: nn.Module, frozen: nn.Module, data: TransitionBatch[Tensor], rate: float
) -> tuple[dict[str, Tensor], dict[str, Tensor], float, float]:
    """Compute the first update by the formulas of AdamW, in FP64 where possible."""
    q, following = network(data.inputs), network(data.next_inputs).detach()
    judged = frozen(data.next_inputs).detach()
    losses, row = [], 0
    for index in range(len(data.action)):
        y = data.reward[index].item()
        if not data.terminated[index]:
            y -= judged[row, following[row].argmax()].item()
            row += 1
        error = q[index, data.action[index]] - min(1.0, max(-1.0, y))
        size = error.abs()
        losses.append(0.5 * error**2 if size <= 1 else size - 0.5)
    loss = torch.stack(losses).mean()
    names = [name for name, p in network.named_parameters() if p.requires_grad]
    parameters = [p for p in network.parameters() if p.requires_grad]
    gradients = [g.double() for g in torch.autograd.grad(loss, parameters)]
    norm = math.sqrt(sum((g**2).sum().item() for g in gradients))
    online, target = {}, {}
    for name, parameter, gradient in zip(names, parameters, gradients, strict=True):
        clipped = gradient * min(1.0, 1.0 / (norm + 1e-6))
        old = parameter.detach().double()
        # After one step, both moments with their corrections are g and g squared.
        new = old * (1 - rate * 0.01) - rate * clipped / (clipped.abs() + 1e-8)
        online[name] = new
        target[name] = 0.995 * frozen.get_parameter(name).detach().double() + 0.005 * new
    return online, target, loss.item(), norm


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_an_update_follows_the_formulas(scale: float) -> None:
    network = Small()
    network.scale.fill_(scale)  # Large values need clipping, small ones do not.
    trained = make(network=network, config=LearnerConfig(first_rate=1e-2, last_rate=1e-2))
    with torch.no_grad():
        for parameter in trained.target.parameters():
            parameter.mul_(0.5)  # Networks that differ show which one is used where.
    data = batch()
    online, target, loss, norm = reference_update(
        copy.deepcopy(trained.online), copy.deepcopy(trained.target), data, 1e-2
    )
    assert (norm > 1) == (scale > 1)
    report = trained.update(data)
    assert report.loss == pytest.approx(loss, rel=1e-5)
    assert report.gradient_norm == pytest.approx(norm, rel=1e-5)
    assert (report.update, report.learning_rate, trained.updates) == (1, 1e-2, 1)
    for name in online:
        found = trained.online.get_parameter(name).double()
        assert torch.allclose(found, online[name], rtol=0, atol=2e-6), name
        found = trained.target.get_parameter(name).double()
        assert torch.allclose(found, target[name], rtol=0, atol=1e-7), name


def test_the_first_steps_use_the_rates_of_the_schedule() -> None:
    config = LearnerConfig(warmup=3)
    trained = make(config)
    rates = [trained.update(batch(seed)).learning_rate for seed in range(4)]
    assert rates == [config.learning_rate(update) for update in (1, 2, 3, 4)]
    assert rates[0] == 3e-5
    assert rates[2:] == [3e-4, 3e-4]


def test_buffers_that_count_are_copied_and_others_follow_slowly() -> None:
    network = Small()
    trained = make(network=network)
    network.count.fill_(7)
    network.scale.fill_(3.0)
    trained.update(batch())
    target = trained.target.state_dict()
    assert target["count"].item() == 7
    assert target["scale"].item() == pytest.approx(0.995 * 1 + 0.005 * 3)


class Tied(nn.Module):
    """One weight and one buffer under two names each."""

    shared: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.one = nn.Linear(3, 3, bias=False)
        self.two = nn.Linear(3, 3, bias=False)
        self.two.weight = self.one.weight
        self.register_buffer("shared", torch.zeros(1))
        self.two.register_buffer("shared", self.shared)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ``[B, 3]``."""
        found: Tensor = self.two(self.one(inputs[:, :3])) + self.shared
        return found


def check_tied(module: ModuleType) -> None:
    trained = module.Learner(Tied())
    with torch.no_grad():
        trained.target.one.weight.zero_()
        trained.online.shared.fill_(1.0)
    trained.update(terminal())
    assert trained.target.one.weight is trained.target.two.weight
    weight = trained.online.one.weight
    assert torch.allclose(trained.target.one.weight, 0.005 * weight, rtol=1e-6, atol=0)
    assert trained.target.shared.item() == pytest.approx(0.005)  # Twice would be 0.009975.


def test_tensors_with_two_names_follow_once() -> None:
    check_tied(learner)


def test_the_target_never_gets_gradients() -> None:
    trained = make()
    for seed in range(3):
        trained.update(batch(seed))
    assert all(p.grad is None for p in trained.target.parameters())
    optimized = {id(p) for group in trained.optimizer.param_groups for p in group["params"]}
    assert not optimized & {id(p) for p in trained.target.parameters()}


def test_gradients_do_not_add_up_over_updates() -> None:
    trained = make()
    first = trained.compute_gradients(batch())
    gradients = [p.grad.clone() for p in trained.online.parameters() if p.grad is not None]
    assert trained.compute_gradients(batch()).loss == first.loss
    again = [p.grad for p in trained.online.parameters() if p.grad is not None]
    assert all(map(torch.equal, gradients, again))


def test_terminal_batches_need_no_successors() -> None:
    trained = make()
    sizes = []
    for network in (trained.online, trained.target):
        network.register_forward_pre_hook(lambda _, inputs: sizes.append(len(inputs[0])))
    report = trained.update(terminal())
    assert sizes == [4]  # Only the values that are trained.
    assert report.targets.tolist() == [1.0] * 4


def test_the_report_contains_what_the_network_said() -> None:
    trained = make()
    data = batch()
    q = trained.online(data.inputs).detach()
    report = trained.update(data)
    chosen = q[torch.arange(16), data.action]
    assert torch.allclose(report.predictions, chosen)
    assert torch.allclose(report.state_values, q.mean(dim=1))
    assert not report.predictions.requires_grad
    expected = functional.huber_loss(report.predictions, report.targets).item()
    assert report.loss == pytest.approx(expected)


def test_state_values_ignore_padding() -> None:
    trained = make()
    legal = torch.ones(4, 3, dtype=torch.bool)
    legal[:, 2] = False
    data = replace(terminal(), legal=legal)
    expected = trained.online(data.inputs)[:, :2].mean(dim=1)
    assert torch.allclose(trained.update(data).state_values, expected)


def test_clamped_targets_are_counted() -> None:
    network = Small()
    with torch.no_grad():
        network.net[2].weight.zero_()  # type: ignore[operator]
        network.net[2].bias.fill_(1.5)  # type: ignore[operator]
    report = make(network=network).update(batch())
    assert report.clamped == 12  # All live rows.
    assert make().update(terminal()).clamped == 0


def test_updates_are_reproducible() -> None:
    results = []
    for _ in range(2):
        trained = make()
        for seed in range(5):
            trained.update(batch(seed))
        results.append((values(trained.online), values(trained.target)))
    assert same(results[0][0], results[1][0])
    assert same(results[0][1], results[1][1])


# Numbers that are not finite


def poison(which: str) -> tuple[Learner[Tensor], TransitionBatch[Tensor]]:
    """Return a learner and a batch that break in a certain place."""
    trained, data = make(), batch()
    if which == "current":
        data.inputs[3, 0] = math.nan
    elif which == "successor":
        assert data.next_inputs is not None
        data.next_inputs[3, 0] = math.nan
    else:

        def explode(gradient: Tensor) -> Tensor:
            return gradient * math.nan

        next(p for p in trained.online.parameters() if p.requires_grad).register_hook(explode)  # type: ignore[no-untyped-call]
    return trained, data


@pytest.mark.parametrize("which", ["current", "successor", "gradient"])
def test_bad_numbers_before_the_step_change_nothing(which: str) -> None:
    trained, data = poison(which)
    before = values(trained.online), values(trained.target)
    with pytest.raises(NonfiniteError):
        trained.update(data)
    assert same(before[0], values(trained.online))
    assert same(before[1], values(trained.target))
    assert trained.updates == 0
    assert not trained.optimizer.state
    # Nothing is left that a later step could use.
    assert all(p.grad is None for p in trained.online.parameters())
    with pytest.raises(RuntimeError, match="gradients"):
        trained.apply_gradients()


def replace_values(network: nn.Module, cells: Tensor, value: float) -> Any:
    """Let a network give ``value`` in these cells of batches with as many rows."""

    def change(_: nn.Module, __: Any, q: Tensor) -> Tensor:
        return q.masked_fill(cells, value) if len(q) == len(cells) else q

    return network.register_forward_hook(change)


NONFINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("value", NONFINITE)
@pytest.mark.parametrize("row", [3, 4])  # Goes on, and is terminal.
def test_every_legal_value_must_be_finite_also_if_it_was_not_played(row: int, value: float) -> None:
    # The loss is finite, because it only contains what was played.
    trained, fresh, data = make(), make(), batch()
    for one in (trained, fresh):
        one.update(batch(1))  # So that there are moments, which must not change either.
    before = values(trained.online), values(trained.target)
    optimizer = copy.deepcopy(trained.optimizer.state_dict())
    cells = torch.zeros(16, 3, dtype=torch.bool)
    cells[row, (data.action[row] + 1) % 3] = True
    hook = replace_values(trained.online, cells, value)
    with pytest.raises(NonfiniteError, match="current"):
        trained.update(data)
    hook.remove()

    assert same(before[0], values(trained.online))
    assert same(before[1], values(trained.target))
    assert trained.updates == 1
    after = trained.optimizer.state_dict()
    assert after["param_groups"] == optimizer["param_groups"]
    assert after["state"].keys() == optimizer["state"].keys() != set()
    assert all(same(after["state"][key], optimizer["state"][key]) for key in after["state"])
    assert all(p.grad is None for p in trained.online.parameters())

    # It goes on as if the batch had never been seen.
    assert trained.update(data).update == 2
    fresh.update(data)
    assert same(values(trained.online), values(fresh.online))
    assert same(values(trained.target), values(fresh.target))


@pytest.mark.parametrize("value", NONFINITE)
def test_padding_may_be_anything(value: float) -> None:
    data = batch()
    assert data.next_legal is not None
    legal, next_legal = data.legal.clone(), data.next_legal.clone()
    legal[:, 2] = next_legal[:, 2] = False
    data = replace(data, legal=legal, next_legal=next_legal, action=data.action % 2)
    trained, clean = make(), make()
    for network in (trained.online, trained.target):
        for mask in (legal, next_legal):
            replace_values(network, ~mask, value)
    found, expected = trained.update(data), clean.update(data)
    assert found.loss == expected.loss
    assert torch.equal(found.state_values, expected.state_values)
    assert same(values(trained.online), values(clean.online))
    assert same(values(trained.target), values(clean.target))


def test_a_loss_beyond_all_numbers_is_rejected() -> None:
    # Every value is finite, but their sum is not.
    trained = make()
    everything = torch.ones(16, 3, dtype=torch.bool)
    replace_values(trained.online, everything, 3e38)
    with pytest.raises(NonfiniteError, match="loss"):
        trained.update(batch())
    assert trained.updates == 0


def test_a_good_batch_works_after_a_bad_one() -> None:
    trained, data = poison("current")
    with pytest.raises(NonfiniteError):
        trained.update(data)
    fresh = make()
    fresh.update(batch(1))
    trained.update(batch(1))
    assert same(values(trained.online), values(fresh.online))


def assert_invalid(trained: Learner[Tensor]) -> None:
    uses: list[Callable[[], object]] = [
        lambda: trained.online,
        lambda: trained.target,
        lambda: trained.update(batch()),
        lambda: trained.compute_gradients(batch()),
        trained.apply_gradients,
    ]
    for use in uses:
        with pytest.raises(LearnerInvalidError):
            use()
    assert trained.updates == 0


def test_a_step_that_breaks_parameters_invalidates_the_learner() -> None:
    # Loss and gradients are finite, but weight decay takes 20 * 3e37 beyond FP32.
    network = Small()
    with torch.no_grad():
        network.net[0].weight.fill_(20.0)  # type: ignore[operator]
    trained = make(LearnerConfig(first_rate=3e37, last_rate=3e37, weight_decay=1.0), network)
    with pytest.raises(NonfiniteError, match="after the step"):
        trained.update(batch())
    assert_invalid(trained)


def test_an_error_of_the_optimizer_invalidates_the_learner() -> None:
    # PyTorch itself refuses this rate, after it has changed the first moments.
    trained = make(LearnerConfig(first_rate=1e39, last_rate=1e39))
    with pytest.raises(RuntimeError, match="overflow"):
        trained.update(batch())
    assert_invalid(trained)


def test_broken_moments_invalidate_the_learner_too() -> None:
    trained = make()
    step = trained.optimizer.step

    def corrupt(*_: object) -> None:
        step()
        next(iter(trained.optimizer.state.values()))["exp_avg"][0] = math.inf

    trained.optimizer.step = corrupt  # type: ignore[method-assign, assignment]
    with pytest.raises(NonfiniteError, match="after the step"):
        trained.update(batch())
    assert_invalid(trained)


def parts_of_the_state(trained: Learner[Tensor], network: nn.Module) -> dict[str, Tensor]:
    """Return all tensors that a step changes, without copying them."""
    found: dict[str, Tensor] = {}
    for name, parameter in network.named_parameters():
        if parameter.requires_grad:
            found[name] = parameter.data
            state = trained.optimizer.state[parameter]
            found |= {f"{kind} of {name}": one for kind, one in state.items()}
    return found


PARTS = [
    f"{kind}net.{layer}.{name}"
    for kind in ("", "step of ", "exp_avg of ", "exp_avg_sq of ")
    for layer in (0, 2)
    for name in ("weight", "bias")
]


@pytest.mark.parametrize("value", NONFINITE)
@pytest.mark.parametrize("part", PARTS)
def test_every_broken_number_after_the_step_is_noticed(part: str, value: float) -> None:
    trained = make()
    trained.update(batch())
    step, network = trained.optimizer.step, trained.online  # Nobody gets it during a step.

    def corrupt(*_: object) -> None:
        step()
        parts = parts_of_the_state(trained, network)
        assert sorted(parts) == sorted(PARTS)
        parts[part].view(-1)[-1] = value  # Only one number of one tensor.

    trained.optimizer.step = corrupt  # type: ignore[method-assign, assignment]
    with pytest.raises(NonfiniteError, match="after the step"):
        trained.update(batch(1))
    with pytest.raises(LearnerInvalidError, match="not finite"):
        _ = trained.online
    assert trained.updates == 1


def test_the_largest_numbers_are_finite() -> None:
    trained = make()
    trained.update(batch())
    for tensor in parts_of_the_state(trained, trained.online).values():
        tensor.fill_(torch.finfo(torch.float32).max)
    trained._require_finite_state()
    assert trained.online is not None


def test_an_interrupted_step_invalidates_the_learner() -> None:
    trained = make()
    step = trained.optimizer.step

    def interrupt(*_: object) -> None:
        step()
        raise KeyboardInterrupt

    trained.optimizer.step = interrupt  # type: ignore[method-assign, assignment]
    with pytest.raises(KeyboardInterrupt):
        trained.update(batch())
    assert_invalid(trained)


# Gradients from elsewhere


def test_injected_gradients_give_the_same_step() -> None:
    whole, halves = make(), make()
    donor = make()
    donor.compute_gradients(batch())
    gradients = {n: p.grad for n, p in donor.online.named_parameters() if p.grad is not None}
    report = whole.update(batch())
    step = halves.apply_gradients(gradients)
    assert same(values(whole.online), values(halves.online))
    assert same(values(whole.target), values(halves.target))
    assert (step.gradient_norm, step.learning_rate) == (report.gradient_norm, report.learning_rate)


def test_injected_gradients_must_fit() -> None:
    trained = make()
    names = [name for name, p in trained.online.named_parameters() if p.requires_grad]
    with pytest.raises(ValueError, match="gradients"):
        trained.apply_gradients({names[0]: torch.zeros(1)})
    with pytest.raises(ValueError, match="shape"):
        trained.apply_gradients({name: torch.zeros(1) for name in names})
    assert trained.updates == 0


def test_gradients_are_used_only_once() -> None:
    trained = make()
    trained.update(batch())
    with pytest.raises(RuntimeError, match="gradients"):
        trained.apply_gradients()


def interrupt(*_: object, **__: object) -> None:
    raise KeyboardInterrupt


def assert_nothing_to_apply(trained: Learner[Tensor]) -> None:
    before = values(trained.online), values(trained.target), trained.updates
    with pytest.raises(RuntimeError, match="no completed gradients"):
        trained.apply_gradients()
    assert same(before[0], values(trained.online))
    assert same(before[1], values(trained.target))
    assert trained.updates == before[2]


PLACES = {
    "in the forward pass": ("negamax_targets", True),
    "before the backward pass": ("require_finite", True),
    "after the backward pass": ("Evaluation", True),
    "after the backward pass, without an earlier computation": ("Evaluation", False),
}


@pytest.mark.parametrize("place", PLACES)
def test_an_interrupted_computation_leaves_nothing_to_apply(
    place: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, has_earlier = PLACES[place]
    trained = make()
    if has_earlier:
        trained.compute_gradients(batch(1))
    with monkeypatch.context() as patch:
        patch.setattr(learner, name, interrupt)
        with pytest.raises(KeyboardInterrupt):
            trained.compute_gradients(batch())
    assert all(p.grad is None for p in trained.online.parameters())
    assert_nothing_to_apply(trained)
    # The learner itself is fine.
    fresh = make()
    fresh.update(batch(2))
    trained.update(batch(2))
    assert same(values(trained.online), values(fresh.online))


def test_an_interruption_inside_of_the_backward_pass_leaves_nothing_to_apply() -> None:
    trained = make()
    first = next(p for p in trained.online.parameters() if p.requires_grad)
    handle = first.register_hook(interrupt)  # type: ignore[no-untyped-call]
    with pytest.raises(KeyboardInterrupt):
        trained.compute_gradients(batch())
    handle.remove()
    assert_nothing_to_apply(trained)


def test_gradients_that_were_not_computed_by_the_learner_are_refused() -> None:
    trained = make()
    trained.online(batch().inputs).sum().backward()
    assert_nothing_to_apply(trained)


def test_an_interruption_before_the_step_uses_the_gradients_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained = make()
    trained.compute_gradients(batch())
    rate = trained.optimizer.param_groups[0]["lr"]
    with monkeypatch.context() as patch:
        patch.setattr(nn.utils, "clip_grads_with_norm_", interrupt)
        with pytest.raises(KeyboardInterrupt):
            trained.apply_gradients()
    assert trained.optimizer.param_groups[0]["lr"] == rate
    assert_nothing_to_apply(trained)
    assert trained.update(batch()).update == 1


def test_a_failed_injection_uses_computed_gradients_up_too() -> None:
    trained = make()
    trained.compute_gradients(batch())
    with pytest.raises(ValueError, match="gradients"):
        trained.apply_gradients({})
    assert_nothing_to_apply(trained)


def test_injected_gradients_replace_computed_ones() -> None:
    trained, expected = make(), make()
    trained.compute_gradients(batch(1))
    names = [name for name, p in trained.online.named_parameters() if p.requires_grad]
    gradients = {n: torch.ones_like(trained.online.get_parameter(n)) for n in names}
    trained.apply_gradients(gradients)
    expected.apply_gradients(gradients)
    assert same(values(trained.online), values(expected.online))
    assert_nothing_to_apply(trained)


# Networks that change their buffers


class Stateful(Small):
    """Changes buffers in every forward pass: in place, by replacement, and in PyTorch."""

    seen: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(4)
        self.register_buffer("seen", torch.zeros(1))

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ``[B, 3]``."""
        self.count += 1
        self.seen = self.seen + inputs.detach().sum()
        return super().forward(self.norm(inputs))


FAILURES = ["current", "successor", "gradient", "interruption", "interruption of the clipping"]


@pytest.mark.parametrize("which", FAILURES)
def test_rejected_batches_leave_the_buffers_as_they_were(
    which: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    trained, fresh = make(network=Stateful()), make(network=Stateful())
    for one in (trained, fresh):
        one.update(batch(1))
    assert trained.online.get_buffer("count").item() > 0
    before = values(trained.online), values(trained.target)
    buffers = [id(b) for net in (trained.online, trained.target) for b in net.buffers()]

    data, hooks = batch(), []
    with monkeypatch.context() as patch:
        if which == "current":
            hooks.append(replace_values(trained.online, torch.ones(16, 3).bool(), math.nan))
        elif which == "successor":
            hooks.append(replace_values(trained.target, torch.ones(12, 3).bool(), math.nan))
        elif which == "gradient":
            weight = trained.online.get_parameter("net.0.weight")
            hooks.append(weight.register_hook(lambda gradient: gradient * math.nan))  # type: ignore[no-untyped-call]
        elif which == "interruption":
            patch.setattr(learner, "Evaluation", interrupt)
        else:
            patch.setattr(nn.utils, "clip_grads_with_norm_", interrupt)
        with pytest.raises((NonfiniteError, KeyboardInterrupt)):
            trained.update(data)
    for hook in hooks:
        hook.remove()

    assert same(before[0], values(trained.online))
    assert same(before[1], values(trained.target))
    assert buffers == [id(b) for net in (trained.online, trained.target) for b in net.buffers()]
    for one in (trained, fresh):
        one.update(data)
    assert same(values(trained.online), values(fresh.online))
    assert same(values(trained.target), values(fresh.target))


def rejected_buffers(module: ModuleType) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Return the state of the online network before and after a rejected gradient."""
    trained = module.Learner(Stateful())
    before = values(trained.online)
    trained.compute_gradients(batch())
    trained.online.get_parameter("net.0.weight").grad.fill_(math.nan)
    with pytest.raises(NonfiniteError):
        trained.apply_gradients()
    return before, values(trained.online)


def check_buffers(module: ModuleType) -> None:
    assert same(*rejected_buffers(module))


def test_rejected_gradients_restore_the_buffers_from_before_the_computation() -> None:
    check_buffers(learner)


def test_accepted_batches_keep_what_the_forward_pass_changed() -> None:
    trained = make(network=Stateful())
    trained.update(batch())
    # Successors and current states, and the target network copies what counts.
    assert trained.online.get_buffer("count").item() == 2
    assert trained.target.get_buffer("count").item() == 2
    assert trained.online.get_buffer("norm.num_batches_tracked").item() == 2


# Deliberate errors


def check_residual(module: ModuleType) -> None:
    trained = module.Learner(Small())
    trained.online(batch().inputs).sum().backward()  # Not by the learner.
    try:
        trained.apply_gradients()
    except RuntimeError:
        return
    raise AssertionError("gradients from elsewhere were applied")


def check_schedule(module: ModuleType) -> None:
    rate = module.LearnerConfig().learning_rate
    assert rate(1) == 3e-5
    assert rate(499) < 3e-4 == rate(500)


def check_arithmetic(module: ModuleType) -> None:
    config = module.LearnerConfig(first_rate=1e-2, last_rate=1e-2)
    network = Small()
    network.scale.fill_(30.0)
    trained = module.Learner(network, config)
    data = batch()
    online, target, _, norm = reference_update(
        copy.deepcopy(trained.online), copy.deepcopy(trained.target), data, 1e-2
    )
    assert trained.update(data).gradient_norm == pytest.approx(norm, rel=1e-5)
    for name in online:
        found = trained.online.get_parameter(name).double()
        assert torch.allclose(found, online[name], rtol=0, atol=2e-6)
        found = trained.target.get_parameter(name).double()
        assert torch.allclose(found, target[name], rtol=0, atol=1e-7)


def is_accepted(module: ModuleType, column: int) -> bool:
    """Return whether an update accepts NaN there, if 0 was played and 2 is padding."""
    legal = torch.tensor([[True, True, False]] * 4)
    trained = module.Learner(Small())
    cells = torch.zeros(4, 3, dtype=torch.bool)
    cells[0, column] = True
    replace_values(trained.online, cells, math.nan)
    try:
        trained.update(replace(terminal(), legal=legal))
    except NonfiniteError:
        return False
    return True


def check_finite_values(module: ModuleType) -> None:
    assert [is_accepted(module, column) for column in range(3)] == [False, False, True]


LEARNER_MUTANTS: dict[str, tuple[str, str, Callable[[ModuleType], None]]] = {
    "the schedule starts at 0": ("(update - 1) / (self.warmup - 1)", "update / self.warmup",
                                 check_schedule),
    "Polyak weights are exchanged": (
        "old.mul_(1 - share).add_(new, alpha=share)",
        "old.mul_(share).add_(new, alpha=1 - share)",
        check_arithmetic,
    ),
    "the target does not move": (
        "old.mul_(1 - share).add_(new, alpha=share)", "pass", check_arithmetic,
    ),
    "any gradients can be applied": (
        "elif pending is None:", "elif all(p.grad is None for p in self._trainable.values()):",
        check_residual,
    ),
    "buffers are not restored": ("tensor.copy_(saved)", "pass", check_buffers),
    "tensors with two names follow twice": ("id(old): ", "name: ", check_tied),
    "the clipped norm is reported": (
        "gradient_norm=norm", "gradient_norm=min(norm, 1.0)", check_arithmetic,
    ),
    "values that were not played are not checked": (
        'require_finite(q, batch.legal, "online network, current states")', "pass",
        check_finite_values,
    ),
    "padding must be finite": (
        'require_finite(q, batch.legal, ', "require_finite(q, torch.ones_like(batch.legal), ",
        check_finite_values,
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", LEARNER_MUTANTS)
def test_deliberate_errors_are_caught(name: str) -> None:
    old, new, check = LEARNER_MUTANTS[name]
    check(learner)
    with pytest.raises(AssertionError):
        check(mutant(learner, old, new))
