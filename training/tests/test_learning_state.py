"""A learner that was captured and restored goes on as if nothing had happened."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from learner_check import example_transitions  # noqa: E402
from mutants import mutant  # noqa: E402
from rinchess_rl.learning import (  # noqa: E402
    Agent,
    InvalidNetworkError,
    Learner,
    LearnerConfig,
    LearnerInvalidError,
    LearnerState,
    StateError,
    learner,
)
from rinchess_rl.learning.state import NetworkState, differences, state_hash  # noqa: E402
from rinchess_rl.model import build_model, preset  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402
from torch import Tensor, nn  # noqa: E402

CONFIG = preset("tiny", blocks=1)
RATES = LearnerConfig(warmup=4)


def new(seed: int = 0, device: str = "cpu", module: Any = learner) -> Any:
    found: Learner[Any] = module.Learner(Agent(build_model(CONFIG, seed=seed)).to(device), RATES)
    return found


def step(one: Learner[Any], first: int = 0) -> Any:
    batch = example_transitions(8 + first).encode(one.online)  # type: ignore[arg-type]
    return one.update(batch)


@pytest.fixture(scope="module")
def trained() -> LearnerState:
    one = new()
    for index in range(3):
        step(one, index)
    state: LearnerState = one.capture()
    return state


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("before", [0, 1, 3, 5])
def test_a_restored_learner_continues_bit_for_bit(before: int) -> None:
    usual = new()
    for index in range(before):
        step(usual, index)
    saved = usual.capture()
    # Another seed, so nothing can be right by accident.
    restored = new(seed=9)
    restored.restore(saved)
    assert differences(restored.capture(), saved) == []
    for index in range(2):
        one, two = step(usual, index), step(restored, index)
        assert (one.update, one.learning_rate) == (two.update, two.learning_rate)
        assert (one.loss, one.gradient_norm) == (two.loss, two.gradient_norm)
        assert differences(usual.capture(), restored.capture()) == []


def test_a_capture_is_independent(trained: LearnerState) -> None:
    one = new(seed=1)
    one.restore(trained)
    saved = one.capture()
    step(one)
    assert differences(saved, trained) == []
    found = differences(one.capture(), trained)
    assert "updates" in found
    assert any(name.startswith("target/") for name in found)
    assert not saved.online.evaluating
    assert not any(tensor.requires_grad for _, tensor in saved.tensors())


def test_the_target_is_not_the_online_network(trained: LearnerState) -> None:
    online, target = trained.online.tensors, trained.target.tensors
    assert any(not torch.equal(online[name], target[name]) for name in online)
    wrong = mutant(
        learner, "(self._target, target, state.target)", "(self._target, target, state.online)"
    )
    # Reading back finds it at once, and the learner cannot be used.
    broken = new(module=wrong)
    with pytest.raises(StateError, match="did not keep"):
        broken.restore(trained)
    with pytest.raises(wrong.LearnerInvalidError):
        broken.capture()


def test_nothing_is_captured_while_gradients_wait() -> None:
    one = new()
    batch = example_transitions(8).encode(one.online)
    one.compute_gradients(batch)
    with pytest.raises(StateError, match="not applied"):
        one.capture()
    one.apply_gradients()
    assert one.capture().updates == 1
    weight = next(one.online.parameters())
    weight.grad = torch.zeros_like(weight)
    with pytest.raises(StateError, match="not applied"):
        one.capture()


def test_an_invalid_learner_is_not_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    one = new()

    def broken(*_: Any) -> None:
        raise RuntimeError("broken")

    monkeypatch.setattr(one.optimizer, "step", broken)
    with pytest.raises(RuntimeError, match="broken"):
        step(one)
    with pytest.raises(LearnerInvalidError):
        one.capture()


def test_only_a_new_learner_is_restored(trained: LearnerState) -> None:
    one = new()
    step(one)
    with pytest.raises(StateError, match="only a new learner"):
        one.restore(trained)


def test_an_interrupted_restoration_leaves_an_invalid_learner(
    trained: LearnerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = new()

    def interrupted(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(learner, "restore_optimizer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        one.restore(trained)
    with pytest.raises(LearnerInvalidError, match="not completed"):
        step(one)


def on(part: str, **changes: Any) -> Callable[[LearnerState], LearnerState]:
    """Return a change of the online network, the target network, or the optimizer."""

    def change(state: LearnerState) -> LearnerState:
        values = {name: make(getattr(state, part)) for name, make in changes.items()}
        return replace(state, **{part: replace(getattr(state, part), **values)})

    return change


def edited(field: str, edit: Callable[[dict[str, Any]], object]) -> Callable[[Any], Any]:
    def change(owner: Any) -> Any:
        values = dict(getattr(owner, field))
        edit(values)
        return values

    return change


def first_value(value: Any) -> Callable[[dict[str, Any]], None]:
    def edit(values: dict[str, Any]) -> None:
        name = next(iter(values))
        values[name] = value(values[name])

    return edit


def infinite(tensor: Any) -> Any:
    found = tensor.clone()
    found.view(-1)[0] = torch.inf
    return found


def swapped(names: Any) -> Any:
    return (names[1], names[0], *names[2:])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda state: replace(state, updates=4), "'lr'"),
        (lambda state: replace(state, updates=0), "'lr'"),
        (lambda state: replace(state, updates=-1), "-1 updates"),
        (on("online", tensors=edited("tensors", lambda v: v.popitem())), "missing tensors"),
        (on("target", tensors=edited("tensors", first_value(infinite))), "not finite"),
        (on("target", tensors=edited("tensors", first_value(lambda t: t.double()))), "float64"),
        (on("online", tensors=edited("tensors", first_value(lambda t: t[:1]))), "is torch"),
        (on("online", ties=lambda _: {"a": "b"}), "tied"),
        (on("online", evaluating=lambda _: ("nothing",)), "unknown modules"),
        (on("target", derived=lambda _: {}), "derives other buffers"),
        (on("optimizer", names=lambda o: swapped(o.names)), "another order"),
        (on("optimizer", options=edited("options", lambda v: v.update(lr=1.0))), "'lr'"),
        (on("optimizer", options=edited("options", lambda v: v.update(new=1))), "other options"),
        (on("optimizer", steps=lambda _: {}), "steps"),
        (on("optimizer", first=edited("first", lambda v: v.popitem())), "first"),
        (on("optimizer", second=edited("second", first_value(lambda t: t - 1))), "negative"),
        (on("optimizer", steps=edited("steps", first_value(lambda t: t - 1))), "made 2.0 steps"),
    ],
)
def test_a_state_that_does_not_fit_changes_nothing(
    trained: LearnerState, change: Callable[[LearnerState], LearnerState], message: str
) -> None:
    one = new(seed=2)
    before = one.capture()
    with pytest.raises(StateError, match=message):
        one.restore(change(trained))
    assert differences(one.capture(), before) == []


class Tied(nn.Module):
    """Two names for one weight, a buffer that counts, and one that is derived."""

    def __init__(self, scale: float = 2.0) -> None:
        super().__init__()
        self.count: Tensor
        self.one, self.two = nn.Linear(3, 3), nn.Linear(3, 3)
        self.two.weight = self.one.weight
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))
        self.register_buffer("scale", torch.tensor(scale), persistent=False)


def test_tied_tensors_are_stored_once_and_stay_tied() -> None:
    first, second = Tied(), Tied()
    original, restored = Learner[Any](first), Learner[Any](second)
    first.two.eval()
    first.count.fill_(7)
    state = original.capture()
    assert state.online.ties == {"two.weight": "one.weight"}
    assert set(state.online.tensors) == {"count", "one.weight", "one.bias", "two.bias"}
    assert state.online.evaluating == ("two",)
    restored.restore(state)
    target: Any = restored.target
    assert second.two.weight is second.one.weight
    assert target.two.weight is target.one.weight
    assert second.one.weight is not target.one.weight
    assert (second.count.item(), target.count.item()) == (7, 0)
    assert (second.one.training, second.two.training) == (True, False)
    with pytest.raises(StateError, match="derives other buffers"):
        Learner[Any](Tied(scale=3.0)).restore(state)


def test_differences_see_the_sign_of_zero() -> None:
    zero = NetworkState({"a": torch.zeros(1)}, {}, (), {})
    state = new().capture()
    one, two = (
        replace(state, online=replace(zero, tensors={"a": value}))
        for value in (torch.zeros(1), -torch.zeros(1))
    )
    assert differences(one, two) == ["online/a"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_device_keeps_every_bit(device: str, trained: LearnerState) -> None:
    one = new(seed=3, device=device)
    one.restore(trained)  # Compares what it reads back.
    assert {p.device.type for p in one.online.parameters()} == {torch.device(device).type}
    states = one.optimizer.state.values()
    assert {state["exp_avg"].device.type for state in states} == {torch.device(device).type}
    assert {state["step"].device.type for state in states} == {"cpu"}


# A learner in use


def objects(one: Learner[Any]) -> list[int]:
    """Return which objects others may refer to."""
    networks = one.online, one.target
    tensors = [t for n in networks for t in (*n.parameters(), *n.buffers())]
    return [id(one.optimizer), *map(id, networks), *map(id, tensors)]


@pytest.mark.usefixtures("one_thread")
def test_a_learner_in_use_takes_over_later_updates() -> None:
    usual, behind = new(), new()
    for index in range(2):
        step(usual, index)
        step(behind, index)
    before = objects(behind)
    for index in range(2, 5):
        step(usual, index)
    later = usual.capture()
    behind.advance(later, 3)
    assert differences(behind.capture(), later) == []
    assert objects(behind) == before  # Whoever refers to a network sees the new numbers.
    for index in range(5, 7):
        assert step(usual, index).loss == step(behind, index).loss
        assert differences(usual.capture(), behind.capture()) == []
    first = new()  # Also one that has made no update.
    first.advance(later, 5)
    assert differences(first.capture(), later) == []


@pytest.mark.parametrize("updates", [0, -1, 2, 4, True])
def test_only_the_expected_number_of_updates_is_taken_over(
    trained: LearnerState, updates: int
) -> None:
    one = new()
    before = one.capture()
    with pytest.raises(StateError, match="updates"):
        one.advance(trained, updates)
    assert differences(one.capture(), before) == []


def test_a_later_state_that_does_not_fit_changes_nothing(trained: LearnerState) -> None:
    one = new()
    step(one)
    before = one.capture()
    name = next(iter(trained.online.tensors))
    tensors = {**trained.online.tensors, name: torch.zeros(1)}
    with pytest.raises(StateError, match="online network"):
        one.advance(replace(trained, online=replace(trained.online, tensors=tensors)), 2)
    assert differences(one.capture(), before) == []
    one.compute_gradients(example_transitions(8).encode(one.online))
    with pytest.raises(StateError, match="not applied"):
        one.advance(trained, 2)
    one.apply_gradients()  # They are still there.


def test_an_interruption_while_advancing_leaves_an_invalid_learner(
    trained: LearnerState, monkeypatch: pytest.MonkeyPatch
) -> None:
    one = new()
    step(one)
    online = one.online

    def interrupted(*_: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(learner, "restore_optimizer", interrupted)
    with pytest.raises(KeyboardInterrupt):
        one.advance(trained, 2)
    with pytest.raises(LearnerInvalidError, match="not completed"):
        one.capture()
    with pytest.raises(InvalidNetworkError):
        online.state_dict()


def test_a_hash_sees_every_part(trained: LearnerState) -> None:
    usual = state_hash(trained)
    assert usual == state_hash(replace(trained))
    assert usual != state_hash(replace(trained, updates=4))
    first = trained.optimizer.first
    name = next(iter(first))
    other = first[name].clone()
    other.view(-1)[-1] += 1
    changed = replace(trained.optimizer, first={**first, name: other})
    assert usual != state_hash(replace(trained, optimizer=changed))
    swapped = replace(trained, online=trained.target, target=trained.online)
    assert usual != state_hash(swapped)
