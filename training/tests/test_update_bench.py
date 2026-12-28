"""The benchmark of updates repeats its work, and reports what it measured and what it did not."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import update_fixtures  # noqa: E402
from rinchess_rl.learning import ChessTransitions  # noqa: E402
from rinchess_rl.learning.state import differences  # noqa: E402
from rinchess_rl.population import EIGHT_VARIANTS, pilot8_config  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def batches() -> list[ChessTransitions]:
    return update_fixtures.make_batches(3, rows=16)


def test_fixtures_repeat(batches: list[ChessTransitions]) -> None:
    again = update_fixtures.make_batches(3, rows=16)
    assert update_fixtures.digest(again) == update_fixtures.digest(batches)
    other = update_fixtures.make_batches(3, rows=16, seed=1)
    assert update_fixtures.digest(other) != update_fixtures.digest(batches)


def test_batches_have_the_asked_size_and_differ(batches: list[ChessTransitions]) -> None:
    assert [len(one.action) for one in batches] == [16, 16, 16]
    assert len({update_fixtures.digest([one]) for one in batches}) == 3


def test_saved_batches_are_equal(batches: list[ChessTransitions], tmp_path: Path) -> None:
    update_fixtures.save(batches, tmp_path / "batches.npz")
    found = update_fixtures.load(tmp_path / "batches.npz")
    assert len(found) == len(batches)
    assert update_fixtures.digest(found) == update_fixtures.digest(batches)


def test_networks_are_those_of_the_population() -> None:
    models = pilot8_config(seed=0).models()
    for agent, variant in EIGHT_VARIANTS.items():
        if variant.name == "exploratory":
            assert update_fixtures.network_config("free") == models[agent]
        else:
            assert update_fixtures.network_config(variant.name) == models[agent]
    assert len({update_fixtures.network_config(name) for name in update_fixtures.NETWORKS}) == 3
    with pytest.raises(ValueError, match="no network"):
        update_fixtures.network_config("softmax")


@pytest.mark.parametrize("network", update_fixtures.NETWORKS)
def test_fresh_learners_are_equal(network: str) -> None:
    state = update_fixtures.start_state(network)
    one, two = (update_fixtures.fresh_learner(state, network, CPU) for _ in range(2))
    assert differences(one.capture(), two.capture()) == []
    assert one.updates == update_fixtures.STEPS
    assert all(bool(moment.any()) for moment in state.optimizer.second.values())


def test_the_target_network_differs_from_the_online_network() -> None:
    # Otherwise nobody would notice if a variant exchanged them.
    state = update_fixtures.start_state("free")
    changed = [
        name
        for name, tensor in state.online.tensors.items()
        if not torch.equal(tensor, state.target.tensors[name])
    ]
    assert len(changed) == len(state.online.tensors)


def test_a_learner_can_go_back(batches: list[ChessTransitions]) -> None:
    state = update_fixtures.start_state("free")
    learner = update_fixtures.fresh_learner(state, "free", CPU)
    before = update_fixtures.state_digest(learner.capture())
    learner.update(batches[0].encode(update_fixtures.agent_of(learner)))
    assert update_fixtures.state_digest(learner.capture()) != before
    update_fixtures.reset(learner, state)
    assert differences(learner.capture(), state) == []
    assert update_fixtures.state_digest(learner.capture()) == before
