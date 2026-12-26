"""Creating and loading networks does not disturb the random numbers of anything else."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from rinchess_rl.model import build_model, load_model, preset, save_model  # noqa: E402
from torch import Tensor  # noqa: E402

CONFIG = preset("tiny", blocks=1)
DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here"),
    ),
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA here")
    ),
]


@pytest.fixture(params=["build", "load"])
def create(request: pytest.FixtureRequest, tmp_path: Path) -> Callable[[], object]:
    """Return a function that builds a network from a seed or loads one."""
    if request.param == "build":
        return lambda: build_model(CONFIG, seed=3)
    path = tmp_path / "model.pt"
    save_model(build_model(CONFIG, seed=3), path)
    return lambda: load_model(path)


def states(device: str) -> list[Tensor]:
    """Return the global random states of all devices of a kind."""
    if device == "mps":
        return [torch.mps.get_rng_state().clone()]
    if device == "cuda":
        return [state.clone() for state in torch.cuda.get_rng_state_all()]
    return [torch.get_rng_state().clone()]


@pytest.mark.parametrize("device", DEVICES)
def test_random_states_stay_as_they_were(device: str, create: Callable[[], object]) -> None:
    torch.manual_seed(5)
    torch.rand(3, device=device)  # The state is not one that a seed alone produces.
    before = states(device)
    expected = torch.rand(3, device=device)
    torch.manual_seed(5)
    torch.rand(3, device=device)
    create()
    assert all(map(torch.equal, states(device), before))
    assert torch.equal(torch.rand(3, device=device), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_a_default_device_changes_nothing(device: str, create: Callable[[], object]) -> None:
    expected = build_model(CONFIG, seed=3).state_dict()
    before = states(device)
    with torch.device(device):
        model = create()
    assert isinstance(model, torch.nn.Module)
    assert all(map(torch.equal, states(device), before))
    for name, tensor in model.state_dict().items():
        assert tensor.device.type == "cpu"
        assert torch.equal(tensor, expected[name])


def test_accelerators_are_never_seeded(
    create: Callable[[], object], monkeypatch: pytest.MonkeyPatch
) -> None:
    # This protects devices that do not exist here too.
    def forbidden(*_: object) -> None:
        raise AssertionError("an accelerator was seeded")

    for module in (torch.cuda, torch.xpu, torch.mtia):
        monkeypatch.setattr(module, "manual_seed_all", forbidden)
    monkeypatch.setattr(torch.mps, "manual_seed", forbidden)
    create()
    with pytest.raises(AssertionError, match="seeded"):
        torch.manual_seed(0)


def test_a_seed_gives_the_parameters_of_manual_seed() -> None:
    for seed in (0, 7, 2**40, -1):
        torch.manual_seed(seed)
        expected = build_model(CONFIG).state_dict()
        found = build_model(CONFIG, seed=seed).state_dict()
        assert all(torch.equal(found[name], expected[name]) for name in expected)


def test_a_failure_restores_the_state() -> None:
    broken: Any = None
    before = torch.get_rng_state().clone()
    with pytest.raises(AttributeError):
        build_model(broken, seed=0)
    assert torch.equal(torch.get_rng_state(), before)
