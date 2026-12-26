"""Networks in files, together with their configuration."""

from collections.abc import Mapping
from os import PathLike
from typing import Any

import torch

from rinchess_rl._native import CONTRACT_VERSION
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.network import QNetwork, build_model
from rinchess_rl.model.validity import require_valid


def to_state(model: QNetwork) -> dict[str, Any]:
    """Return the parameters, the configuration, and the version of the tensor contract."""
    require_valid(model)
    return {
        "contract": CONTRACT_VERSION,
        "config": model.config.to_dict(),
        "parameters": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
    }


def from_state(state: Mapping[str, Any]) -> QNetwork:
    """Create a network on the CPU from the result of ``to_state``."""
    if "contract" not in state:
        raise ValueError("this is no file of save_model")
    if state["contract"] != CONTRACT_VERSION:
        raise ValueError(f"the tensor contract is {CONTRACT_VERSION}, not {state['contract']}")
    # The seed does not matter, because every parameter is replaced. It only keeps the
    # initialization from using up global random numbers.
    model = build_model(ModelConfig.from_dict(state["config"]), seed=0)
    model.load_state_dict(state["parameters"])
    return model


def save_model(model: QNetwork, path: str | PathLike[str]) -> None:
    """Write the parameters, the configuration, and the version of the tensor contract."""
    torch.save(to_state(model), path)


def load_model(path: str | PathLike[str], device: torch.device | str = "cpu") -> QNetwork:
    """Read a file of ``save_model``. The file cannot run code.

    The global random states of all devices stay as they were.
    """
    return from_state(torch.load(path, map_location="cpu", weights_only=True)).to(device)
