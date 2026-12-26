"""Networks in files, together with their configuration."""

from os import PathLike

import torch

from rinchess_rl._native import CONTRACT_VERSION
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.network import QNetwork, build_model


def save_model(model: QNetwork, path: str | PathLike[str]) -> None:
    """Write the parameters, the configuration, and the version of the tensor contract."""
    state = {
        "contract": CONTRACT_VERSION,
        "config": model.config.to_dict(),
        "parameters": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
    }
    torch.save(state, path)


def load_model(path: str | PathLike[str], device: torch.device | str = "cpu") -> QNetwork:
    """Read a file of ``save_model``. The file cannot run code.

    The global random states of all devices stay as they were.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["contract"] != CONTRACT_VERSION:
        raise ValueError(f"the tensor contract is {CONTRACT_VERSION}, not {state['contract']}")
    # The seed does not matter, because every parameter is replaced. It only keeps the
    # initialization from using up global random numbers.
    model = build_model(ModelConfig.from_dict(state["config"]), seed=0)
    model.load_state_dict(state["parameters"])
    return model.to(device)
