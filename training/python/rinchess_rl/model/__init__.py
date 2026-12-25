"""Action-value networks for the tensor contract of ``rinchess_rl``. Needs PyTorch.

``prepare`` turns an observation into tensors, and the configuration decides which
features they contain. ``rinchess_rl`` does not import this package, so PyTorch stays
optional.
"""

from rinchess_rl.model.config import PRESETS, ModelConfig, preset
from rinchess_rl.model.decoder import QValues, select_greedy
from rinchess_rl.model.inputs import ModelInputs, prepare
from rinchess_rl.model.network import QNetwork, build_model, parameter_count

__all__ = [
    "PRESETS",
    "ModelConfig",
    "ModelInputs",
    "QNetwork",
    "QValues",
    "build_model",
    "parameter_count",
    "prepare",
    "preset",
    "select_greedy",
]
