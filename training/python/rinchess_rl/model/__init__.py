"""Action-value networks for the tensor contract of ``rinchess_rl``. Needs PyTorch.

``prepare`` turns an observation into tensors, and the configuration decides which
features they contain. ``rinchess_rl`` does not import this package, so PyTorch stays
optional.
"""

from rinchess_rl.model.config import PRESETS, ModelConfig, preset
from rinchess_rl.model.inputs import ModelInputs, prepare

__all__ = ["PRESETS", "ModelConfig", "ModelInputs", "prepare", "preset"]
