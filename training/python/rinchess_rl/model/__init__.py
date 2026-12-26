"""Action-value networks for the tensor contract of ``rinchess_rl``. Needs PyTorch.

``prepare`` turns an observation into tensors, and the configuration decides which
features they contain. ``rinchess_rl`` does not import this package, so PyTorch stays
optional.
"""

from rinchess_rl.model.ablations import EXPERIMENTS, ablation, all_ablations
from rinchess_rl.model.config import PRESETS, ModelConfig, preset
from rinchess_rl.model.decoder import QValues, select_greedy
from rinchess_rl.model.diagnostics import LayerReport, diagnose
from rinchess_rl.model.inputs import ModelInputs, prepare
from rinchess_rl.model.network import QNetwork, build_model, parameter_count
from rinchess_rl.model.storage import load_model, save_model

__all__ = [
    "EXPERIMENTS",
    "PRESETS",
    "LayerReport",
    "ModelConfig",
    "ModelInputs",
    "QNetwork",
    "QValues",
    "ablation",
    "all_ablations",
    "build_model",
    "diagnose",
    "load_model",
    "parameter_count",
    "prepare",
    "preset",
    "save_model",
    "select_greedy",
]
