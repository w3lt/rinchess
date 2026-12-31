"""The file of a design without the weights of an agent.

Exporting a network takes much longer than writing its weights, and agents of one design differ
in nothing else. So a design is exported once and kept.
"""

import hashlib
import json
import logging
import os
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import rinchess_rl
from rinchess_rl._native import CONTRACT_VERSION
from rinchess_rl.env import Observation, VectorChessEnv
from rinchess_rl.inference.graph import INPUTS, OUTPUTS, PlayingGraph, feed, require_exportable
from rinchess_rl.learning.agent import Agent, InputPolicy
from rinchess_rl.model.config import ModelConfig
from rinchess_rl.model.network import build_model

OPSET = 20
EXPORTERS = ("torch", "onnx", "onnxscript")
"""The packages that decide what a template contains."""
TEMPLATE_SEED = 20_261_231
"""Of weights that no agent has. If one stays in the file of an agent, the values are wrong and
the comparison with PyTorch fails."""

_ACTIONS = INPUTS.keys() & {
    "from_square",
    "to_square",
    "promotion",
    "action_kind",
    "claim_rule",
    "legal_mask",
}


def plain(config: ModelConfig) -> ModelConfig:
    """Return the configuration without options that only save memory and never change results."""
    return config.replace(action_chunk=None, checkpoint=False)


def random_boards(slots: int, plies: int, history: int, *, seed: int) -> Observation:
    """Return boards of random games, most of them after so many plies."""
    env = VectorChessEnv(slots, history=history)  # type: ignore[arg-type]
    observation = env.reset()
    for ply in range(plies):
        actions = env.random_actions(seed * 1_000_003 + ply)
        result = env.step(actions, observation.generation)
        observation = result.observation
        if result.done.any():
            observation = env.reset(slots=np.flatnonzero(result.done).tolist())
    return observation


def make_template(config: ModelConfig, policy: InputPolicy) -> onnx.ModelProto:
    """Export a network of this design with weights that mean nothing."""
    require_exportable(config)
    config = plain(config)
    agent = Agent(build_model(config, seed=TEMPLATE_SEED), policy).eval().requires_grad_(False)
    arrays = feed(random_boards(3, 40, config.history, seed=1), config)
    inputs = {name: torch.from_numpy(array.copy()) for name, array in arrays.items()}
    free = torch.export.Dim.DYNAMIC  # An error if a size cannot stay open.
    sizes = {name: {0: free, 1: free} if name in _ACTIONS else {0: free} for name in inputs}
    with _silence(), sdpa_kernel(SDPBackend.MATH):
        program = torch.export.export(
            PlayingGraph(agent), (), kwargs=inputs, dynamic_shapes=sizes, strict=False
        )
        exported = torch.onnx.export(
            program,
            (),
            dynamo=True,
            opset_version=OPSET,
            input_names=list(INPUTS),
            output_names=list(OUTPUTS),
            optimize=False,  # The optimizer renames and rearranges weights.
            verbose=False,
        )
    assert exported is not None
    model = exported.model_proto
    _forget_origin(model)
    _require_open_sizes(model)
    return model


@contextmanager
def _silence() -> Iterator[None]:
    """Suppress what the exporter says about packages and operations that nobody uses here."""
    logger = logging.getLogger("torch.onnx")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logger.setLevel(level)


def _forget_origin(model: onnx.ModelProto) -> None:
    """Remove stack traces, which contain paths and source code, and are most of the file."""
    graph = model.graph
    if model.functions or any(
        attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
        for node in graph.node
        for attribute in node.attribute
    ):
        raise RuntimeError("the exporter wrote functions or nested graphs, which nobody checked")
    del graph.value_info[:]
    parts: list[Any] = [model, graph]
    parts += [*graph.node, *graph.initializer, *graph.input, *graph.output]
    for part in parts:
        del part.metadata_props[:]
        part.doc_string = ""


def _require_open_sizes(model: onnx.ModelProto) -> None:
    """Raise ``RuntimeError`` if the file only works for some number of boards or actions."""
    for value in [*model.graph.input, *model.graph.output]:
        sizes = value.type.tensor_type.shape.dim
        count = 2 if value.name in _ACTIONS or value.name == "q" else 1
        if fixed := [i for i in range(count) if not sizes[i].dim_param]:
            raise RuntimeError(f"the exporter fixed the sizes {fixed} of {value.name}")


def template_key(config: ModelConfig, policy: InputPolicy) -> str:
    """Return a hash of everything that a template depends on."""
    package = Path(rinchess_rl.__file__).parent
    about = {
        "config": plain(config).to_dict(),
        "policy": policy.to_dict(),
        "contract": CONTRACT_VERSION,
        "opset": OPSET,
        "exporters": {name: version(name) for name in EXPORTERS},
        "sources": dict(_hashes(package)),
    }
    text = json.dumps(about, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _hashes(package: Path) -> Iterator[tuple[str, str]]:
    """Return the hashes of the code. The native part is known by the version of its contract."""
    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package).as_posix()
        yield name, hashlib.sha256(path.read_bytes()).hexdigest()


class TemplateCache:
    """Templates in a directory, which can be deleted at any time.

    The name of a file consists of the key and a hash of the content, so a damaged one is noticed.
    """

    def __init__(self, directory: Path) -> None:
        """Use a directory, which is created when the first template is written."""
        self.directory = directory

    def get(self, config: ModelConfig, policy: InputPolicy) -> onnx.ModelProto:
        """Return the template of a design, which the caller may change."""
        key = template_key(config, policy)[:32]
        for path in sorted(self.directory.glob(f"{key}-*.onnx")):
            data = path.read_bytes()
            if path.name == _name(key, data):
                return onnx.load_from_string(data)
            path.unlink()
        model = make_template(config, policy)
        data = model.SerializeToString(deterministic=True)
        self.directory.mkdir(parents=True, exist_ok=True)
        write_whole(self.directory / _name(key, data), data)
        return model


def _name(key: str, data: bytes) -> str:
    return f"{key}-{hashlib.sha256(data).hexdigest()[:32]}.onnx"


def write_whole(path: Path, data: bytes) -> None:
    """Write a file. An interruption leaves the earlier file or none, but never half of one."""
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
