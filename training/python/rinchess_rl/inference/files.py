"""The file of one agent: a template with its weights, and what the engine has to know."""

import json
from dataclasses import asdict, dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import numpy_helper

from rinchess_rl._native import CONTRACT_VERSION
from rinchess_rl.inference.graph import INPUTS, feed, require_exportable
from rinchess_rl.inference.template import TemplateCache, random_boards, write_whole
from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.targets import legal_argmax
from rinchess_rl.population.weights import fingerprint

FORMAT = "rinchess-onnx-agent"
VERSION = 1
METADATA_KEY = "rinchess"

VALUE_LIMIT = 1e-5
"""How much a value may differ from the one of PyTorch."""
MOVE_LIMIT = 2e-5
"""Another action may only be chosen if its value is closer to the best one than this."""

_CHECKED = ((1, 3, 1), (5, 60, 2))
"""Boards, plies, and seed of the batches with which every file is compared."""


class ExportError(RuntimeError):
    """A file would not play like the agent. Nothing was written."""


@dataclass(frozen=True, slots=True)
class About:
    """Which agent it is. The engine shows this, and records of games contain it."""

    agent: str
    """The name in its population, like ``alpha1``."""
    design: str
    """The name of its variant, like ``free``."""
    run: str
    completed: int
    """Completed generations, C. The files of a run contain the last one instead, C - 1."""
    updates: int


def write_agent(
    agent: Agent, about: About, path: str | PathLike[str], cache: TemplateCache
) -> None:
    """Write the file of an agent, which must be on the CPU, after comparing it with PyTorch.

    Raises ``ValueError`` for a network that cannot be exported, and ``ExportError`` if the file
    computes something else. Then an earlier file stays.
    """
    config = agent.network.config
    require_exportable(config)
    model = cache.get(config, agent.policy)
    put_weights(model, agent)
    document = {
        "format": FORMAT,
        "version": VERSION,
        "contract": CONTRACT_VERSION,
        "inputs": [[name, kind] for name, kind in INPUTS.items()],
        "history": config.history,
        "perspective": "actor",
        "draw_policy": "auto",
        **asdict(about),
        "weights": fingerprint(agent),
    }
    onnx.helper.set_model_props(model, {METADATA_KEY: json.dumps(document)})
    data = model.SerializeToString(deterministic=True)
    compare(agent, data)
    write_whole(Path(path), data)


def put_weights(model: onnx.ModelProto, agent: Agent) -> None:
    """Replace all weights of a template. Raises ``ExportError`` if they do not fit exactly."""
    # Not ``state_dict``, which leaves out buffers that follow from the configuration.
    state = {**dict(agent.named_parameters()), **dict(agent.named_buffers())}
    state = {f"agent.{name}": tensor.detach() for name, tensor in state.items()}
    places = {one.name: one for one in model.graph.initializer if one.name.startswith("agent.")}
    if state.keys() != places.keys():
        raise ExportError(f"missing or unknown weights: {sorted(state.keys() ^ places.keys())}")
    for name, tensor in state.items():
        weights = numpy_helper.from_array(tensor.numpy(), name)
        place = places[name]
        if (weights.data_type, weights.dims) != (place.data_type, place.dims):
            raise ExportError(f"{name} has the shape {list(weights.dims)}, not {list(place.dims)}")
        place.CopyFrom(weights)


def open_session(data: bytes) -> onnxruntime.InferenceSession:
    """Return a session on one thread of the CPU."""
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3  # Without hints about its own optimizations.
    return onnxruntime.InferenceSession(data, options, providers=["CPUExecutionProvider"])


@torch.inference_mode()
def compare(agent: Agent, data: bytes) -> None:
    """Raise ``ExportError`` if a file and an agent disagree on some boards."""
    session, config = open_session(data), agent.network.config
    for boards, plies, seed in _CHECKED:
        observation = random_boards(boards, plies, config.history, seed=seed)
        inputs = agent.prepare(observation, perspective="actor")
        expected = agent.eval()(inputs)
        best = legal_argmax(expected, inputs.legal_mask)
        q, action = session.run(None, feed(observation, config))
        require_close(expected.numpy(), best.numpy(), q, action, inputs.legal_mask.numpy())


def require_close(
    expected: np.ndarray, best: np.ndarray, q: np.ndarray, action: np.ndarray, legal: np.ndarray
) -> None:
    """Raise ``ExportError`` if values or actions differ more than the limits allow."""
    if q.shape != expected.shape or not np.isfinite(q[legal]).all():
        raise ExportError(f"the file returns {q.shape}, with values that are not finite or missing")
    if (apart := float(np.abs(q - expected).max(initial=0))) > VALUE_LIMIT:
        raise ExportError(f"a value differs by {apart:.1e} from the one of PyTorch")
    rows = np.flatnonzero(action != best)
    if not legal[rows, action[rows]].all():
        raise ExportError("the file chooses an action that is not legal")
    if (expected[rows, best[rows]] - expected[rows, action[rows]] > MOVE_LIMIT).any():
        raise ExportError("the file chooses another action than PyTorch")


def read_about(path: str | PathLike[str]) -> dict[str, Any]:
    """Return what the file says about the agent. Raises ``ValueError`` for any other file."""
    try:
        model = onnx.load(path)
    except Exception as error:  # The type depends on what is wrong with the file.
        raise ValueError(f"{path} is no ONNX file: {error}") from None
    texts = {one.key: one.value for one in model.metadata_props}
    if METADATA_KEY not in texts:
        raise ValueError(f"{path} contains no agent")
    document = json.loads(texts[METADATA_KEY])
    if (document.get("format"), document.get("version")) != (FORMAT, VERSION):
        raise ValueError(f"{path} has another format")
    return dict(document)
