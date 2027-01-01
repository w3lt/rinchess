"""Trained agents as files that the engine ``rinchess-agent`` plays.

A file contains everything between the numbers of the native encoder and the chosen action, so
the engine knows nothing about networks. It is exported from the same code that training runs.
The packages of the dependency group ``onnx`` are needed. ``ARCHITECTURE.md`` of the crate
``rinchess-inference`` defines the format.
"""

from rinchess_rl.inference.files import (
    MOVE_LIMIT,
    VALUE_LIMIT,
    About,
    ExportError,
    compare,
    read_about,
    write_agent,
)
from rinchess_rl.inference.graph import INPUTS, PlayingGraph, feed, require_exportable
from rinchess_rl.inference.runs import export_agents
from rinchess_rl.inference.template import TemplateCache, make_template

__all__ = [
    "INPUTS",
    "MOVE_LIMIT",
    "VALUE_LIMIT",
    "About",
    "ExportError",
    "PlayingGraph",
    "TemplateCache",
    "compare",
    "export_agents",
    "feed",
    "make_template",
    "read_about",
    "require_exportable",
    "write_agent",
]
