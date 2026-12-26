"""The planned comparisons, as options that differ from a preset.

The variants of one experiment differ only in what it is about. Nothing is trained here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rinchess_rl.model.config import ModelConfig, preset

type Options = Mapping[str, Any]

NO_EDGES: Options = MappingProxyType(
    {
        "dynamic_edges": False,
        "edge_nodes": False,
        "edge_composition": False,
        "edge_feedback": False,
    }
)
_NODES: Options = MappingProxyType({"edge_composition": False, "edge_feedback": False})
_SIMPLE: Options = MappingProxyType({**NO_EDGES, "decoder": "direct"})


@dataclass(frozen=True, slots=True)
class Experiment:
    """A question and the networks that are compared to answer it."""

    question: str
    variants: Mapping[str, Options]
    """Options for each variant. All others are those of the preset."""


EXPERIMENTS: Mapping[str, Experiment] = MappingProxyType(
    {
        "A0": Experiment(
            "Dense attention between 64 squares, the baseline of A1",
            {"squares": {**_SIMPLE, "backbone": "square", "gated_influence": False}},
        ),
        "A1": Experiment(
            "Pieces and squares as separate streams, with the readout of A0",
            {
                "pieces-and-space": _SIMPLE,
                # A0 has no gated sum either, so this one differs in fewer mechanisms from it.
                "pieces-and-space-softmax": {**_SIMPLE, "gated_influence": False},
            },
        ),
        "A2": Experiment(
            "Explicit relations, without dynamic edges",
            {
                "bias-off": {**NO_EDGES, "explicit_bias": False},
                "tokens": {
                    **NO_EDGES,
                    "relations": "tokens",
                    "explicit_bias": False,
                    "geometry_mlp": False,
                },
                "geometry": {**NO_EDGES, "relations": "geometry"},
                "attacks": {**NO_EDGES, "relations": "attacks", "geometry_mlp": False},
                "geometry+attacks": {**NO_EDGES, "relations": "geometry+attacks"},
                "full": NO_EDGES,
            },
        ),
        "A3": Experiment(
            "States of pairs that only their two pieces update",
            {"no-edges": NO_EDGES, "nodes": _NODES},
        ),
        "A4": Experiment(
            "Composition of directed pairs",
            {"nodes": _NODES, "nodes+composition": {"edge_feedback": False}},
        ),
        "A5": Experiment(
            "Global tokens that only read, or that are read too",
            {"reads": {"global_feedback": False, "edge_feedback": False}, "feedback": {}},
        ),
        "A6": Experiment(
            "The number of global tokens",
            {f"K={count}": {"global_tokens": count} for count in (1, 4, 8)},
        ),
        "A7": Experiment(
            "Geometry in the vectors of squares, with the same bias of pairs",
            {"file+rank": {"geometry_mlp": False}, "file+rank+geometry": {}},
        ),
        "A8": Experiment(
            "Heads for all, own, and opposing pieces",
            {
                "unified": {"influence_heads": (8, 0, 0)},
                "separate": {"influence_heads": (0, 4, 4)},
                "hybrid": {"influence_heads": (4, 2, 2)},
            },
        ),
        "A9": Experiment(
            "A softmax alone, or with a gated sum",
            {"softmax": {"gated_influence": False}, "softmax+gates": {}},
        ),
        "A10": Experiment(
            "What an action reads",
            {
                "direct": {"decoder": "direct"},
                "relational-pooled-edges": {"edge_access": "pooled"},
                "relational": {},
            },
        ),
        "A11": Experiment(
            "The head on the same backbone",
            {"standard": {"head": "standard"}, "dueling": {}},
        ),
    }
)


def ablation(experiment: str, variant: str, base: str = "small") -> ModelConfig:
    """Return the configuration of one variant, based on a preset."""
    return preset(base, **EXPERIMENTS[experiment].variants[variant])


def all_ablations(base: str = "small") -> dict[str, ModelConfig]:
    """Return every variant with a name such as ``A6/K=8``."""
    return {
        f"{name}/{variant}": ablation(name, variant, base)
        for name, experiment in EXPERIMENTS.items()
        for variant in experiment.variants
    }
