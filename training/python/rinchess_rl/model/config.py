"""The configuration of the action-value networks.

Every option is explicit. Combinations that contradict each other are errors, so a
recorded configuration never claims a mechanism that did not run.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from types import MappingProxyType
from typing import Any, Literal

from rinchess_rl.relations import Ablation

type Backbone = Literal["relational", "square"]
type Decoder = Literal["relational", "direct"]
type EdgeAccess = Literal["direct", "pooled"]
type Head = Literal["dueling", "standard"]
type GatedSum = Literal["scaled", "plain"]
type Inspection = Literal["softmax", "entmax15"]

HISTORY_LENGTHS = (1, 4, 8)
RELATION_CHANNELS: Mapping[Ablation, int] = MappingProxyType(
    {
        Ablation.TOKENS: 0,
        Ablation.GEOMETRY: 12,
        Ablation.ATTACKS: 1,
        Ablation.GEOMETRY_ATTACKS: 13,
        Ablation.FULL: 18,
    }
)
"""The number of channels of ``tensors.pair_channels`` for each set of features."""

_CHOICES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "backbone": ("relational", "square"),
        "decoder": ("relational", "direct"),
        "edge_access": ("direct", "pooled"),
        "head": ("dueling", "standard"),
        "gated_sum": ("scaled", "plain"),
        "inspection": ("softmax", "entmax15"),
    }
)
_LATER_OPTIONS: Mapping[str, str] = MappingProxyType(
    {"gated_sum": "scaled", "inspection": "softmax"}
)
"""Options that files of earlier versions do not have, and what those networks compute.

``to_dict`` only contains them if they differ from that. So files of networks that existed before
stay the same, and earlier versions reject the others, whose parameters they would accept."""
_EDGE_OPTIONS = ("edge_nodes", "edge_composition", "edge_feedback")


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelConfig:
    """All choices that define a network. The defaults are the preset ``small``."""

    width: int = 128
    """D, the width of pieces, global tokens, and actions."""
    square_width: int = 64
    """S, the width of the 64 squares."""
    edge_width: int = 16
    """E, the width of the state of an ordered pair of pieces."""
    edge_read_width: int = 32
    """The width of all heads together when tokens or actions read pairs of pieces."""
    global_tokens: int = 4
    """K."""
    blocks: int = 6
    """L, the number of blocks of the backbone."""
    heads: int = 8
    expansion: int = 4
    """The width of the hidden layer of a feed-forward network, relative to its input."""
    decoder_blocks: int = 2
    history: int = 8
    """H, the number of positions in an observation, including the current one."""

    backbone: Backbone = "relational"
    """``square`` is the baseline: attention between all 64 squares and no pieces."""
    relations: Ablation = Ablation.FULL
    """The explicit features of pairs of squares that the network may see."""
    explicit_bias: bool = True
    """Whether these features are added to the logits of attention."""
    geometry_mlp: bool = True
    """Whether squares are described by geometry too, and not only by file and rank."""

    dynamic_edges: bool = True
    """Whether pairs of pieces have a state that the blocks update."""
    edge_nodes: bool = True
    """Whether both pieces of a pair update its state."""
    edge_composition: bool = True
    """Whether pairs ``i -> k`` and ``k -> j`` update the pair ``i -> j``."""
    edge_feedback: bool = True
    """Whether the global tokens update the pairs."""

    influence_heads: tuple[int, int, int] = (4, 2, 2)
    """Heads with which squares read all, only own, and only opposing pieces."""
    gated_influence: bool = True
    """Whether squares also add up gated values, which keeps the number of pieces."""
    gated_sum: GatedSum = "scaled"
    """``scaled`` divides the gated sum by the root of the number of visible pieces, ``plain``
    does not."""
    inspection: Inspection = "softmax"
    """How pieces weigh the squares that they read. ``entmax15`` can give a square no weight."""
    global_feedback: bool = True
    """Whether the global tokens are read by pieces, squares, and pairs."""

    decoder: Decoder = "relational"
    """``direct`` scores actions from their own squares and the pooled global tokens."""
    edge_access: EdgeAccess = "direct"
    """``pooled`` is an approximation: actions read one mean of outgoing pairs per piece."""
    head: Head = "dueling"

    action_chunk: int | None = None
    """How many actions are decoded at once, ``None`` for all. Never changes results."""
    checkpoint: bool = False
    """Whether blocks are computed again in the backward pass to save memory."""

    def __post_init__(self) -> None:
        """Reject what is out of range or contradictory."""
        object.__setattr__(self, "relations", Ablation(self.relations))
        object.__setattr__(self, "influence_heads", tuple(self.influence_heads))
        self._check_numbers()
        for name, choices in _CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, not {getattr(self, name)!r}")
        self._check_heads()
        self._check_features()
        self._check_edges()
        if self.backbone == "square":
            self._check_square_backbone()
        if self.gated_sum != "scaled" and not self.gated_influence:
            raise ValueError("gated_sum changes the gated influence, which is off")

    def _check_numbers(self) -> None:
        names = ["width", "square_width", "edge_width", "edge_read_width", "global_tokens"]
        names += ["blocks", "heads", "expansion", "decoder_blocks"]
        names += ["action_chunk"] if self.action_chunk is not None else []
        for name in names:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer, not {value!r}")
        if self.history not in HISTORY_LENGTHS:
            raise ValueError(f"history must be one of {HISTORY_LENGTHS}, not {self.history!r}")

    def _check_heads(self) -> None:
        for name in ("width", "square_width", "edge_width", "edge_read_width"):
            if getattr(self, name) % self.heads:
                raise ValueError(f"{name} must be divisible by the {self.heads} heads")
        heads = self.influence_heads
        if len(heads) != 3 or min(heads) < 0 or sum(heads) != self.heads:
            raise ValueError(f"influence_heads {heads} must be 3 numbers with sum {self.heads}")
        if heads[1] != heads[2]:
            raise ValueError(f"influence_heads {heads} must pair own with opposing heads")

    def _check_features(self) -> None:
        if self.explicit_bias and self.relation_channels == 0:
            raise ValueError("explicit_bias needs relations, but 'tokens' has no channels")
        if self.geometry_mlp and not self.has_geometry:
            raise ValueError(f"geometry_mlp would reveal what relations={self.relations} excludes")

    def _check_edges(self) -> None:
        enabled = [name for name in _EDGE_OPTIONS if getattr(self, name)]
        if not self.dynamic_edges:
            if enabled:
                raise ValueError(f"{enabled} need dynamic_edges")
            if self.edge_access == "pooled":
                raise ValueError("edge_access='pooled' needs dynamic_edges")
            return
        if self.edge_feedback and not self.global_feedback:
            raise ValueError("edge_feedback is a part of global_feedback, which is off")
        if self.relation_channels == 0 and not (self.edge_nodes or self.edge_feedback):
            raise ValueError("without relations, nodes, and feedback all pairs would stay zero")
        if self.edge_access == "pooled" and self.decoder == "direct":
            raise ValueError("the direct decoder does not read pairs, so nothing can be pooled")

    def _check_square_backbone(self) -> None:
        if self.dynamic_edges:
            raise ValueError("the square backbone has no pieces, so dynamic_edges must be off")
        if self.decoder != "direct":
            raise ValueError("the square backbone needs decoder='direct'")
        if self.gated_influence:
            raise ValueError("the square backbone has no influence, so gated_influence must be off")
        if self.inspection != "softmax":
            raise ValueError("the square backbone has no pieces that could inspect squares")

    @property
    def relation_channels(self) -> int:
        """The number of explicit features of a pair of squares."""
        return RELATION_CHANNELS[self.relations]

    @property
    def has_geometry(self) -> bool:
        """Whether the explicit features contain geometry."""
        return self.relation_channels >= RELATION_CHANNELS[Ablation.GEOMETRY]

    @property
    def uses_relations(self) -> bool:
        """Whether the network reads the features of pairs in a batch."""
        return self.relation_channels > 0 and (self.explicit_bias or self.dynamic_edges)

    def replace(self, **changes: Any) -> "ModelConfig":
        """Return a changed copy, which is validated again."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        """Return all options as numbers, strings, and lists, for JSON and checkpoints.

        ``gated_sum`` and ``inspection`` are missing if they are as in earlier versions.
        """
        values = asdict(self)
        for name, usual in _LATER_OPTIONS.items():
            if values[name] == usual:
                del values[name]
        return values | {
            "relations": self.relations.value,
            "influence_heads": list(self.influence_heads),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ModelConfig":
        """Read the result of ``to_dict``. Every option must be present and known.

        Those that ``to_dict`` leaves out have the meaning of earlier versions.
        """
        names = {field.name for field in fields(cls)}
        values = {**_LATER_OPTIONS, **values}
        if names != set(values):
            raise ValueError(f"unknown or missing options: {sorted(names ^ set(values))}")
        return cls(**values)

    def resolved(self) -> dict[str, Any]:
        """Return every option, with ``None`` for those without any effect here."""
        values = {**_LATER_OPTIONS, **self.to_dict()}
        unused: list[str] = []
        if self.backbone == "square":
            unused += ["influence_heads", "gated_influence", "inspection"]
        if not self.gated_influence:
            unused.append("gated_sum")
        if not self.dynamic_edges:
            unused += ["edge_width", *_EDGE_OPTIONS]
        if self.decoder == "direct":
            unused += ["decoder_blocks", "action_chunk"]
        if not self.dynamic_edges or self.decoder == "direct":
            unused.append("edge_access")
        if not self.dynamic_edges:
            unused.append("edge_read_width")
        return values | dict.fromkeys(unused)


PRESETS: Mapping[str, ModelConfig] = MappingProxyType(
    {
        "tiny": ModelConfig(
            width=64,
            square_width=32,
            edge_width=8,
            edge_read_width=16,
            blocks=3,
            decoder_blocks=1,
        ),
        "small": ModelConfig(),
        "base": ModelConfig(
            width=256, square_width=128, edge_width=32, edge_read_width=64, blocks=8
        ),
    }
)


def preset(name: str = "small", **changes: Any) -> ModelConfig:
    """Return a preset, optionally with other options."""
    if name not in PRESETS:
        raise ValueError(f"there is no preset {name!r}, only {sorted(PRESETS)}")
    return PRESETS[name].replace(**changes)
