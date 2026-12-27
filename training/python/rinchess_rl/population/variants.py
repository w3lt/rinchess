"""The four agents of the pilot, and what each of them does differently.

A name of an agent and its variant are independent: seeds, memories, and random numbers belong
to the name, so four agents with the same variant are still four different learners. ``alpha``
and ``gamma`` are names here. They have nothing to do with the exponent of a replay memory or
with a discount.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from rinchess_rl.model.config import GatedSum, Inspection, ModelConfig
from rinchess_rl.population.policy import Schedule, schedule
from rinchess_rl.strict import NUMBER, StateError, items, record, versions

AGENTS = ("alpha", "beta", "delta", "gamma")
"""The permanent names, in the order of a replay memory."""

VARIANT_VERSION = 1
"""The meaning of the names of all variants."""

BASE = schedule(
    "base", (0, 1.0, 1.0), (5_000, 0.10, 0.20), (25_000, 0.02, 0.05), (50_000, 0.02, 0.05)
)
PERSISTENT = schedule(
    "persistent", (0, 1.0, 1.0), (5_000, 0.10, 0.40), (25_000, 0.02, 0.10), (50_000, 0.02, 0.10)
)


@dataclass(frozen=True, slots=True)
class Variant:
    """One change, or none, to the network or to how it is used for collection."""

    name: str
    gated_sum: GatedSum = "scaled"
    inspection: Inspection = "softmax"
    schedule: Schedule = BASE

    def configure(self, base: ModelConfig) -> ModelConfig:
        """Return the configuration of the network. ``base`` must be without any change."""
        if (base.gated_sum, base.inspection) != ("scaled", "softmax"):
            raise ValueError("the common configuration must not contain a change of a variant")
        return base.replace(gated_sum=self.gated_sum, inspection=self.inspection)

    def to_dict(self) -> dict[str, Any]:
        """Return everything that defines the variant, for JSON and files."""
        return {
            "name": self.name,
            "version": VARIANT_VERSION,
            "gated_sum": self.gated_sum,
            "inspection": self.inspection,
            "schedule": self.schedule.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Any) -> "Variant":
        """Read the result of ``to_dict``. Raises ``StateError`` for anything else."""
        found = record(
            value,
            "the variant",
            name=str,
            version=int,
            gated_sum=str,
            inspection=str,
            schedule=dict,
        )
        versions(found, "the variant", version=VARIANT_VERSION)
        plan = record(found["schedule"], "the schedule", name=str, knots=list)
        knots = items(plan["knots"], "the knots", list)
        if any(len(items(one, "a knot", NUMBER)) != 3 or type(one[0]) is not int for one in knots):
            raise StateError("a knot needs an update, epsilon, and a temperature")
        return cls(
            found["name"],
            gated_sum=found["gated_sum"],
            inspection=found["inspection"],
            schedule=schedule(plan["name"], *((u, e, t) for u, e, t in knots)),
        )

    def can_become(self, other: "Variant") -> bool:
        """Return whether only the schedule of future choices differs, and not the network."""
        return (self.gated_sum, self.inspection) == (other.gated_sum, other.inspection)


FREE = Variant("free")
RELATIONAL = Variant("relational", gated_sum="plain")
SPATIAL = Variant("spatial", inspection="entmax15")
EXPLORATORY = Variant("exploratory", schedule=PERSISTENT)

VARIANTS: Mapping[str, Variant] = MappingProxyType(
    {one.name: one for one in (FREE, RELATIONAL, SPATIAL, EXPLORATORY)}
)
PILOT_VARIANTS: Mapping[str, Variant] = MappingProxyType(
    {"alpha": FREE, "beta": RELATIONAL, "delta": EXPLORATORY, "gamma": SPATIAL}
)
ALL_FREE: Mapping[str, Variant] = MappingProxyType(dict.fromkeys(AGENTS, FREE))
"""The control: four learners that differ only in their initialization and random numbers."""
