"""Estimate time and compute units of a run from the time of a generation.

    python benchmarks/costs.py --units-per-hour 2.1 --reports l4.json
    python benchmarks/costs.py --units-per-hour 2.1 --minutes 9.5

You read the rate from the page of your runtime, because Google documents no interface for it and
changes it. Everything here is a **projection**: it multiplies the time of one generation, and
assumes that later ones take as long, that the rate stays, and that sessions end when planned.
"""

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from bench import table
from rinchess_rl.evaluation import Cadence, pilot_evaluation, plan_round
from rinchess_rl.population import EIGHT_VARIANTS

GOALS = (200, 500, 1_000, 5_000, 10_000)
"""Numbers of completed generations."""
UNITS = 200
"""How many units the number of affordable generations is about."""
OBSERVED = {"Apple M5": 21.69, "Apple M4 Pro": 22.84}
"""Minutes for a generation of earlier runs. They were observed on machines with other work, for
generations of different lengths, and with evaluation left out. No benchmark measured them."""
OVERHEAD = 8.0
"""Minutes of a session without training: installing, restoring, and the last backup."""
SESSION = 10.0
"""Hours after which a session ends by itself. Colab ends most of them after 12 at the latest."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Costs:
    """What a machine needs, and what it costs."""

    minutes: float
    """For one generation, with writing it."""
    units_per_hour: float
    evaluation_seconds: float = 0.0
    """For one pair of evaluation games, or 0 if nobody measured it."""
    overhead: float = OVERHEAD
    """Minutes of each session without training."""
    session: float = SESSION
    """Hours of a session at most."""

    def __post_init__(self) -> None:
        """Reject numbers that make no sense."""
        positive = (self.minutes, self.units_per_hour, self.session)
        if not all(math.isfinite(one) and one > 0 for one in positive):
            raise ValueError("the time, the rate, and the session must be positive")
        others = (self.evaluation_seconds, self.overhead)
        if not all(math.isfinite(one) and one >= 0 for one in others):
            raise ValueError("the overhead and the evaluation cannot be negative")
        if self.overhead + self.minutes > self.session * 60:
            raise ValueError("no generation fits into a session")

    def goal(self, completed: int, first: int = 0) -> dict[str, float]:
        """Return time and units for the generations from ``first`` to a goal."""
        training = (completed - first) * self.minutes / 60
        pairs = evaluation_pairs(completed) - evaluation_pairs(first)
        evaluation = pairs * self.evaluation_seconds / 3600
        sessions = math.ceil((training + evaluation) / (self.session - self.overhead / 60))
        hours = training + evaluation + sessions * self.overhead / 60
        return {
            "generations": completed,
            "training_hours": training,
            "evaluation_hours": evaluation,
            "sessions": sessions,
            "hours": hours,
            "units": hours * self.units_per_hour,
        }

    def to_dict(self, goals: Sequence[int] = GOALS) -> dict[str, Any]:
        """Return everything as plain data, with what it assumes."""
        per_generation = self.minutes / 60 * self.units_per_hour
        return {
            "is_projection": True,
            "assumptions": self.assumptions(),
            "units_per_hour": self.units_per_hour,
            "minutes_per_generation": self.minutes,
            "units_per_generation": per_generation,
            "generations_per_unit": 1 / per_generation,
            f"generations_per_{UNITS}_units": UNITS / per_generation,
            "goals": [self.goal(one) for one in goals],
            "observed_minutes_elsewhere": dict(OBSERVED),
        }

    def assumptions(self) -> list[str]:
        """Say what has to be true for the projection."""
        return [
            f"every generation takes {self.minutes:.2f} min",
            f"the rate stays {self.units_per_hour:g} units per hour, as entered by hand",
            f"a session lasts {self.session:g} h, of which {self.overhead:g} min are no training",
            f"a pair of evaluation games takes {self.evaluation_seconds:.2f} s"
            if self.evaluation_seconds
            else "the evaluation costs nothing, because it was not measured",
            "nothing is lost when a session ends early",
        ]


@cache
def _round_sizes() -> tuple[int, int]:
    """Return the pairs of games of a league, and those against one earlier boundary."""
    definition = pilot_evaluation(seed=1, device="cpu")
    agents, cadence = tuple(EIGHT_VARIANTS), definition.cadence
    league = len(plan_round(cadence.league, agents, definition))
    whole = len(plan_round(cadence.history, agents, definition))
    return league, whole - league * cadence.has_league(cadence.history)


def evaluation_pairs(completed: int) -> int:
    """Return how many pairs of evaluation games ``pilot8`` plays until a boundary."""
    league, history = _round_sizes()
    cadence = Cadence()
    rounds = range(cadence.history, completed + 1, cadence.history)
    return completed // cadence.league * league + history * sum(
        len(cadence.anchors(one)) for one in rounds
    )


def show(costs: Costs, goals: Sequence[int] = GOALS) -> None:
    """Print the projection."""
    print(*markdown(costs.to_dict(goals)), sep="\n")


def markdown(found: Mapping[str, Any]) -> list[str]:
    """Return the lines of the result of ``Costs.to_dict``."""
    lines = [
        "**Projection, no measurement.** It assumes that:",
        "",
        *(f"- {one}" for one in found["assumptions"]),
        "",
        f"- {found['units_per_generation']:.3f} units for a generation",
        f"- {found['generations_per_unit']:.2f} generations for a unit",
        f"- {found[f'generations_per_{UNITS}_units']:,.0f} generations for {UNITS} units, "
        "without evaluation and overhead",
        "",
        "| goal | training, h | evaluation, h | sessions | all, h | units |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| G{one['generations']} | {one['training_hours']:,.1f} | {one['evaluation_hours']:,.1f} "
        f"| {one['sessions']:,} | {one['hours']:,.1f} | {one['units']:,.0f} |"
        for one in found["goals"]
    ]
    observed = ", ".join(
        f"{name} {minutes:.2f} min" for name, minutes in found["observed_minutes_elsewhere"].items()
    )
    return [*lines, "", f"Observed in earlier runs, not controlled: {observed} for a generation."]


def from_report(report: Mapping[str, Any], **options: Any) -> Costs:
    """Return the costs of the machine of a report by ``generation_bench.py``."""
    if report.get("format") != "rinchess-generation-bench" or report.get("status") != "measured":
        raise ValueError("this is no successful report of generation_bench.py")
    evaluation = report["evaluation"] or {"seconds_per_pair": 0.0}
    return Costs(
        minutes=report["typical_generation"]["minutes"],
        evaluation_seconds=evaluation["seconds_per_pair"],
        **options,
    )


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--units-per-hour", type=float, nargs="+", required=True, metavar="RATE")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--minutes", type=float, nargs="+", help="for a generation")
    source.add_argument("--reports", type=Path, nargs="+", help="by generation_bench.py")
    parser.add_argument("--overhead", type=float, default=OVERHEAD, help="minutes of each session")
    parser.add_argument("--session", type=float, default=SESSION, help="hours of a session")
    parser.add_argument("--goals", type=int, nargs="+", default=GOALS)
    options = parser.parse_args()
    given = options.minutes or options.reports
    if len(given) != len(options.units_per_hour):
        parser.error("every time or report needs its own rate")
    shared = {"overhead": options.overhead, "session": options.session}
    rows = []
    for one, rate in zip(given, options.units_per_hour, strict=True):
        try:
            if isinstance(one, Path):
                report = json.loads(one.read_text())
                name = report.get("host", {}).get("gpu") or one.stem
                costs = from_report(report, units_per_hour=rate, **shared)
            else:
                name = f"{one:g} min"
                costs = Costs(minutes=one, units_per_hour=rate, **shared)
            print(f"\n## {name}\n")
            show(costs, options.goals)
            goal = costs.goal(options.goals[0])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SystemExit(f"{one}: {error}") from None
        rows.append(
            [name, f"{costs.minutes:.2f}", f"{goal['hours']:,.1f}", f"{goal['units']:,.0f}"]
        )
    if len(rows) > 1:
        title = f"Projected for G{options.goals[0]}"
        table(title, ["machine", "min for a generation", "h", "units"], rows)


if __name__ == "__main__":
    main()
