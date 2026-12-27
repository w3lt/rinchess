r"""Run a finite number of generations of the population. Nothing starts without being asked.

    python examples/population_run.py --config pilot8 --device mps --generations 5 --minutes 240 \
        --output results/population/first

``pilot8`` is the experiment with eight instances, and ``pilot`` the earlier one with four agents.
``smoke8`` and ``smoke`` are short tests of them.

``--generations`` and ``--minutes`` are both needed. The time is only looked at between two
generations: the next one begins if one as long as the last one would still fit. So a generation
is never cut off, but one that takes longer than the last can exceed the time.

The output directory gets ``manifest.json``, one line of ``generations.jsonl`` for each completed
generation, and with ``--export`` the agents of the last completed one. An interruption
during a generation ends the run. What was written before stays valid, but training cannot be
resumed from it. ``checkpoint_run.py`` writes runs that can go on.
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from model_check import ignores_bias
from rinchess_rl.population import (
    ALL_FREE,
    EIGHT_FREE,
    EXPLICIT_RULES,
    Population,
    PopulationConfig,
    manifest,
    pilot8_config,
    save_exported,
    smoke8_config,
    smoke_config,
)

CONFIGURATIONS = ("pilot8", "smoke8", "pilot", "smoke")
"""The names of all runs, first those with eight instances."""


def positive(text: str) -> float:
    """Read a positive number of minutes."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a positive number, not {text!r}")
    return value


def count(text: str) -> int:
    """Read a positive number of generations."""
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text!r}")
    return int(text)


def is_tracked_place(directory: Path) -> bool:
    """Return whether git would offer to commit files in this directory."""
    parent = next(one for one in (directory, *directory.parents) if one.exists())
    command = ["git", "-C", str(parent), "check-ignore", "-q", str(directory / "manifest.json")]
    # 0 means ignored, 1 not ignored, and 128 that this is no repository.
    return subprocess.run(command, capture_output=True, check=False).returncode == 1


def describe(found: dict[str, Any]) -> str:
    """Return a few lines about one generation."""
    games, budget, seconds = found["games"], found["budget"], found["seconds"]
    lines = [
        f"generation {found['generation']}: {games['games']} games, {games['plies']} plies, "
        f"endings {games['endings']}, {seconds['all'] / 60:.1f} min",
        f"  insertions {budget['cumulative_insertions']} of {budget['warmup']}, "
        f"{budget['completed_steps_per_learner']} updates of each agent",
    ]
    width = max(5, *map(len, found["agents"]))
    for name, agent in found["agents"].items():
        policy, learning = agent["policy"], agent["learning"]
        share = (policy["entropy_share_of_uniform"] or {}).get("mean", math.nan)
        line = (
            f"  {name:{width}} {agent['variant']:11} epsilon {policy['epsilon']:.3f}, "
            f"T {policy['temperature']:.3f}, entropy {share:.1%} of uniform"
        )
        if learning["steps"]:
            line += (
                f", loss {learning['loss']['p50']:.3f}, clipped {learning['clipped_share']:.0%}, "
                f"{agent['samples_per_insertion']:.2f} samples per insertion"
            )
        lines.append(line)
    if any(agent["policy"]["is_uniform_by_design"] for agent in found["agents"].values()):
        lines.append("  all choices were uniform: epsilon is still 1")
    return "\n".join([*lines, *(f"  WARNING: {text}" for text in found["warnings"])])


def configuration(options: argparse.Namespace) -> PopulationConfig:
    """Return the configuration that was asked for."""
    changes: dict[str, Any] = {}
    is_eight = options.config in ("pilot8", "smoke8")
    if options.all_free:
        changes["variants"] = EIGHT_FREE if is_eight else ALL_FREE
    if options.explicit_claims:
        changes["rules"] = EXPLICIT_RULES
    if options.config in ("smoke", "smoke8"):
        if options.explicit_claims:
            raise SystemExit("--explicit-claims is a choice for the pilot")
        return (smoke8_config if is_eight else smoke_config)(seed=options.seed, **changes)
    names = [options.config, *(["all-free"] if options.all_free else [])]
    names += ["explicit-claims"] if options.explicit_claims else []
    label = "-".join(names)
    make = pilot8_config if is_eight else PopulationConfig
    return make(run=label, seed=options.seed, label=label, **changes)


def run(population: Population, options: argparse.Namespace) -> None:
    """Complete generations until their number or the time is used up."""
    begin = time.monotonic()
    last = 0.0
    for _ in range(options.generations):
        used = time.monotonic() - begin
        if used + last > options.minutes * 60:
            print(f"{used / 60:.1f} min are over, and another generation would not fit")
            return
        report = population.run_generation()
        last = time.monotonic() - begin - used
        with (options.output / "generations.jsonl").open("a") as file:
            file.write(report.document + "\n")
        if options.export:
            for name in population.config.variants:
                save_exported(population.exported(name), options.output / f"{name}.pt")
        print(describe(report.to_dict()), flush=True)


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--generations", type=count, required=True, help="at most this many")
    parser.add_argument("--minutes", type=positive, required=True, help="begin none after this")
    parser.add_argument("--output", type=Path, required=True, help="a new directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--all-free", action="store_true", help="the control without variants")
    parser.add_argument(
        "--explicit-claims", action="store_true", help="another experiment: claims are actions"
    )
    parser.add_argument("--export", action="store_true", help="write the agents for inference")
    options = parser.parse_args()
    config = configuration(options)
    options.output = options.output.resolve()
    if options.output.exists() and any(options.output.iterdir()):
        raise SystemExit(f"{options.output} is not empty")
    if is_tracked_place(options.output):
        raise SystemExit(f"{options.output} is a tracked place; use results/, which is ignored")
    device = torch.device(options.device)
    if device.type not in [one.type for one in device_check.available_devices()]:
        raise SystemExit(f"there is no device {options.device}")
    if ignores_bias(device):
        raise SystemExit(f"{device} ignores the bias of nn.Linear; do not train there")

    options.output.mkdir(parents=True, exist_ok=True)
    found = manifest(config, device)
    limits = {"generations": options.generations, "minutes": options.minutes}
    text = json.dumps(found | {"limits": limits}, indent=2, allow_nan=False)
    (options.output / "manifest.json").write_text(text + "\n")
    print(f"{config.label}, seed {config.seed}, {device}, configuration {config.digest()}")
    population = Population(config, device)
    try:
        run(population, options)
    except BaseException as error:
        last = population.boundary.generation
        text = "none" if last is None else f"generation {last}"
        state = population.problem or "the run was between two generations"
        print(f"stopped: {state}; last completed: {text}", file=sys.stderr)
        if isinstance(error, KeyboardInterrupt):
            raise SystemExit(130) from None
        raise
    print(f"completed {population.boundary.completed} generations")


if __name__ == "__main__":
    main()
