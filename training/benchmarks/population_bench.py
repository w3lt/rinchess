"""Measure the parts of a generation of the population.

``--quick`` ends within about two minutes: weights of attention, evaluations as in play, updates
of the three architectures, and one small generation of games with at most 40 plies, from
planning to learning. ``--full`` also plays one complete generation of the pilot, 240 games with
at most 400 plies, without learning from it. That takes minutes and is no training run.

``--profile pilot8`` measures the same for eight instances. Its small generation has 56 games.
Then all 560 games of the real schedule are begun in the usual 240 slots and cut off after 12
plies, without learning, to see how many rows one evaluation gets. That is no generation of the
pilot, and ``--quick`` never plays one.

Every device is synchronized before and after a measurement. All seeds are 0 and the networks are
new, so nothing here says how fast or how well an agent learns.
"""

import argparse
import json
import sys
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from bench import resident, table
from replay_bench import Bench, Timing
from rinchess_rl import Observation
from rinchess_rl.learning import Learner, take_rows
from rinchess_rl.machine import is_virtual_mac, processor
from rinchess_rl.model import ModelInputs
from rinchess_rl.model.sparse import attend_sparsely
from rinchess_rl.population import (
    PILOT_VARIANTS,
    Population,
    PopulationConfig,
    Tournament,
    manifest,
    pilot8_config,
)
from rinchess_rl.population.collect import NetworkActor
from rinchess_rl.replay import GameRules, ReplayConfig, Source, StartConfig
from torch.nn import functional

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from device_check import available_devices
from learner_check import example_learner, example_transitions
from model_check import ignores_bias

ARCHITECTURES = {"free": "alpha", "relational": "beta", "spatial": "gamma"}
BATCHES = (1, 16, 64, 128)
SMALL = PopulationConfig(
    run="bench",
    seed=0,
    label="benchmark",
    rules=GameRules(draw_policy="auto", max_plies=40, perspective="actor", history=8),
    starts=StartConfig(quotas={Source.STANDARD: 1, Source.RANDOM: 1}),
    replay=ReplayConfig(recent_capacity=5_000, historical_capacity=500),
    warmup=0,
    replay_ratio=Fraction(1, 2),
)
"""24 games and about three updates of each agent."""
GENERATION = PopulationConfig(run="bench", seed=0, label="benchmark")
"""The pilot, whose first generation is still warm-up."""


SMALL8 = pilot8_config(
    run="bench",
    seed=0,
    label="benchmark",
    tournament=Tournament({Source.STANDARD: 1}, {Source.RANDOM: 1}),
    rules=SMALL.rules,
    starts=StartConfig(quotas={Source.STANDARD: 1, Source.RANDOM: 1}),
    replay=SMALL.replay,
    warmup=0,
    replay_ratio=Fraction(1, 2),
)
"""56 games and about four updates of each instance."""
GENERATION8 = pilot8_config(run="bench", seed=0, label="benchmark")
SCHEDULE8 = replace(GENERATION8, rules=replace(GENERATION8.rules, max_plies=12), warmup=10**9)
"""All games of a generation of the pilot, but only their first plies, and no updates."""


@dataclass(frozen=True)
class Case:
    """What is measured for one experiment."""

    small: PopulationConfig
    generation: PopulationConfig
    schedule: PopulationConfig | None = None


def positions(rows: int) -> Observation:
    """Return positions of random games that go on."""
    env = SMALL.rules.environment(rows)
    observation = env.reset()
    for _ in range(16):
        result = env.step(env.random_actions(0), observation.generation)
        done = np.flatnonzero(result.done)
        observation = env.reset(slots=done) if len(done) else result.observation
    return observation


def attention(bench: Bench) -> None:
    """Compare both ways to weigh 64 squares, forward and backward, for a batch of updates."""
    generator = torch.Generator().manual_seed(0)
    shapes = ((64, 8, 32, 8), (64, 8, 64, 8), (64, 8, 64, 8), (64, 8, 32, 64))
    parts = [
        torch.randn(shape, generator=generator).to(bench.device).requires_grad_()
        for shape in shapes
    ]
    query, key, value, bias = parts

    def softmax() -> None:
        found = functional.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        torch.autograd.grad(found.sum(), parts)

    def sparse() -> None:
        torch.autograd.grad(attend_sparsely(query, key, value, bias).sum(), parts)

    rows = {
        name: bench.time(function, 64, bench.device)
        for name, function in (("softmax, fused", softmax), ("entmax-1.5", sparse))
    }
    bench.show("attention", "32 pieces read 64 squares, forward and backward", ["kind"], rows)


def inference(bench: Bench) -> None:
    """Measure what one choice needs before it is sampled: preparing, evaluating, copying."""
    observation = positions(max(BATCHES))
    rows = {}
    for name, agent in ARCHITECTURES.items():
        config = PILOT_VARIANTS[agent].configure(GENERATION.model)
        learner = example_learner(torch.device(bench.device), config=config)
        actor = NetworkActor(learner.online, "actor")  # type: ignore[arg-type]
        for size in BATCHES:
            seen = take_rows(observation, np.arange(size))
            rows[name, size] = bench.time(lambda a=actor, s=seen: a.values(s), size, bench.device)  # type: ignore[misc]
    bench.show("inference", "Values for play, tiny", ["network", "rows"], rows)


def updates(bench: Bench) -> None:
    """Measure one update of each architecture with a batch of the pilot."""
    size = GENERATION.batch_size
    transitions = example_transitions(size)
    rows: dict[str, Timing] = {}
    for name, agent in ARCHITECTURES.items():
        config = PILOT_VARIANTS[agent].configure(GENERATION.model)
        learner: Learner[ModelInputs] = example_learner(torch.device(bench.device), config=config)

        def update(one: Learner[ModelInputs] = learner) -> None:
            one.update(transitions.encode(one.online))  # type: ignore[arg-type]

        rows[name] = bench.time(update, size, bench.device)
    bench.show("updates", f"One update with {size} rows, tiny", ["network"], rows)


def generation(bench: Bench, key: str, title: str, config: PopulationConfig) -> None:
    """Run one real generation and show where its time went."""
    population = Population(config, bench.device)
    found = population.run_generation().to_dict()
    seconds, games = found["seconds"], found["games"]
    whole = seconds.pop("all")
    seconds["everything else"] = whole - sum(seconds.values())
    rows = [[name, f"{one:.2f}", f"{one / whole:.1%}"] for name, one in seconds.items()]
    table(title, ["phase", "s", "share"], [*rows, ["all", f"{whole:.2f}", "100%"]])
    steps = found["budget"]["completed_steps_per_learner"]
    insertions = found["budget"]["all_new_insertions"]
    print(
        f"\n{games['games']} games, {games['plies']} plies, {insertions} insertions, "
        f"{steps} updates of each agent, "
        f"{found['plies_per_second_of_collection']:,.0f} plies per second of collection\n"
        f"rows of {games['evaluations']} evaluations: {games['evaluated_rows_histogram']}, "
        f"{games['evaluated_rows'] / games['evaluations']:.1f} on average, with "
        f"{config.slots} slots and at most {config.inference_batch}\n"
        f"endings: {games['endings']}"
    )
    for name in ("device_allocated", "device_reserved"):
        if found["memory"][name] is not None:
            print(f"{name} apart from the process: {found['memory'][name] / 2**20:,.0f} MiB")
    bench.summary[key] = found


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument(
        "--profile", choices=("pilot", "pilot8"), default="pilot", help="four agents, or eight"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seconds", type=float, default=1.0, help="for each measurement")
    parser.add_argument("--json", type=Path, help="also write all numbers to this file")
    options = parser.parse_args()
    device = torch.device(options.device)
    if device.type not in [one.type for one in available_devices()]:
        raise SystemExit(f"there is no device {options.device}")
    has_defect = ignores_bias(device)
    place = "virtual machine" if is_virtual_mac() else "physical machine"
    print(
        f"{processor()}, {place}, PyTorch {torch.__version__}, {options.device}, "
        f"{torch.get_num_threads()} threads"
    )
    if has_defect:
        print(f"{device} ignores the bias of nn.Linear: these are times of a wrong computation")

    bench = Bench(options.device, options.seconds)
    attention(bench)
    inference(bench)
    updates(bench)
    case = Case(SMALL, GENERATION)
    if options.profile == "pilot8":
        case = Case(SMALL8, GENERATION8, SCHEDULE8)
    generation(bench, "small", "A small generation, with updates", case.small)
    if case.schedule is not None:
        title = "All games of the schedule, cut off after 12 plies, without updates"
        generation(bench, "schedule", title, case.schedule)
    if options.full:
        title = "The first generation of the pilot, warm-up without updates"
        generation(bench, options.profile, title, case.generation)
    print(f"\npeak resident memory of the process: {resident() / 2**20:,.0f} MiB")
    if options.json:
        bench.summary["host"] = {
            "manifest": manifest(case.small, device),
            "processor": processor(),
            "has_bias_defect": has_defect,
            "peak_resident": resident(),
        }
        options.json.write_text(json.dumps(bench.summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
