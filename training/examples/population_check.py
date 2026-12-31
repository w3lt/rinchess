"""Run a few tiny generations of the real population, and compare devices for each network.

1. Four agents play twelve games of four plies in each generation, on the CPU. The first
   generation only collects, the second and the third one also pay for one update of each agent.
   All counts are known in advance. Then every agent goes through a file and back. With
   ``--profile smoke8``, eight instances play 56 games in each of four generations, which pay
   for 0, 1, 1, and 2 updates.
2. On every other device, the values, gradients, and updates of all three architectures are
   compared with the CPU, steps of the optimizer separately for equal gradients, and the
   weights of sparse attention with their definition in FP64. Then the same generations run
   there.

These networks have made at most four updates with eight rows each. They are thrown away, and
nothing here measures how well anybody plays.
"""

import argparse
import itertools
import json
import math
import platform
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import learner_check  # Also forbids moving operations to the CPU silently.
import model_check
import torch
from device_check import available_devices
from model_check import ignores_bias
from rinchess_rl.machine import is_virtual_mac
from rinchess_rl.model import ModelConfig, build_model, prepare, preset
from rinchess_rl.model.sparse import entmax15
from rinchess_rl.population import (
    PILOT_VARIANTS,
    Population,
    PopulationConfig,
    load_exported,
    manifest,
    save_exported,
    smoke8_config,
    smoke_config,
)
from rinchess_rl.population.probes import inspection_logits, probe_observation
from rinchess_rl.population.weights import fingerprint
from torch import Tensor

ARCHITECTURES: dict[str, ModelConfig] = {
    name: PILOT_VARIANTS[agent].configure(preset("tiny"))
    for name, agent in (("free", "alpha"), ("relational", "beta"), ("spatial", "gamma"))
}
"""``exploratory`` has the network of ``free``."""
WEIGHT_TOLERANCE = 2e-5
"""Allowed difference of a weight of sparse attention."""
BOUNDARY = 1e-3
"""How close to the threshold a square may be weighed on one device and not on the other. It is
``x - tau``, so the weight is at most the square of it."""
UPDATE_TOLERANCE = 1e-3
"""Allowed relative difference of the loss and of the norm of all gradients of an update."""


@dataclass(frozen=True)
class Profile:
    """A tiny run, and what must come out of it. The numbers are written out, not computed."""

    configure: Callable[..., PopulationConfig]
    games: int
    each: int
    """New insertions of each agent in each generation, all of them from games of four plies."""
    budget: tuple[tuple[int, int], ...]
    """Updates of each agent, and units of the carry, for each generation."""
    cooler_and_warmer: tuple[tuple[str, str], ...]
    """Pairs of a usual agent and an exploratory one."""


PROFILES = {
    "smoke": Profile(smoke_config, 12, 24, ((0, 0), (1, 0), (1, 0)), (("alpha", "delta"),)),
    "smoke8": Profile(
        smoke8_config,
        56,
        56,
        ((0, 0), (1, 128), (1, 256), (2, 64)),
        (("alpha1", "delta1"), ("alpha2", "delta2")),
    ),
}


def require(is_right: bool, message: str) -> None:
    """End the program if something is wrong."""
    if not is_right:
        raise SystemExit(f"WRONG: {message}")


def run_smoke(device: torch.device, seed: int, profile: Profile) -> dict[str, Any]:
    """Run all generations, check all counts, and return the reports."""
    config = profile.configure(seed=seed)
    agents = tuple(config.variants)
    population = Population(config, device)
    prints = [{name: fingerprint(population.learner(name).online) for name in agents}]
    require(len(set(prints[0].values())) == len(agents), "two agents begin with one network")
    reports = []
    for number, expected_budget in enumerate(profile.budget):
        report = population.run_generation()
        found = report.to_dict()
        reports.append(found)
        prints.append({name: fingerprint(population.learner(name).online) for name in agents})
        budget, seconds = found["budget"], found["seconds"]
        print(
            f"{device}: generation {number}: {found['games']['games']} games, "
            f"{found['games']['plies']} plies, {report.insertions} insertions, "
            f"{report.steps} updates of each agent, carry {budget['carry_out_rows_per_learner']} "
            f"rows, {seconds['all']:.1f} s"
        )
        plies = 4 * profile.games
        require(found["games"]["games"] == profile.games, "the number of games")
        require(found["games"]["plies"] == plies, "the number of plies")
        require(report.insertions == 2 * plies, "the number of insertions")
        pairs = {"+".join(pair): 2 for pair in itertools.combinations(agents, 2)}
        require(found["games"]["games_of_pairs"] == pairs, "the games of each pair")
        expected = dict.fromkeys(agents, profile.each * (number + 1))
        require(budget["cumulative_insertions"] == expected, "the insertions of the agents")
        require((report.steps, report.carry) == expected_budget, "the budget")
        for name in agents:
            has_changed = prints[-1][name] != prints[-2][name]
            require(
                has_changed == (report.steps > 0), f"{name} should have learned exactly if it paid"
            )
    policies = {name: reports[-1]["agents"][name]["policy"] for name in agents}
    for usual, warmer in profile.cooler_and_warmer:
        require(policies[usual]["epsilon"] < 1, "the schedule did not advance")
        require(
            policies[warmer]["temperature"] > policies[usual]["temperature"],
            "the exploratory agent must stay warmer",
        )
    for name in agents:
        learner = population.learner(name)
        places = {p.device.type for n in (learner.online, learner.target) for p in n.parameters()}
        require(places == {device.type}, f"the networks of {name} are on {places}")
    check_files(population)
    return {"configuration": config.digest(), "generations": reports}


def check_files(population: Population) -> None:
    """Write every agent to a file, read it, and compare its values bit for bit."""
    observation = probe_observation(8)
    with tempfile.TemporaryDirectory() as directory, torch.no_grad():
        for name, variant in population.config.variants.items():
            original, path = population.exported(name), Path(directory) / name
            save_exported(original, path)
            found = load_exported(path)
            inputs = found.agent.prepare(observation, perspective="actor")
            is_same = fingerprint(found.agent) == fingerprint(original.agent)
            # Several threads can round the same computation differently.
            distance = (found.agent(inputs) - original.agent(inputs)).abs().max().item()
            require(is_same and distance < 1e-5, f"the file of {name}")
            require(found.variant == variant, f"the variant of {name}")


def boundary_logits() -> Tensor:
    """Return real and constructed logits, some of them exactly at the edge of the support."""
    config = ARCHITECTURES["spatial"]
    network = build_model(config, seed=0)
    inputs = prepare(probe_observation(8), config, perspective="actor")
    real = torch.cat([one.flatten(0, 2) for one in inspection_logits(network, inputs)])
    edge = torch.full((5, 64), -50.0)
    edge[:, 0] = 0
    edge[:, 1] = torch.tensor([-2.0, -2.0 + 1e-6, -2.0 - 1e-6, -1.999, -2.001])
    return torch.cat([real, 10 * real, edge, torch.zeros(1, 64), torch.randn(64, 64)])


def compare_support(device: torch.device) -> dict[str, Any]:
    """Compare sparse weights on a device with those of the CPU in FP64."""
    torch.manual_seed(0)
    logits = boundary_logits()
    expected = entmax15(logits.double())
    on_device = entmax15(logits.to(device))
    found = on_device.cpu().double()
    differs = (found > 0) != (expected > 0)
    distance = torch.maximum(found, expected).sqrt()[differs]
    largest = (found - expected).abs().max().item()
    edge = distance.max().item() if len(distance) else 0.0
    return {
        "rows": len(logits),
        "largest_difference": largest,
        "different_support": int(differs.sum()),
        "farthest_from_the_boundary": edge,
        "is_accepted": on_device.device.type == device.type
        and largest <= WEIGHT_TOLERANCE
        and edge <= BOUNDARY,
    }


def compare_updates(device: torch.device, config: ModelConfig, is_separate: bool) -> float:
    """Return the largest relative difference of the loss and the norm of one whole update."""
    transitions = learner_check.example_transitions()
    results: list[tuple[float, float]] = []
    for place in (torch.device("cpu"), device):
        learner = learner_check.example_learner(place, is_separate and place == device, config)
        report = learner.update(transitions.encode(learner.online))  # type: ignore[arg-type]
        results.append((report.loss, report.gradient_norm))
    two, one = results  # The CPU comes first.
    return max(abs(one[place] / two[place] - 1) for place in (0, 1))


def check_architecture(device: torch.device, name: str, is_separate: bool) -> dict[str, Any]:
    """Compare one network on a device with the CPU: values, gradients, and updates."""
    config = ARCHITECTURES[name]
    paths = model_check.compare(config, device, is_separate)
    gradients = learner_check.compare_gradients(device, is_separate, config=config)
    update = compare_updates(device, config, is_separate)
    steps = learner_check.compare_steps(device, config)
    is_accepted = (
        all(path.is_accepted for path in paths.values())
        and gradients.is_accepted
        and steps.is_accepted
        and update <= UPDATE_TOLERANCE
    )
    label = f"{device}: {name}{', bias added separately' if is_separate else ''}"
    worst = max(path.worst for path in paths.values())
    print(f"{label}: legal values and gradients: {worst:.1%} of what is allowed")
    print(f"{label}: a real batch: {gradients}")
    print(f"{label}: a whole update: largest relative difference {update:.1e}")
    print(f"{label}: steps for equal gradients: {steps}")
    print(f"{label}: {'everything is right' if is_accepted else 'SOMETHING IS WRONG'}")
    return {
        "share_of_tolerance": worst if math.isfinite(worst) else None,
        "share_of_tolerance_of_a_batch": gradients.worst if gradients.is_accepted else None,
        "update": update if math.isfinite(update) else None,
        "steps": [steps.online, steps.target, steps.moments],
        "is_accepted": is_accepted,
    }


def check_device(device: torch.device, seed: int, profile: Profile) -> dict[str, Any]:
    """Compare a device with the CPU, and run the population there."""
    support = compare_support(device)
    print(
        f"{device}: sparse weights of {support['rows']} rows: largest difference "
        f"{support['largest_difference']:.1e}, {support['different_support']} squares at the "
        f"boundary{'' if support['is_accepted'] else ': WRONG'}"
    )
    found = {name: check_architecture(device, name, False) for name in ARCHITECTURES}
    is_right = support["is_accepted"] and all(one["is_accepted"] for one in found.values())
    summary: dict[str, Any] = {"support": support, "architectures": found}
    has_defect = ignores_bias(device)
    if has_defect:
        print(f"{device}: DEFECT: nn.Linear ignores its bias, see device_check.py")
        separate = {name: check_architecture(device, name, True) for name in ARCHITECTURES}
        summary["bias_added_separately"] = separate
        is_only = support["is_accepted"] and all(one["is_accepted"] for one in separate.values())
        print(f"{device}: {'nothing else is wrong' if is_only else 'MORE IS WRONG'}")
    summary["smoke"] = run_smoke(device, seed, profile)
    return summary | {
        "has_bias_defect": has_defect,
        "is_virtual": device.type == "mps" and is_virtual_mac(),
        "is_usable": is_right and not has_defect,
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    parser.add_argument("--cpu", action="store_true", help="do not check any other device")
    parser.add_argument(
        "--profile", choices=PROFILES, default="smoke", help="four agents, or eight instances"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write a summary to this file")
    options = parser.parse_args()
    if options.cpu and options.require not in (None, "cpu"):
        parser.error("--cpu checks no other device")
    devices = available_devices()
    kinds = [device.type for device in devices]
    host = f"{platform.platform()}{', virtual' if is_virtual_mac() else ''}"
    print(f"PyTorch {torch.__version__}, {host}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")

    cpu = torch.device("cpu")
    profile = PROFILES[options.profile]
    summary: dict[str, Any] = {"manifest": manifest(profile.configure(seed=options.seed), cpu)}
    support = compare_support(cpu)
    require(support["is_accepted"], f"the weights of sparse attention on the CPU: {support}")
    summary["cpu"] = {"support": support, "smoke": run_smoke(cpu, options.seed, profile)}
    summary["devices"] = dict.fromkeys(("mps", "cuda"))
    for device in devices:
        if device.type != "cpu" and not options.cpu:
            summary["devices"][device.type] = check_device(device, options.seed, profile)
    for kind, found in summary["devices"].items():
        if found is None:
            reason = "not tested because of --cpu" if kind in kinds else "untested, not available"
            print(f"{kind}: {reason}")
    if options.json:
        options.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not all(found["is_usable"] for found in summary["devices"].values() if found):
        raise SystemExit("a device does not agree with the CPU; do not train there")
    print("the population works on every device that was checked")


if __name__ == "__main__":
    main()
