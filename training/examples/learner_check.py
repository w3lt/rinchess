"""Show that the learner learns an exact game, and that a device updates like the CPU.

1. A small network learns tic-tac-toe with the pilot values and is judged by the exact
   solution. Then it is thrown away.
2. The preset ``tiny`` performs one update on a mate and a cutoff.
3. On every device, the gradients of a batch of 64 real transitions are compared with the
   CPU. Steps of the optimizer are compared on their own, for identical gradients: the first
   steps of AdamW are almost ``rate * sign(gradient)``, so rounding of a gradient close to 0
   can turn a whole step around although nothing is wrong.

Nothing here measures how well a network plays chess.
"""

import argparse
import math
from dataclasses import dataclass
from typing import Any

import model_check  # Also forbids moving operations to the CPU silently.
import numpy as np
import torch
from device_check import available_devices
from model_check import Difference, difference, ignores_bias, separate_biases
from rinchess_rl import END_REASONS, Start, VectorChessEnv
from rinchess_rl.learning import (
    Agent,
    ChessTransitions,
    Learner,
    LearnerConfig,
    mean_by_color,
    record_step,
)
from rinchess_rl.model import ModelConfig, ModelInputs, build_model, preset
from torch import Tensor
from toy_games import train_tic_tac_toe

CONFIG = preset("tiny")
KNIGHTS = "g1f3 g8f6 f3g1 f6g8"
STEPS = 3

CHANGE_TOLERANCE = 5e-3
"""Allowed difference of the change of a parameter, relative to the largest change in its
tensor. The changes are small, so rounding of the parameters themselves is a part of it."""
MOMENT_TOLERANCE = 1e-5
"""The same for the moments of AdamW."""


def example_transitions(slots: int = 64) -> ChessTransitions:
    """Return a mate, a claimed draw, cutoffs, and ordinary moves of random games.

    With less than three slots, there are only moves of random games, so that some game always
    goes on and successors are evaluated.
    """
    env = VectorChessEnv(slots, draw_policy="explicit", max_plies=40, history=8)
    observation = env.reset()
    for step in range(39):
        result = env.step(env.random_actions(0), observation.generation)
        observation = result.observation
        done = np.flatnonzero(result.done)
        if step == 20:
            done = np.union1d(done, np.arange(2, slots, 2))  # Not cut off with the others.
        if len(done):
            observation = env.reset(slots=done)
    has_ends = slots > 2
    if has_ends:
        starts = [Start(moves="f2f3 e7e5 g2g4"), Start(moves=f"{KNIGHTS} {KNIGHTS}")]
        observation = env.reset(starts, [0, 1])
    actions = env.random_actions(0)
    if has_ends:
        actions[0] = env.action_names(0).index("d8h4")
        actions[1] = env.action_names(1).index("claim:threefold-repetition")
    result = env.step(actions, observation.generation)
    return record_step(observation, actions, result, perspective=env.perspective)


def example_learner(
    device: torch.device, is_separate: bool = False, config: ModelConfig = CONFIG, **changes: Any
) -> Learner[ModelInputs]:
    """Return a learner whose networks differ and have biases that are not zero."""
    agent = Agent(model_check.example_model(config)).to(device)
    if is_separate:
        separate_biases(agent)
    learner: Learner[ModelInputs] = Learner(agent, LearnerConfig(**changes))
    with torch.no_grad():
        for parameter in learner.target.parameters():
            parameter.mul_(0.9)
    return learner


def gradients(learner: Learner[ModelInputs]) -> dict[str, Tensor]:
    """Return copies of all gradients on the CPU."""
    found = {}
    for name, parameter in learner.online.named_parameters():
        assert parameter.grad is not None, name
        found[name] = parameter.grad.detach().cpu().clone()
    return found


def compare_gradients(
    device: torch.device,
    is_separate: bool = False,
    transitions: ChessTransitions | None = None,
    config: ModelConfig = CONFIG,
) -> Difference:
    """Compare loss, predictions, targets, and all gradients of one batch with the CPU."""
    transitions = transitions or example_transitions()
    results = []
    for place in (torch.device("cpu"), device):
        # The CPU is the reference and always computes the original layers.
        learner = example_learner(place, is_separate and place == device, config)
        assert isinstance(learner.online, Agent)
        found = learner.compute_gradients(transitions.encode(learner.online))
        values = [torch.tensor([found.loss]), found.predictions.cpu(), found.targets.cpu()]
        results.append((torch.cat(values), gradients(learner)))
    (expected_values, expected), (values_there, there) = results
    values_error = difference(values_there, expected_values)
    others = [difference(there[name], expected[name]) for name in expected]
    return Difference(
        values=values_error[0],
        gradients=max(absolute for absolute, _ in others),
        worst=max(share for _, share in [values_error, *others]),
    )


@dataclass(frozen=True)
class StepDifference:
    """The largest differences after some steps, see ``relative_error``."""

    online: float
    target: float
    moments: float

    @property
    def is_accepted(self) -> bool:
        """Whether everything is within the tolerances."""
        changes = max(self.online, self.target)
        return changes <= CHANGE_TOLERANCE and self.moments <= MOMENT_TOLERANCE

    def __str__(self) -> str:
        return (
            f"largest relative difference: changes of the online network {self.online:.1e}, "
            f"of the target network {self.target:.1e}, moments {self.moments:.1e}"
        )


def relative_error(found: Tensor, expected: Tensor) -> float:
    """Return the largest difference relative to the largest expected number."""
    if not (torch.isfinite(found).all() and torch.isfinite(expected).all()):
        return math.inf
    largest = expected.abs().max().item()
    distance = (found - expected).abs().max().item()
    return distance / largest if largest else (math.inf if distance else 0.0)


def step_results(
    device: torch.device,
    injected: list[dict[str, Tensor]],
    config: ModelConfig = CONFIG,
    **changes: Any,
) -> list[dict[str, Tensor]]:
    """Return what steps with these gradients change, and the moments afterwards."""
    learner = example_learner(device, config=config, **changes)

    def state() -> list[dict[str, Tensor]]:
        networks = (learner.online, learner.target)
        return [
            {name: p.detach().cpu().clone() for name, p in network.named_parameters()}
            for network in networks
        ]

    before = state()
    for one in injected:
        learner.apply_gradients(one)
    changed = [
        {name: new[name] - old[name] for name in new}
        for new, old in zip(state(), before, strict=True)
    ]
    moments = {
        f"{name}.{moment}": learner.optimizer.state[parameter][moment].cpu()
        for name, parameter in learner.online.named_parameters()
        for moment in ("exp_avg", "exp_avg_sq")
    }
    return [*changed, moments]


def compare_steps(
    device: torch.device, config: ModelConfig = CONFIG, **changes: Any
) -> StepDifference:
    """Give the CPU and a device the same gradients and compare the steps.

    ``changes`` alter the configuration on the device, to test the comparison itself.
    """
    cpu = torch.device("cpu")
    source = example_learner(cpu, config=config)
    transitions = example_transitions()
    assert isinstance(source.online, Agent)
    batch = transitions.encode(source.online)
    injected = []
    for _ in range(STEPS):
        source.compute_gradients(batch)
        injected.append(gradients(source))
        source.apply_gradients()
    found = step_results(device, injected, config, **changes)
    pairs = zip(found, step_results(cpu, injected, config), strict=True)
    errors = [max(relative_error(one[name], two[name]) for name in two) for one, two in pairs]
    return StepDifference(*errors)


def show_tic_tac_toe(updates: int) -> None:
    """Report how well small networks learn an exact game."""
    print(
        f"tic-tac-toe, {updates} updates of 64 uniformly drawn moves, all optimal moves accepted:"
    )
    for seed in range(3):
        old, new = train_tic_tac_toe(seed, 0), train_tic_tac_toe(seed, updates)
        print(
            f"  seed {seed}: optimal moves {old.agreement:.1%} -> {new.agreement:.1%}, "
            f"mean error of values {old.error:.2f} -> {new.error:.2f}"
        )


def show_chess() -> None:
    """Report one update of ``tiny`` on a mate and a cutoff, both on the last allowed ply."""
    env = VectorChessEnv(2, draw_policy="explicit", max_plies=1, history=8)
    before = env.reset([Start(moves="f2f3 e7e5 g2g4"), Start()])
    names = ("d8h4", "e2e4")
    actions = np.array([env.action_names(slot).index(name) for slot, name in enumerate(names)])
    result = env.step(actions, before.generation)
    transitions = record_step(before, actions, result, perspective=env.perspective)
    agent = Agent(build_model(CONFIG, seed=0))
    learner: Learner[ModelInputs] = Learner(agent)
    report = learner.update(transitions.encode(agent))
    print(f"chess, preset tiny, input policy {agent.policy.to_dict()}:")
    for row, name in enumerate(names):
        print(
            f"  {name}: {END_REASONS[int(transitions.reason[row])]}, "
            f"value {report.predictions[row]:+.3f}, target {report.targets[row]:+.3f}"
        )
    means = mean_by_color(report.state_values, transitions.side)
    print(
        f"  update {report.update}: loss {report.loss:.4f}, rate {report.learning_rate:.1e}, "
        f"norm of gradients before clipping {report.gradient_norm:.3f}"
    )
    print(f"  mean V: White {means.white:+.3f}, Black {means.black:+.3f} (one position each)")


def check_device(device: torch.device) -> bool:
    """Compare a device with the CPU and return whether it can be used."""
    found, steps = compare_gradients(device), compare_steps(device)
    print(f"{device}: gradients: {found}{'' if found.is_accepted else ': WRONG'}")
    print(f"{device}: steps for equal gradients: {steps}{'' if steps.is_accepted else ': WRONG'}")
    has_defect = ignores_bias(device)
    if has_defect:
        print(f"{device}: DEFECT: nn.Linear ignores its bias, see device_check.py")
        separate = compare_gradients(device, is_separate=True)
        verdict = "nothing else is wrong" if separate.is_accepted else "MORE IS WRONG"
        print(f"{device}: gradients, bias added separately: {separate}: {verdict}")
    return found.is_accepted and steps.is_accepted and not has_defect


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    parser.add_argument("--updates", type=int, default=6000, help="for tic-tac-toe")
    options = parser.parse_args()
    devices = available_devices()
    kinds = [device.type for device in devices]
    print(f"PyTorch {torch.__version__}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    show_tic_tac_toe(options.updates)
    show_chess()
    is_usable = [check_device(device) for device in devices]
    for kind in {"mps", "cuda"} - set(kinds):
        print(f"{kind}: untested, not available")
    if not all(is_usable):
        raise SystemExit("a device does not agree with the CPU; do not train there")


if __name__ == "__main__":
    main()
