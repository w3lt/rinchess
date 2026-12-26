"""Measure one update of the learner, in parts and as a whole.

Prints a Markdown table with medians in milliseconds and the quartiles in brackets. The
device is synchronized before and after each measurement. The batch consists of real
transitions of random games. Nothing about playing or storing games is measured.
"""

import argparse
import sys
from pathlib import Path

import torch
from bench import resident, show, table
from model_bench import measure
from rinchess_rl.learning import Agent, Learner
from rinchess_rl.model import ModelInputs, build_model, preset

sys.path.append(str(Path(__file__).parent.parent / "examples"))

from learner_check import example_transitions

PARTS = ("batch to device", "targets, loss, gradients", "clip, AdamW, target network", "all")


def positive(text: str) -> int:
    """Read the size of a batch."""
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer, not {text!r}")
    return int(text)


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=positive, default=64)
    parser.add_argument("--seconds", type=float, default=5, help="for each part")
    options = parser.parse_args()

    transitions = example_transitions(options.batch)
    agent = Agent(build_model(preset("tiny"), seed=0)).to(options.device)
    learner: Learner[ModelInputs] = Learner(agent)
    batch = transitions.encode(agent)
    learner.compute_gradients(batch)
    gradients = {n: p.grad.clone() for n, p in agent.named_parameters() if p.grad is not None}
    functions = (
        lambda: transitions.encode(agent),
        lambda: learner.compute_gradients(batch),
        lambda: learner.apply_gradients(gradients),
        lambda: learner.update(transitions.encode(agent)),
    )
    rows = [
        [part, str(options.batch), show(measure(function, options.device, options.seconds))]
        for part, function in zip(PARTS, functions, strict=True)
    ]
    table(f"One update, tiny, {options.device}", ["part", "B", "ms"], rows)
    print(
        f"\nPyTorch {torch.__version__}, {torch.get_num_threads()} threads, peak resident "
        f"memory {resident() / 2**20:,.0f} MiB"
    )


if __name__ == "__main__":
    main()
