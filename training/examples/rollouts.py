"""Play random episodes in 256 slots at once and report how they end.

Without ``--dataset``, all episodes start from the initial position. With it, the same
number of episodes starts from each source of the dataset.
"""

import argparse
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
from rinchess_rl import END_REASONS, SOURCES, Dataset, Start, VectorChessEnv


@dataclass
class Summary:
    """How a number of complete episodes ended."""

    episodes: int = 0
    transitions: int = 0
    reasons: Counter[str] = field(default_factory=Counter)
    rewards: Counter[int] = field(default_factory=Counter)
    seconds: float = 0.0

    @property
    def truncation(self) -> tuple[float, float, float]:
        """The share of truncated episodes with a 95% Wilson interval."""
        n, z = self.episodes, 1.96
        rate = self.reasons["max-plies"] / n
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        width = z / (1 + z * z / n) * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
        return rate, max(0.0, center - width), min(1.0, center + width)


def rollouts(
    env: VectorChessEnv, episodes: int, seed: int, dataset: Dataset | None, source: str
) -> Summary:
    """Play exactly ``episodes`` episodes to their end.

    All that are started are finished. Counting only the first to finish would favor
    short ones.
    """
    if dataset is not None:
        starts = dataset.sample(episodes, seed=seed, weights={source: 1.0})  # type: ignore[dict-item]
    summary = Summary(episodes=episodes)
    started = min(env.slots, episodes)
    slots = range(started)
    begin = time.perf_counter()
    if dataset is None:
        observation = env.reset(Start(), slots)
    else:
        observation = env.reset_from(dataset, starts[:started], slots)
    finished = 0
    while finished < episodes:
        result = env.step(env.random_actions(seed), observation.generation)
        observation = result.observation
        summary.transitions += int(result.stepped.sum())
        done = np.flatnonzero(result.done)
        if len(done) == 0:
            continue
        finished += len(done)
        summary.reasons.update(END_REASONS[int(code)] for code in result.reason[done])
        summary.rewards.update(int(reward) for reward in result.reward[done])
        # Slots without a new episode stay finished, so nothing moves in them.
        count = min(len(done), episodes - started)
        if count > 0 and dataset is None:
            observation = env.reset(Start(), done[:count])
        elif count > 0 and dataset is not None:
            observation = env.reset_from(dataset, starts[started : started + count], done[:count])
        started += count
    summary.seconds = time.perf_counter() - begin
    return summary


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="a directory made by rinchess-datagen")
    parser.add_argument("--slots", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=1024, help="for each source")
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--draw-policy", choices=("auto", "explicit"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")
    options = parser.parse_args()

    dataset = Dataset(options.dataset) if options.dataset else None
    env = VectorChessEnv(
        options.slots, draw_policy=options.draw_policy, max_plies=options.max_plies, history=8
    )
    summaries = {}
    for source in SOURCES if dataset else ("standard",):
        env.deactivate(range(env.slots))
        summaries[source] = rollouts(env, options.episodes, options.seed, dataset, source)
    if options.json:
        print(json.dumps({source: asdict(value) for source, value in summaries.items()}))
        return
    for source, summary in summaries.items():
        rate, low, high = summary.truncation
        print(
            f"{source}: {summary.episodes} episodes, {summary.transitions} transitions, "
            f"{summary.transitions / summary.seconds:,.0f} per second"
        )
        print(f"  truncated: {rate:.1%} [{low:.1%}, {high:.1%}]")
        for reason, count in summary.reasons.most_common():
            print(f"  {reason}: {count}")
    if dataset:
        print(
            "It is unknown whether the synthetic positions can occur in a game, so their rates\n"
            "describe the generator and not chess."
        )


if __name__ == "__main__":
    main()
