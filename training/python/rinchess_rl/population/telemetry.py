"""Summaries of a generation as plain numbers. Nothing here keeps tensors or games."""

import resource
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from rinchess_rl.env import END_REASONS
from rinchess_rl.learning.learner import UpdateReport
from rinchess_rl.population.collect import Collection, Decisions
from rinchess_rl.population.policy import Exploration
from rinchess_rl.replay.episodes import Episode

QUANTILES = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)


def synchronizer(device: torch.device) -> Callable[[], None]:
    """Return what waits for a device, so that a time contains all of its work."""
    if device.type == "mps":
        return torch.mps.synchronize
    if device.type == "cuda":
        return torch.cuda.synchronize
    return lambda: None


def quantiles(values: ArrayLike) -> dict[str, float] | None:
    """Return the mean and some quantiles, or ``None`` without any value."""
    found = np.asarray(values, np.float64)
    if not found.size:
        return None
    numbers = np.quantile(found, QUANTILES).tolist()
    names = (f"p{round(100 * share)}" for share in QUANTILES)
    return {"mean": float(found.mean()), **dict(zip(names, numbers, strict=True))}


def describe_decisions(found: Decisions, exploration: Exploration) -> dict[str, Any]:
    """Describe what one agent chose from."""
    empty = np.zeros(0)
    entropy, distance, means = (
        np.concatenate(parts) if parts else empty
        for parts in (found.entropy, found.distance, found.means)
    )
    actions = np.concatenate(found.actions) if found.actions else np.zeros(0, np.int64)
    sides = np.concatenate(found.sides) if found.sides else np.zeros(0, np.int32)
    free = actions > 1  # With one legal action, every policy is uniform.
    share = entropy[free] / np.log(actions[free])
    return {
        "epsilon": exploration.epsilon,
        "temperature": exploration.temperature,
        "decisions": len(actions),
        "decisions_by_color": {"white": found.colors[0], "black": found.colors[1]},
        "forced_decisions": int((~free).sum()),
        "entropy": quantiles(entropy),
        "entropy_share_of_uniform": quantiles(share),
        "distance_from_uniform": quantiles(distance[free]),
        "is_uniform_by_design": exploration.epsilon == 1,
        "legal_q": quantiles(np.concatenate(found.legal)) if found.legal else None,
        "mean_value": {
            color: float(means[sides == side].mean()) if (sides == side).any() else None
            for side, color in enumerate(("white", "black"))
        },
    }


def describe_play(collection: Collection, episodes: Sequence[Episode]) -> dict[str, Any]:
    """Describe verified games. ``max-plies`` is a cutoff and never a draw."""
    endings = Counter(END_REASONS[episode.end.reason] for episode in episodes)
    mates = sorted((one.plies, str(one.id)) for one in episodes if one.is_mate)
    terminated = sum(episode.end.terminated for episode in episodes)
    return {
        "games": len(episodes),
        "games_of_pairs": dict(sorted(Counter("+".join(one.id.pair) for one in episodes).items())),
        "plies": sum(episode.plies for episode in episodes),
        "length": quantiles([episode.plies for episode in episodes]),
        "endings": dict(sorted(endings.items())),
        "truncated": sum(episode.end.truncated for episode in episodes),
        "decisive_share_of_terminated": len(mates) / terminated if terminated else None,
        "shortest_mate": {"plies": mates[0][0], "game": mates[0][1]} if mates else None,
        "positive_rewards": sum(episode.end.reward > 0 for episode in episodes),
        "evaluations": sum(collection.batches.values()),
        "evaluated_rows": sum(size * count for size, count in collection.batches.items()),
        "evaluated_rows_histogram": _histogram(collection.batches),
        "padded_actions": collection.padded_actions,
        "environment_steps": collection.environment_steps,
    }


def _histogram(batches: Mapping[int, int]) -> dict[str, int]:
    """Count evaluations by rows, in ranges that double."""
    found: Counter[int] = Counter()
    for size, count in batches.items():
        found[size.bit_length() - 1] += count
    return {f"{2**one}-{2 ** (one + 1) - 1}": found[one] for one in sorted(found)}


class UpdateLog:
    """The numbers of all updates of one learner in a generation."""

    def __init__(self, gradient_limit: float) -> None:
        self._limit = gradient_limit
        self._loss: list[float] = []
        self._norms: list[float] = []
        self._rates: list[float] = []
        self._targets: list[np.ndarray] = []
        self._clamped = 0
        self._live = 0

    def add(self, report: UpdateReport, live: int) -> None:
        """Count one update, in which ``live`` rows had a successor."""
        self._loss.append(report.loss)
        self._norms.append(report.gradient_norm)
        self._rates.append(report.learning_rate)
        self._targets.append(report.targets.cpu().numpy())
        self._clamped += report.clamped
        self._live += live

    def summary(self) -> dict[str, Any]:
        """Describe all updates. Without any, there is nothing to describe."""
        if not self._loss:
            return {"steps": 0}
        norms = np.array(self._norms)
        return {
            "steps": len(norms),
            "loss": quantiles(self._loss),
            "targets": quantiles(np.concatenate(self._targets)),
            "clamped_targets": self._clamped,
            "bootstrapped_targets": self._live,
            "gradient_norm": quantiles(norms),
            "clipped_share": float((norms > self._limit).mean()),
            "learning_rate": {"first": self._rates[0], "last": self._rates[-1]},
        }


def memory_report(device: torch.device) -> dict[str, int | None]:
    """Return the memory of the process and, apart from it, of the device, in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    found: dict[str, int | None] = {
        "process_peak_resident": peak if sys.platform == "darwin" else peak * 1024,
        "device_allocated": None,
        "device_reserved": None,
    }
    if device.type == "mps":
        found["device_allocated"] = torch.mps.current_allocated_memory()
        found["device_reserved"] = torch.mps.driver_allocated_memory()
    elif device.type == "cuda":
        found["device_allocated"] = torch.cuda.memory_allocated(device)
        found["device_reserved"] = torch.cuda.memory_reserved(device)
    return found
