"""The document of a generation: all of its numbers, for people and logs.

Nothing here decides anything. ``runner`` first completes a generation and then describes it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rinchess_rl.population.collect import Collection
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.parallel import Learned
from rinchess_rl.population.state import Boundary
from rinchess_rl.population.telemetry import (
    describe_decisions,
    describe_instance,
    describe_tournament,
)
from rinchess_rl.replay.episodes import Episode, PlannedGame, PlannedStart
from rinchess_rl.replay.identity import GameId
from rinchess_rl.replay.memory import AgentStats


@dataclass(frozen=True, slots=True, eq=False)
class Learning:
    """What all learners did in a generation."""

    logs: Mapping[str, Mapping[str, Any]]
    """See ``UpdateLog`` and ``describe_samples``."""
    seconds: Mapping[str, Mapping[str, float]]
    """The time of each learner by phases. Those of several processes overlap."""
    together: Learned | None = None
    """What other processes reported, if they made the updates."""


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class Generation:
    """A generation in which everything has happened."""

    config: PopulationConfig
    before: Boundary
    after: Boundary
    """The new boundary, still without its report."""
    is_eligible: bool
    """Whether every agent had enough insertions to learn."""
    starts: Sequence[PlannedStart]
    planned: Any
    """See ``describe_starts``."""
    games: Mapping[GameId, PlannedGame]
    collection: Collection
    episodes: Sequence[Episode]
    play: Mapping[str, Any]
    """See ``describe_play``."""
    new: Mapping[str, int]
    """The insertions of each agent in this generation."""
    totals: Mapping[str, int]
    """All of its insertions until now."""
    memories: Mapping[str, AgentStats]
    learning: Learning
    probes: Any


def describe_generation(
    found: Generation, seconds: Mapping[str, float], memory: Mapping[str, int | None]
) -> dict[str, Any]:
    """Return all numbers of a generation. ``seconds`` are those of its phases, and of ``all``."""
    config, after, play = found.config, found.after, found.play
    collecting = sum(seconds[name] for name in ("inference", "sampling", "environment"))
    is_warning = after.mateless >= config.mateless_limit
    document: dict[str, Any] = {
        "run": config.run,
        "label": config.label,
        "configuration": config.digest(),
        "generation": after.generation,
        "starts": found.planned,
        "games": play,
        "agents": {name: _describe_agent(found, name) for name in config.variants},
        "budget": _describe_budget(found),
        "probes": found.probes,
        "generations_without_mate": after.mateless,
        "first_mate_of_the_run": after.first_mate,
        "warnings": [f"no mate in {after.mateless} generations in a row"] if is_warning else [],
        "seconds": dict(seconds),
        "plies_per_second_of_collection": play["plies"] / collecting,
        "memory": memory,
    }
    together = found.learning.together
    if together is not None:  # These times overlap. The real ones are above.
        document["learners"] = {
            "count": len(together.processes),
            "agents": {name: together.results[name].seconds for name in config.variants},
            "processes": together.processes,
        }
    if config.tournament is not None:  # Reports of four agents stay as they always were.
        document["tournament"] = describe_tournament(
            config, config.tournament, _number(found), found.starts
        )
    return document


def _number(found: Generation) -> int:
    return found.before.completed


def _describe_agent(found: Generation, name: str) -> dict[str, Any]:
    config, before, after = found.config, found.before, found.after
    variant, layout = config.variants[name], config.tournament
    rows = (after.updates - before.updates) * config.budget.batch_size
    agent = {
        "variant": variant.name,
        "updates_before": before.updates,
        "updates_after": after.updates,
        "appearances": {
            "white": sum(game.white == name for game in found.games),
            "black": sum(game.black == name for game in found.games),
        },
        "policy": describe_decisions(
            found.collection.decisions[name], variant.schedule.at(before.updates)
        ),
        "insertions": found.new[name],
        "memory": found.memories[name],
        "learning": found.learning.logs[name],
        "samples_per_insertion": rows / found.new[name],
    }
    if layout is None:
        return agent
    return {
        **agent,
        **describe_instance(name, layout, _number(found), found.starts, found.episodes),
        "seconds": {
            "inference": found.collection.seconds[name],
            **found.learning.seconds[name],
        },
    }


def _describe_budget(found: Generation) -> dict[str, Any]:
    budget, before, after = found.config.budget, found.before, found.after
    steps = after.updates - before.updates
    return {
        "is_eligible": found.is_eligible,
        "first_eligible_generation": after.first_eligible,
        "warmup": found.config.warmup,
        "cumulative_insertions": found.totals,
        "new_insertions": found.new,
        "all_new_insertions": sum(found.new.values()),
        "replay_ratio": budget.replay_ratio,
        "batch_size": budget.batch_size,
        "carry_in": before.carry,
        "carry_out": after.carry,
        "carry_units_per_row": budget.units_per_row,
        "carry_out_rows_per_learner": budget.rows(after.carry),
        "scheduled_steps_per_learner": steps,
        "completed_steps_per_learner": steps,
    }
