"""Everything that a population needs to go on after a completed generation.

``Population.capture`` returns a state and ``Population.restored`` continues from one. A state
is only valid at a boundary: there is none in a game, in an update, or between two learners.
``check_population`` compares its parts with each other. The budget, the serial numbers of the
games, and the report of the last generation all follow from the same few numbers, so a part
that was lost or exchanged contradicts the others.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rinchess_rl.learning.state import LearnerState
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.replay.identity import GameId, Pair, Source
from rinchess_rl.replay.starts import requested_sources
from rinchess_rl.replay.state import MemoryState, Origin, check_state
from rinchess_rl.strict import StateError


@dataclass(frozen=True, slots=True)
class GenerationReport:
    """What a completed generation did. It never changes."""

    generation: int
    is_eligible: bool
    """Whether every agent had enough insertions to learn."""
    insertions: int
    """New insertions of all agents together."""
    steps: int
    """Updates of each learner."""
    carry: int
    """What is left for the next generation, in units of ``Budget.units_per_row``."""
    document: str
    """All numbers as JSON."""

    def to_dict(self) -> dict[str, Any]:
        """Return a new copy of all numbers."""
        found: dict[str, Any] = json.loads(self.document)
        return found


@dataclass(frozen=True, slots=True)
class Boundary:
    """The state between two generations, apart from memories and networks."""

    generation: int | None = None
    """The last completed one."""
    carry: int = 0
    updates: int = 0
    """Successful updates of each learner."""
    first_eligible: int | None = None
    eligible_insertions: int = 0
    """Insertions of all agents in generations that paid for updates."""
    mateless: int = 0
    """Completed generations since the last one with a mate."""
    first_mate: str | None = None
    """The shortest mate of the first generation with any, by the name of its game."""
    report: GenerationReport | None = None

    @property
    def completed(self) -> int:
        """The number of completed generations, which is also the number of the next one."""
        return 0 if self.generation is None else self.generation + 1


@dataclass(frozen=True, slots=True)
class Ancestor:
    """A run that played some generations before this run was split off from it."""

    run: str
    configuration: str
    """``PopulationConfig.digest`` of that run, as its reports contain it."""
    until: int
    """The first generation that it did not play for this run."""


@dataclass(frozen=True, slots=True, eq=False)
class PopulationState:
    """Independent copies on the CPU, except for games and rows, which never change."""

    config: PopulationConfig
    boundary: Boundary
    memory: MemoryState
    learners: Mapping[str, LearnerState]
    networks: Mapping[str, Mapping[str, Any]]
    """The classes and configurations of both networks of each agent, as plain data."""
    ancestry: tuple[Ancestor, ...] = ()
    """Whose reports and mates the earlier generations are, from the oldest run on."""

    def owner(self, generation: int) -> tuple[str, str]:
        """Return the run that played a generation, and the digest of its configuration."""
        for ancestor in self.ancestry:
            if generation < ancestor.until:
                return ancestor.run, ancestor.configuration
        return self.config.run, self.config.digest()


def games_per_generation(config: PopulationConfig) -> int:
    """Return how many games all pairs play together."""
    return 2 * len(config.pairs) * config.starts_per_pair


def origin_of(config: PopulationConfig) -> Origin:
    """Return what the memory of a run has to agree with."""
    return Origin(config.run, tuple(config.variants), config.rules, config.seed, config.replay)


def _require(is_right: bool, message: str) -> None:
    if not is_right:
        raise StateError(message)


def check_population(state: PopulationState) -> None:
    """Raise ``StateError`` if a state is impossible. Plays no games and needs no networks."""
    config, boundary, memory = state.config, state.boundary, state.memory
    agents = set(config.variants)
    _require(state.learners.keys() == state.networks.keys() == agents, "another set of agents")
    untils = [one.until for one in state.ancestry]
    are_possible = untils == sorted(untils) and all(0 <= n <= boundary.completed for n in untils)
    _require(are_possible, "the ancestors do not fit the completed generations")
    names = [one.run for one in state.ancestry]
    _require(len({*names, config.run}) == len(names) + 1, "a run is its own ancestor")
    _require(
        memory.generation == boundary.generation,
        f"the memory is after generation {memory.generation}, not {boundary.generation}",
    )
    check_state(memory, origin_of(config))
    _check_serials(state)
    for name, learner in state.learners.items():
        _require(
            learner.updates == boundary.updates,
            f"{name} has {learner.updates} updates, not {boundary.updates}",
        )
        drawn = sum(memory.drawn[name].values())
        _require(
            drawn == boundary.updates * config.batch_size,
            f"{name} drew {drawn} rows for {boundary.updates} updates",
        )
    _check_budget(state)
    _check_mates(state)
    _check_report(state)


def _check_serials(state: PopulationState) -> None:
    """Games are numbered in the order of their names, and each generation has equally many.

    In a tournament, the quotas of a pair change. So what was requested is compared with the
    generation of each game, and not with that of the boundary.
    """
    config = state.config
    count, completed = games_per_generation(config), state.boundary.completed
    _require(
        state.memory.serial == count * completed,
        f"{state.memory.serial} games in {completed} generations of {count}",
    )
    places = {pair: place for place, pair in enumerate(config.pairs)}
    legs = 2 * config.starts_per_pair
    requested: dict[tuple[int, Pair], tuple[Source, ...]] = {}
    for serial, episode in state.memory.games().items():
        name = episode.id
        place = places[name.pair] * legs + 2 * name.start + name.leg
        _require(
            2 * name.start < legs and serial == name.generation * count + place,
            f"{name} cannot have the serial number {serial}",
        )
        if config.tournament is None:
            continue
        key = name.generation, name.pair
        if key not in requested:
            quotas = config.quotas(name.pair, name.generation)
            requested[key] = requested_sources(config.seed, name.pair, name.generation, quotas)
        _require(
            episode.start.requested == requested[key][name.start],
            f"{name} was requested as {episode.start.requested.value}, which is not its quota",
        )


def _check_budget(state: PopulationState) -> None:
    config, boundary = state.config, state.boundary
    budget, totals = config.budget, [one.insertions for one in state.memory.members.values()]
    _require(
        0 <= boundary.carry < budget.units_per_step,
        f"the carry {boundary.carry} is not in [0, {budget.units_per_step})",
    )
    spent = boundary.updates * budget.units_per_step + boundary.carry
    _require(
        boundary.updates >= 0
        and spent == budget.replay_ratio.numerator * boundary.eligible_insertions,
        f"{boundary.updates} updates and the carry {boundary.carry} do not fit "
        f"{boundary.eligible_insertions} eligible insertions",
    )
    first, report = boundary.first_eligible, boundary.report
    is_eligible = boundary.generation is not None and min(totals) >= config.warmup
    _require((first is not None) == is_eligible, "the first eligible generation does not fit")
    if first is None or report is None:
        _require(boundary.eligible_insertions == 0, "insertions of the warm-up were counted")
        return
    _require(0 <= first < boundary.completed, f"generation {first} is not completed")
    # The first eligible generation counts, but nothing before it.
    is_first = first == boundary.generation
    before = boundary.eligible_insertions - report.insertions
    _require(before == 0 if is_first else before > 0, "the eligible insertions do not fit")
    is_whole = boundary.eligible_insertions == sum(totals)
    _require(
        is_whole if first == 0 else boundary.eligible_insertions < sum(totals),
        "the eligible insertions do not fit all insertions",
    )


def parse_game(name: str) -> GameId:
    """Read the text of a ``GameId``. Raises ``StateError``."""
    parts = name.rsplit("/", 4)
    if len(parts) == 5 and parts[2].count("+") == 1:
        run, generation, pair, start, leg = parts
        numbers = (generation, start, leg)
        if all(one.isascii() and one.isdecimal() for one in numbers) and leg in ("0", "1"):
            first, second = pair.split("+")
            return GameId(run, int(generation), (first, second), int(start), int(leg))
    raise StateError(f"{name!r} is no name of a game"[:200])


def _check_mates(state: PopulationState) -> None:
    boundary = state.boundary
    completed, mateless = boundary.completed, boundary.mateless
    if boundary.first_mate is None:
        _require(mateless == completed, f"{mateless} of {completed} generations without a mate")
        earliest = completed
    else:
        game = parse_game(boundary.first_mate)
        earliest = game.generation
        _require(earliest < completed, f"{game} was not played yet")
        _require(game.run == state.owner(earliest)[0], f"{game} belongs to another run")
        _require(0 <= mateless < completed - earliest, "the last mate is before the first one")
    for episode in state.memory.games().values():
        if episode.is_mate:
            generation = episode.start.generation
            is_known = earliest <= generation <= completed - 1 - mateless
            _require(is_known, f"the mate in {episode.id} was not counted")


def _check_report(state: PopulationState) -> None:
    boundary, report = state.boundary, state.boundary.report
    if report is None or boundary.generation is None:
        _require(report is None and boundary == Boundary(), "this is no new population")
        return
    run, digest = state.owner(boundary.generation)
    totals = {name: one.insertions for name, one in state.memory.members.items()}
    try:
        found = report.to_dict()
        budget = found["budget"]
        shown = {
            "run": found["run"],
            "configuration": found["configuration"],
            "label": found["label"],
            "generations": [found["generation"], report.generation],
            "steps": [budget["completed_steps_per_learner"], report.steps],
            "carry": [budget["carry_out"], report.carry],
            "insertions": [budget["all_new_insertions"], report.insertions],
            "eligible": [budget["is_eligible"], report.is_eligible],
            "first": budget["first_eligible_generation"],
            "totals": budget["cumulative_insertions"],
            "updates": {name: one["updates_after"] for name, one in found["agents"].items()},
            "mateless": found["generations_without_mate"],
            "first mate": found["first_mate_of_the_run"],
        }
        carry_in = budget["carry_in"]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise StateError(f"the last report is damaged: {error!r}") from None
    expected = {
        "run": run,
        "configuration": digest,
        "label": state.config.label,
        "generations": [boundary.generation] * 2,
        "steps": [report.steps] * 2,
        "carry": [boundary.carry] * 2,
        "insertions": [report.insertions] * 2,
        "eligible": [boundary.first_eligible is not None] * 2,
        "first": boundary.first_eligible,
        "totals": totals,
        "updates": dict.fromkeys(totals, boundary.updates),
        "mateless": boundary.mateless,
        "first mate": boundary.first_mate,
    }
    if wrong := [name for name in expected if shown[name] != expected[name]]:
        raise StateError(f"the last report contradicts the state: {wrong}")
    paid = (0, carry_in)
    if report.is_eligible:
        paid = state.config.budget.spend(carry_in, report.insertions)
    _require(paid == (report.steps, report.carry), "the last report does not add up")
