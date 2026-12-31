"""Agents that learn by playing each other, one complete generation at a time.

    freeze and plan -> collect -> verify -> commit -> learn -> publish

A generation is published as a whole or not at all. Replay memories and learners change in
place while it runs, and nothing here can take that back. So whatever goes wrong between the
first and the last step, also an interruption, ends the run: the state is unknown, the networks
are marked, and only the report of the last completed generation remains.
"""

import copy
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Self

import torch

from rinchess_rl.learning.agent import Agent
from rinchess_rl.learning.learner import Learner
from rinchess_rl.learning.state import state_hash
from rinchess_rl.model.inputs import ModelInputs
from rinchess_rl.model.network import build_model
from rinchess_rl.model.validity import Mark, mark_invalid
from rinchess_rl.population.collect import (
    Clock,
    Collection,
    NetworkActor,
    collect,
    expected_games,
    require_complete,
    require_schedule,
)
from rinchess_rl.population.config import PopulationConfig, to_json
from rinchess_rl.population.document import Generation, Learning, describe_generation
from rinchess_rl.population.parallel import Rows, Task, Ticket, learn_together
from rinchess_rl.population.probes import architecture_report, greedy_agreement
from rinchess_rl.population.state import (
    Ancestor,
    Boundary,
    GenerationReport,
    PopulationState,
    check_population,
)
from rinchess_rl.population.storage import ExportedAgent
from rinchess_rl.population.telemetry import (
    UpdateLog,
    describe_play,
    describe_samples,
    memory_report,
    synchronizer,
)
from rinchess_rl.population.weights import fingerprint, require_separate
from rinchess_rl.precision import require_full_precision, use_full_precision
from rinchess_rl.replay.episodes import PlannedGame, PlannedStart
from rinchess_rl.replay.identity import GameId
from rinchess_rl.replay.memory import ReplayMemory
from rinchess_rl.replay.report import DrawLog, DrawReport, describe_starts
from rinchess_rl.replay.starts import Planner, pair_games
from rinchess_rl.strict import StateError

LEARNING_PHASES = ("replay to ready inputs", "learning")
"""The phases that belong to a single learner."""


class PopulationInvalidError(RuntimeError):
    """A generation was not completed. The run cannot go on, and nothing can be exported."""


@dataclass(frozen=True, slots=True)
class _State:
    """Everything that is published at once, by one assignment."""

    boundary: Boundary
    replay: Mapping[str, Any]
    """Counters and random numbers of all memories, see ``ReplayMemory.state``."""
    problem: str | None = None
    """Why nothing can go on, or ``None`` at a completed boundary."""


class Population:
    """All agents, their learners, and their memories. Use it from one thread."""

    def __init__(
        self,
        config: PopulationConfig,
        device: torch.device | str = "cpu",
        *,
        workers: int | None = None,
        probes: bool = True,
        learners: int = 1,
    ) -> None:
        """Create new networks. ``workers`` and ``probes`` never influence training.

        With several ``learners``, so many agents learn at the same time, each in a process of its
        own. Where a device repeats every bit, that changes no result either.
        """
        self._at_once = require_learners(learners, config)
        self._config = config
        self.device = torch.device(device)
        if self.device.type == "cuda":
            use_full_precision()
        self._workers = workers
        self._probes = probes
        self._memory = ReplayMemory(
            config.run,
            tuple(config.variants),
            config.rules,
            seed=config.seed,
            config=config.replay,
            workers=workers,
        )
        self._planner = Planner(config.run, config.rules, seed=config.seed, config=config.starts)
        seeds, models = config.initial_seeds(), config.models()
        self._agents = {
            name: Agent(build_model(models[name], seed=seeds[name])).to(self.device)
            for name in config.variants
        }
        self._learners: dict[str, Learner[ModelInputs]] = {
            name: Learner(agent, config.learner) for name, agent in self._agents.items()
        }
        self._modules = [
            module
            for learner in self._learners.values()
            for network in (learner.online, learner.target)
            for module in network.modules()
        ]
        self._digest = self._current_digest()
        self._ancestry: tuple[Ancestor, ...] = ()
        self.update_times: dict[str, list[float]] = {}
        """The milliseconds of each update of the last generation, if other processes made them."""
        self._state = _State(Boundary(), self._memory.state())
        require_separate(self._learners)

    @classmethod
    def restored(
        cls,
        state: PopulationState,
        device: torch.device | str = "cpu",
        *,
        workers: int | None = None,
        probes: bool = True,
        learners: int = 1,
    ) -> Self:
        """Continue from the result of ``capture``, on any device.

        All parts are new objects, made by the usual constructors, and then get their numbers.
        Global random numbers are neither used nor changed. Raises ``StateError`` if a part is
        damaged or contradicts another one.
        """
        check_population(state)
        population = cls(state.config, device, workers=workers, probes=probes, learners=learners)
        if population._describe_networks() != state.networks:
            raise StateError("the networks have other classes or configurations")
        population._memory.restore(state.memory)
        for name, learner in population._learners.items():
            try:
                learner.restore(state.learners[name])
            except StateError as error:
                raise StateError(f"the learner {name}: {error}") from None
        population._require_reported_memory(state.boundary)
        population._ancestry = state.ancestry
        population._state = _State(state.boundary, population._memory.state())
        population._require_unchanged(state.boundary)
        return population

    @property
    def config(self) -> PopulationConfig:
        """All choices. They cannot change."""
        return self._config

    @property
    def boundary(self) -> Boundary:
        """The last completed generation. It stays readable whatever happens later."""
        return self._state.boundary

    @property
    def problem(self) -> str | None:
        """Why the run cannot go on, or ``None``."""
        return self._state.problem

    @property
    def memory(self) -> ReplayMemory:
        """The memories of all agents. Raises ``PopulationInvalidError`` during a generation.

        Whoever draws from them breaks the run, which is noticed in the next generation.
        """
        self._require_boundary()
        return self._memory

    def learner(self, name: str) -> Learner[ModelInputs]:
        """Return a learner. Raises ``PopulationInvalidError`` during a generation.

        Whoever updates it breaks the run, which is noticed in the next generation.
        """
        self._require_boundary()
        return self._learners[name]

    def exported(self, name: str) -> ExportedAgent:
        """Return an independent copy of an agent on the CPU, for ``save_exported``."""
        boundary = self._require_boundary()
        self._require_equal_updates(boundary.updates)
        agent = copy.deepcopy(self._agents[name]).cpu().eval().requires_grad_(False)
        variant = self._config.variants[name]
        return ExportedAgent(name, variant, agent, boundary.generation, boundary.updates)

    def capture(self) -> PopulationState:
        """Return everything that later generations depend on, apart from global random numbers.

        Raises ``PopulationInvalidError`` during a generation and after a failure, and
        ``RuntimeError`` or ``StateError`` if a part was used or changed since the last one.
        Changes nothing.
        """
        boundary = self._require_boundary()
        synchronizer(self.device)()
        self._require_unchanged(boundary)
        state = PopulationState(
            config=self._config,
            boundary=boundary,
            memory=self._memory.capture(),
            learners={name: learner.capture() for name, learner in self._learners.items()},
            networks=self._describe_networks(),
            ancestry=self._ancestry,
        )
        check_population(state)
        return state

    def abandon(self, reason: str) -> None:
        """End the run, for example because its last generation could not be written.

        Every later use raises ``PopulationInvalidError``, as after a failed generation.
        """
        self._invalidate(reason)

    def run_generation(self, *, order: Sequence[str] | None = None) -> GenerationReport:
        """Play, commit, and learn, and return the report of the completed generation.

        ``order`` is that of the learners and changes no result apart from times. If anything
        fails or is interrupted, the error is raised, and every later use of this object raises
        ``PopulationInvalidError``.
        """
        before = self._require_boundary()
        order = tuple(self._learners if order is None else order)
        if sorted(order) != sorted(self._learners):
            raise ValueError(f"the order must contain every learner once, not {order}")
        try:
            self._state = _State(before, self._state.replay, "a generation is running")
            after = self._generate(before, order)
            assert after.report is not None
            replay = self._memory.state()
            self._state = _State(after, replay)  # Everything at once, and only now.
        except BaseException as error:
            # An interruption right after the last assignment finds a completed generation.
            if self._state.boundary is before:
                self._invalidate(f"a generation was not completed: {type(error).__name__}: {error}")
            raise
        return after.report

    def _require_boundary(self) -> Boundary:
        if self._state.problem is not None:
            raise PopulationInvalidError(f"this run cannot be used: {self._state.problem}")
        return self._state.boundary

    def _invalidate(self, reason: str) -> None:
        self._state = _State(self._state.boundary, self._state.replay, reason)
        mark_invalid(self._modules, Mark(reason))

    def _current_digest(self) -> str:
        """Describe what the parts really use, because some of them could be exchanged."""
        parts = {
            "config": self._config.to_dict(),
            "memory": [getattr(self._memory, key) for key in ("run", "seed", "rules", "config")],
            "planner": [getattr(self._planner, key) for key in ("run", "seed", "rules", "config")],
            "learners": {name: one.config for name, one in self._learners.items()},
            "networks": {name: one.network.config.to_dict() for name, one in self._agents.items()},
            "policies": {name: one.policy.to_dict() for name, one in self._agents.items()},
        }
        return hashlib.sha256(to_json(parts).encode()).hexdigest()

    def _describe_networks(self) -> dict[str, dict[str, Any]]:
        """Return what both networks of each agent are, as plain data."""
        found = {}
        for name, learner in self._learners.items():
            parts: dict[str, Any] = {}
            for kind, network in (("online", learner.online), ("target", learner.target)):
                assert isinstance(network, Agent)
                parts[kind] = {
                    "agent": type(network).__name__,
                    "network": type(network.network).__name__,
                    "configuration": network.network.config.to_dict(),
                    "policy": network.policy.to_dict(),
                }
            found[name] = parts
        return found

    def _require_reported_memory(self, boundary: Boundary) -> None:
        """Compare all counts of the memories with those of the last report."""
        if boundary.report is None:
            return
        reported = boundary.report.to_dict()["agents"]
        for name, stats in json.loads(to_json(self._memory.stats().agents)).items():
            if reported[name].get("memory") != stats:
                raise StateError(f"the memory of {name} has other counts than its last report")

    def _require_equal_updates(self, expected: int) -> None:
        counts = {name: learner.updates for name, learner in self._learners.items()}
        if set(counts.values()) != {expected}:
            raise RuntimeError(f"every learner should have {expected} updates: {counts}")

    def _require_unchanged(self, boundary: Boundary) -> None:
        """Raise ``RuntimeError`` if anybody used a part since the last generation."""
        if self._current_digest() != self._digest:
            raise RuntimeError("the configuration of a part was changed during the run")
        if self._memory.state() != self._state.replay:
            raise RuntimeError("a memory was used between two generations")
        self._require_equal_updates(boundary.updates)
        require_separate(self._learners)

    def _generate(self, before: Boundary, order: Sequence[str]) -> Boundary:
        require_full_precision(self.device)
        begin = time.perf_counter()
        clock = Clock(synchronizer(self.device))
        generation = before.completed
        self._require_unchanged(before)

        with clock.phase("planning"):
            starts, planned = self._plan(generation)
            expected = expected_games(pair_games(starts))
            require_schedule(
                self._config, generation, [(name, game.start) for name, game in expected.items()]
            )
        collection = self._collect(expected, before.updates, clock)
        with clock.phase("verification and commit"):
            require_complete(expected, collection.episodes)
            require_schedule(
                self._config, generation, [(one.id, one.start) for one in collection.episodes]
            )
            episodes = sorted(collection.episodes, key=lambda episode: episode.id)
            new = self._commit(generation, collection)
        play = describe_play(collection, episodes)

        totals = {name: self._memory.tiers(name).insertions for name in self._learners}
        is_eligible = min(totals.values()) >= self._config.warmup
        insertions = sum(new.values())
        steps, carry = 0, before.carry
        if is_eligible:
            steps, carry = self._config.budget.spend(before.carry, insertions)
        learning = self._learn_all(generation, order, steps, clock)
        self._require_equal_updates(before.updates + steps)
        with clock.phase("probes"):
            probes = self._probe() if self._probes else None

        after = _next_boundary(before, insertions, is_eligible, steps, carry, play["shortest_mate"])
        found = Generation(
            config=self._config,
            before=before,
            after=after,
            is_eligible=is_eligible,
            starts=starts,
            planned=planned,
            games=expected,
            collection=collection,
            episodes=episodes,
            play=play,
            new=new,
            totals=totals,
            memories=self._memory.stats().agents,
            learning=learning,
            probes=probes,
        )
        seconds = {**clock.seconds, "all": time.perf_counter() - begin}
        document = to_json(describe_generation(found, seconds, memory_report(self.device)))
        report = GenerationReport(generation, is_eligible, insertions, steps, carry, document)
        return replace(after, report=report)

    def _plan(self, generation: int) -> tuple[list[PlannedStart], Any]:
        """Plan all pairs from the same view."""
        view = self._memory.freeze(generation)
        try:
            starts = [
                start
                for pair in self._config.pairs
                for start in self._planner.plan(
                    pair, generation, view, quotas=self._config.quotas(pair, generation)
                )
            ]
            planned = describe_starts(starts, view)
        finally:
            view.release()
        return starts, planned

    def _collect(
        self, expected: Mapping[GameId, PlannedGame], updates: int, clock: Clock
    ) -> Collection:
        """Play with copies of the online networks, and check that nothing has learned."""
        with clock.phase("snapshots"):
            live = self._fingerprints()
            snapshots = {
                name: copy.deepcopy(agent).eval().requires_grad_(False)
                for name, agent in self._agents.items()
            }
            frozen = {name: fingerprint(agent) for name, agent in snapshots.items()}
            if any(frozen[name] != live[name][0] for name in frozen):
                raise RuntimeError("a snapshot differs from its learner")
        variants = self._config.variants
        found = collect(
            list(expected.values()),
            {
                name: NetworkActor(agent, self._config.rules.perspective)
                for name, agent in snapshots.items()
            },
            {name: variant.schedule.at(updates) for name, variant in variants.items()},
            self._config.rules,
            seed=self._config.seed,
            slots=self._config.slots,
            inference_batch=self._config.inference_batch,
            workers=self._workers,
            clock=clock,
        )
        with clock.phase("snapshots"):
            if frozen != {name: fingerprint(agent) for name, agent in snapshots.items()}:
                raise RuntimeError("a snapshot was changed while it played")
            if live != self._fingerprints():
                raise RuntimeError("a learner was changed while its snapshot played")
        return found

    def _fingerprints(self) -> dict[str, tuple[str, str]]:
        return {
            name: (fingerprint(learner.online), fingerprint(learner.target))
            for name, learner in self._learners.items()
        }

    def _commit(self, generation: int, collection: Collection) -> dict[str, int]:
        """Add the verified games, and return the new insertions of each agent."""
        old = {name: self._memory.tiers(name).insertions for name in self._learners}
        expected = dict.fromkeys(self._learners, 0)
        for episode in collection.episodes:
            for name in episode.id.pair:
                expected[name] += episode.plies
        report = self._memory.commit(generation, collection.episodes)
        new = {name: self._memory.tiers(name).insertions - old[name] for name in self._learners}
        if new != expected or sum(new.values()) != 2 * report.plies:
            raise RuntimeError(f"the memories have {new} new rows instead of {expected}")
        chosen = sum(sum(one.colors.values()) for one in collection.decisions.values())
        if chosen != report.plies:
            raise RuntimeError(f"the agents chose {chosen} actions in {report.plies} plies")
        return new

    def _learn_all(
        self, generation: int, order: Sequence[str], steps: int, clock: Clock
    ) -> Learning:
        """Perform the updates of all learners, one after the other or several at once."""
        self.update_times = {}
        if self._at_once > 1 and steps:
            return self._learn_together(generation, order, steps, clock)
        logs, seconds = {}, {}
        for name in order:
            earlier = dict(clock.seconds)
            logs[name] = self._learn(name, steps, clock)
            seconds[name] = {
                phase: clock.seconds.get(phase, 0.0) - earlier.get(phase, 0.0)
                for phase in LEARNING_PHASES
            }
        return Learning(logs, seconds)

    def _learn(self, name: str, steps: int, clock: Clock) -> dict[str, Any]:
        """Perform updates of one learner with rows of its own memory."""
        learner, agent = self._learners[name], self._agents[name]
        log, samples = UpdateLog(learner.config.gradient_limit), DrawLog()
        for _ in range(steps):
            with clock.phase("replay to ready inputs"):
                draws = self._memory.draw(name, self._config.batch_size)
                try:
                    transitions = self._memory.materialize(draws)
                    samples.add(draws)
                finally:
                    draws.release()
                batch = transitions.encode(agent)
            with clock.phase("learning"):
                report = learner.update(batch)
                log.add(report, live=int((~transitions.terminated).sum()))
        return log.summary() | describe_samples(samples.report())

    def _learn_together(
        self, generation: int, order: Sequence[str], steps: int, clock: Clock
    ) -> Learning:
        """Do what ``_learn`` does for all learners, several at the same time."""
        with clock.phase("replay to ready inputs"):
            drawn = {name: self._draw_all(name, steps) for name in order}
        with clock.phase("learning"):
            models, tasks = self._config.models(), []
            for name in order:
                state = self._learners[name].capture()
                start = state_hash(state)
                ticket = Ticket(self._config.run, generation, name, state.updates, steps, start)
                batches, _ = drawn[name]
                tasks.append(Task(ticket, models[name], self._config.learner, batches, state))
            learned = learn_together(tasks, self._at_once, self.device)
            # All results are here. Until now, no learner has changed.
            for name in order:
                self._learners[name].advance(learned.results[name].state, steps)
        logs, seconds = {}, {}
        for name, one in learned.results.items():
            logs[name] = one.summary | describe_samples(drawn[name][1])
            seconds[name] = {phase: one.seconds[phase] for phase in LEARNING_PHASES}
            self.update_times[name] = one.update_ms
        return Learning(logs, seconds, learned)

    def _draw_all(self, name: str, steps: int) -> tuple[list[Rows], DrawReport]:
        """Draw the rows of all updates of one learner, and count them."""
        batches: list[Rows] = []
        samples = DrawLog()
        for _ in range(steps):
            draws = self._memory.draw(name, self._config.batch_size)
            batches.append(draws.rows)
            samples.add(draws)
            draws.release()
        return batches, samples.report()

    def _probe(self) -> dict[str, Any]:
        base = self._config.model
        return {
            "architecture": {
                name: architecture_report(agent, base) for name, agent in self._agents.items()
            },
            "greedy": self._compare_choices(),
        }

    def _compare_choices(self) -> dict[str, Any]:
        """Compare agents that began with equal networks but have different schedules."""
        layout = self._config.tournament
        if layout is None:
            return greedy_agreement(self._agents, ("alpha", "delta"))
        places = {(one.family, one.replica): name for name, one in layout.roster.items()}
        pairs = [
            (places["alpha", replica], places["delta", replica])
            for replica in sorted({one.replica for one in layout.roster.values()})
        ]
        return {"+".join(pair): greedy_agreement(self._agents, pair) for pair in pairs}


def require_learners(learners: int, config: PopulationConfig) -> int:
    """Return how many agents learn at the same time. Raises ``ValueError`` for impossible ones."""
    count = len(config.variants)
    if type(learners) is not int or not 1 <= learners <= count:
        raise ValueError(f"1 to {count} agents can learn at the same time, not {learners!r}")
    return learners


def _next_boundary(
    before: Boundary,
    insertions: int,
    is_eligible: bool,
    steps: int,
    carry: int,
    mate: Mapping[str, Any] | None,
) -> Boundary:
    """Return the boundary after a generation, still without its report."""
    first_mate = before.first_mate
    if first_mate is None and mate:
        first_mate = mate["game"]
    first = before.first_eligible
    if first is None and is_eligible:
        first = before.completed
    return Boundary(
        generation=before.completed,
        carry=carry,
        updates=before.updates + steps,
        first_eligible=first,
        eligible_insertions=before.eligible_insertions + insertions * is_eligible,
        mateless=0 if mate else before.mateless + 1,
        first_mate=first_mate,
    )
