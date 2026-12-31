"""A run whose every completed generation is on disk before the next one begins."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch

from rinchess_rl.checkpoint.bundle import Draft, file_infos, read_manifest
from rinchess_rl.checkpoint.control import Control, ControlError, Fixture
from rinchess_rl.checkpoint.environment import compare_environments, describe_environment
from rinchess_rl.checkpoint.evaluations import (
    ROUND,
    LimitError,
    Progress,
    ResultChecker,
    evaluate_pending,
    evaluation_bytes,
    fixtures_of,
    plan_of,
    require_exports,
    require_possible,
    require_round,
    round_document,
)
from rinchess_rl.checkpoint.exports import draft_export
from rinchess_rl.checkpoint.files import FileInfo
from rinchess_rl.checkpoint.randomness import (
    RandomState,
    UnsupportedError,
    capture_random,
    restore_random,
    undisturbed,
)
from rinchess_rl.checkpoint.records import Commit, Reference
from rinchess_rl.checkpoint.retention import RECOVERY, is_historical, is_milestone
from rinchess_rl.checkpoint.snapshot import (
    Snapshot,
    draft_snapshot,
    read_snapshot,
    snapshot_differences,
)
from rinchess_rl.checkpoint.store import Published, RunStore, new_id
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.runner import Population, require_learners
from rinchess_rl.population.state import Boundary, GenerationReport, games_per_generation
from rinchess_rl.population.variants import VARIANTS
from rinchess_rl.replay.storage import ROW_BYTES, game_bytes_at_most
from rinchess_rl.strict import StateError, record, versions

RUN_FORMAT = "rinchess-run"
RUN_VERSIONS = (1, 2)
"""See ``PopulationConfig.record_version``."""
EVALUATED_VERSION = 3
"""That of a run with an evaluation, so that earlier programs cannot go on without it."""

AGENT_BYTES = 1 << 18
"""The most that the files of one agent need besides its numbers, in a snapshot or an export."""
REPORT_BYTES = 1 << 16
"""The most that a report needs for each agent: once as an event, and once as a line for people."""

type Schedule = Callable[[int, str], Iterable[Fixture]]
"""Returns the work that a new boundary needs, from its completed count and its snapshot.

It may use global random numbers, because the run puts them back.
"""


def new_branch() -> str:
    """Return a name for one directory of a run."""
    return f"b{secrets.token_hex(6)}"


def identity_document(
    config: PopulationConfig,
    kind: str,
    *,
    receipt: dict[str, Any] | None = None,
    evaluation: RunEvaluation | None = None,
) -> dict[str, Any]:
    """Return the content of ``run.json``. Without an evaluation, it is as it always was."""
    extra = {} if evaluation is None else {"evaluation": evaluation.to_record()}
    return {
        **extra,
        "format": RUN_FORMAT,
        "version": config.record_version if evaluation is None else EVALUATED_VERSION,
        "run": config.run,
        "branch": new_branch(),
        "kind": kind,
        "configuration": config.to_record(),
        "configuration_sha256": config.identity(),
        "receipt": receipt,
    }


def check_identity(document: dict[str, Any]) -> PopulationConfig:
    """Return the configuration of a run. Raises ``StateError``."""
    label = "run.json"
    has_evaluation = type(document) is dict and "evaluation" in document
    record(
        document,
        label,
        **({"evaluation": dict} if has_evaluation else {}),
        **dict.fromkeys(("format", "run", "branch", "kind", "configuration_sha256"), str),
        version=int,
        configuration=dict,
        receipt=(dict, type(None)),
    )
    versions(document, label, format=RUN_FORMAT)
    if document["version"] not in (*RUN_VERSIONS, EVALUATED_VERSION):
        raise StateError(f"{label}: this program does not read version {document['version']}")
    config = PopulationConfig.from_record(document["configuration"])
    version = EVALUATED_VERSION if has_evaluation else config.record_version
    versions(document, label, version=version)
    if (config.run, config.identity()) != (document["run"], document["configuration_sha256"]):
        raise StateError("run.json contradicts itself")
    return config


def evaluation_of(document: dict[str, Any]) -> RunEvaluation | None:
    """Return the evaluation of a run, or ``None`` if it was created without one."""
    if "evaluation" not in document:
        return None
    return RunEvaluation.from_record(document["evaluation"])


def checked_draft(name: str, snapshot: Snapshot, parent: Commit | None) -> Draft:
    """Return a draft that is compared, after it was written, with what it was made from."""
    names = None
    if parent is not None:
        names = {"commit": parent.id, "snapshot": parent.snapshot.id}

    def check(directory: Path, reference: Reference) -> None:
        if wrong := snapshot_differences(read_snapshot(directory, reference), snapshot):
            raise StateError(f"the snapshot is not what was captured: {wrong[:4]}")

    return replace(draft_snapshot(name, snapshot, names), check=check)


@dataclass(frozen=True, slots=True)
class Completed:
    """A generation that is durable."""

    report: GenerationReport
    published: Published


class ManagedRun:
    """The only writer of a run, with its population in memory. Use it as a context manager.

    Anything that is not published is lost with this object, on purpose. After a failure, it
    refuses everything, and ``resume`` begins with what is on the disk.
    """

    def __init__(
        self,
        store: RunStore,
        population: Population,
        device: torch.device,
        environment: Callable[[], dict[str, Any]],
        schedule: Schedule | None,
        notes: Iterable[str] = (),
        *,
        workers: int | None = None,
    ) -> None:
        """Use ``create`` or ``resume`` instead."""
        self.store = store
        self.notes = tuple(notes)
        """What is different from the process that made the last snapshot, or what failed."""
        self._population = population
        self._device = device
        self._workers = workers
        self.evaluation = evaluation_of(store.identity)
        """What is evaluated and how far the run goes, or ``None``. It never changes."""
        if self.evaluation is not None:
            if schedule is not None:
                raise StateError("a run with an evaluation has its own schedule")
            require_possible(self.evaluation, population.config, device.type)
            schedule = self._evaluation_work
            self._checker = ResultChecker(store, population.config, self.evaluation)
            store._admit = self._admit
        self._environment = environment
        self._schedule = schedule
        self._first_environment = environment()
        self._randomness: RandomState | None = None
        """The global random numbers of the published boundary, with which the next one begins."""

    @classmethod
    def create(
        cls,
        directory: Path,
        config: PopulationConfig,
        device: torch.device | str = "cpu",
        *,
        workers: int | None = None,
        probes: bool = True,
        is_strict: bool = False,
        learners: int = 1,
        schedule: Schedule | None = None,
        evaluation: RunEvaluation | None = None,
        **options: Any,
    ) -> Self:
        """Begin a new run in an empty place, and publish it before anything is played.

        With an ``evaluation``, the initial agents are exported too, and later boundaries get
        the games that it defines. Only a new run can have one. ``learners`` is how many agents
        learn at the same time, which is no property of the run.
        """
        device = torch.device(device)
        _require_learners(learners, config)
        if evaluation is not None:
            require_possible(evaluation, config, device.type)
        if unknown := [n for n, one in config.variants.items() if one not in VARIANTS.values()]:
            raise StateError(f"{unknown} have variants that no export could name")

        def environment() -> dict[str, Any]:
            return describe_environment(
                device, workers, has_probes=probes, is_strict=is_strict, learners=learners
            )

        _require_profile(environment(), environment(), is_strict=is_strict)
        store = RunStore.create(
            directory, identity_document(config, "new", evaluation=evaluation), **options
        )
        try:
            population = Population(
                config, device, workers=workers, probes=probes, learners=learners
            )
            run = cls(store, population, device, environment, schedule, workers=workers)
            content = {"reason": "a new run"} | evaluated_content(evaluation)
            run._publish_boundary("new", content, Control())
        except BaseException:
            store.close()
            raise
        return run

    @classmethod
    def resume(
        cls,
        directory: Path,
        device: torch.device | str = "cpu",
        *,
        workers: int | None = None,
        probes: bool | None = None,
        learners: int = 1,
        schedule: Schedule | None = None,
        **options: Any,
    ) -> Self:
        """Go on with what ``HEAD`` names, or raise an exception and change no random numbers.

        Nothing older is ever chosen automatically. ``survey`` lists what else there is.
        """
        device = torch.device(device)
        store = RunStore.open(directory, **options)
        try:
            head = store.head
            config = check_identity(store.identity)
            _require_learners(learners, config)
            snapshot = read_snapshot(store.snapshot(head.snapshot), head.snapshot)
            _require_same_run(head, config, snapshot)
            saved = snapshot.environment
            is_strict = saved["is_strict"]
            has_probes = saved["has_probes"] if probes is None else probes

            def environment() -> dict[str, Any]:
                return describe_environment(
                    device, workers, has_probes=has_probes, is_strict=is_strict, learners=learners
                )

            notes = _require_profile(saved, environment(), is_strict=is_strict)
            population = Population.restored(
                snapshot.state, device, workers=workers, probes=has_probes, learners=learners
            )
            warnings = store.tidy()
            notes = [*notes, *warnings]
            run = cls(store, population, device, environment, schedule, notes, workers=workers)
            if run.evaluation is not None:
                needed = run.evaluation.definition.cadence.kept(run.completed)
                require_exports(store.directory, store.exported(), needed)
                with undisturbed(capture_random(device), device):
                    require_round(run._checker)
            run._randomness = snapshot.randomness
            restore_random(snapshot.randomness, device)  # Nothing may come after this.
        except BaseException:
            store.close()
            raise
        return run

    # Looking

    @property
    def config(self) -> PopulationConfig:
        """What the run does."""
        return self._population.config

    @property
    def boundary(self) -> Boundary:
        """The last boundary in memory, which is the published one unless something failed."""
        return self._population.boundary

    @property
    def population(self) -> Population:
        """The population, to look at. Whoever changes it ends the run."""
        return self._population

    @property
    def completed(self) -> int:
        """The number of published generations, which is also the number of the next one."""
        return self.store.head.completed

    @property
    def control(self) -> Control:
        """What is pending, and whether the run was stopped."""
        return self.store.head.control

    @property
    def is_complete(self) -> bool:
        """Whether the run has all of its generations and results. Nothing was stopped then."""
        evaluation = self.evaluation
        is_last = evaluation is not None and self.completed >= evaluation.limit
        return is_last and not self.control.pending

    # Going on

    def _evaluation_work(self, completed: int, snapshot: str) -> Iterable[Fixture]:
        assert self.evaluation is not None
        plan = plan_of(self.evaluation, self.config, completed)
        return fixtures_of(plan, self.evaluation.definition.name, snapshot)

    def _require_next(self) -> None:
        """Raise an exception if the next boundary could not be published.

        So a generation is not lost because an opponent for its evaluation is missing.
        """
        if self.evaluation is None:
            return
        if self.completed >= self.evaluation.limit:
            raise LimitError(
                f"the run is complete: it was created for {self.evaluation.limit} generations. "
                "A fork can have a higher limit"
            )
        anchors = self.evaluation.definition.cadence.anchors(self.completed + 1)
        require_exports(self.store.directory, self.store.exported(), anchors)

    def run_generation(self) -> Completed:
        """Play and learn once, and return after that is durable.

        Begins with the global random numbers of the last boundary, whatever happened since, as
        a new process would. So an evaluation in between has no influence on the training.
        Raises ``ControlError`` while work is pending or after a decision to stop.
        """
        self.store.require_writer()
        self.control.require_ready()
        self._require_next()
        if self.boundary.completed != self.completed:
            raise StateError("the population in memory is not the published one")
        assert self._randomness is not None
        restore_random(self._randomness, self._device)
        try:
            report = self._population.run_generation()
            name = f"{self.store.branch}/generation/{report.generation}"
            content = {"report": {"document": report.document}}
            published = self._publish_boundary("generation", content, self.control, name)
        except BaseException as error:
            # Also an interruption between both, when only the memory has the new generation.
            self._population.abandon(f"it was not published: {type(error).__name__}: {error}")
            raise
        return Completed(report, published)

    def _publish_boundary(
        self, kind: str, content: dict[str, Any], control: Control, event_id: str | None = None
    ) -> Published:
        environment = self._environment()
        strict = environment["is_strict"]
        _require_profile(self._first_environment, environment, is_strict=strict)
        state = self._population.capture()
        snapshot = Snapshot(state, capture_random(self._device), environment)
        completed = state.boundary.completed
        parent = self.store.head if self.store.history else None
        draft = checked_draft(new_id("s", completed), snapshot, parent)
        if self._schedule is not None and completed:
            with undisturbed(snapshot.randomness, self._device):
                work = tuple(self._schedule(completed, draft.id))
            if any(one.snapshot != draft.id for one in work):
                raise StateError("scheduled work must be about the new snapshot")
            control = control.scheduled(work)
        export = None
        if self._is_exported(completed):
            receipt = self.store.identity["receipt"] or {}
            export = draft_export(
                new_id("e", completed),
                self._population,
                draft.id,
                self.store.branch,
                state.ancestry,
                receipt.get("overrides", {}),
            )
        if self.evaluation is not None and completed and export is not None:
            work_of = (self.evaluation, self.config, completed, export.id, self.store.exported())
            if (document := round_document(*work_of)) is not None:
                content = {**content, ROUND: document}
        published = self.store._publish(
            kind=kind,
            event_id=event_id or f"{self.store.branch}/{kind}",
            content=content,
            control=control,
            completed=completed,
            snapshot=draft,
            export=export,
        )
        self._randomness = snapshot.randomness
        return published

    def _is_exported(self, completed: int) -> bool:
        if self.evaluation is not None:
            return self.evaluation.definition.cadence.is_exported(completed)
        return is_historical(completed)

    def evaluate(self, may_begin: Callable[[], bool] = lambda: True) -> Progress:
        """Play the pending games of the evaluation, and write the reports that are missing.

        Uses exports only. The global random numbers are those of the published boundary
        afterwards, also if this fails or is interrupted. ``may_begin`` is asked before each pair
        of games, and those that are played then are finished.
        """
        self.store.require_writer()
        if self.evaluation is None:
            raise ControlError("this run was created without an evaluation, and none can be added")
        environment = self._environment()
        names = ("device", "torch", "threads", "machine", "processor", "revision", "is_dirty")
        assert self._randomness is not None
        with undisturbed(self._randomness, self._device):
            return evaluate_pending(
                self._checker,
                self._device,
                workers=self._workers,
                may_begin=may_begin,
                environment={name: environment[name] for name in names},
            )

    def record_result(
        self, fixture: Fixture, content: Any, *, stop: str | None = None
    ) -> Published | None:
        """Publish a result, see ``RunStore.record_result``.

        A run with an evaluation only takes the document of a ``PairResult`` that is right.
        """
        return self.store.record_result(fixture, content, stop=stop)

    def _admit(self, fixture: Fixture, content: Any) -> None:
        # Reading exports makes networks, which takes random numbers.
        with undisturbed(capture_random(self._device), self._device):
            self._checker.check(fixture, content)

    # Space

    def projected_bytes(self, generations: int) -> int:
        """Return what more generations add to the directory at most, while the last is written.

        Assumes that nobody pins snapshots, reads the run all the time, or kills it. The estimate
        is much more than usual games need, because it assumes that each game is as long as the
        rules allow and that the memory retains as many different ones as it can.
        """
        counts = range(self.completed + 1, self.completed + generations + 1)
        # All of the latest ones exist until the next one is published.
        kept = {one for one in counts if is_milestone(one)} | set(counts[-RECOVERY - 1 :])
        agents = len(self.config.variants)
        exports = sum(map(self._is_exported, counts))
        exports *= self._network_bytes() + agents * AGENT_BYTES
        reports = generations * agents * REPORT_BYTES
        games = 0
        if self.evaluation is not None:
            due = [self.completed] if self.control.pending else []
            games = evaluation_bytes(self.evaluation, self.config, [*due, *counts])
        return sum(map(self._snapshot_at_most, kept)) + exports + reports + games

    def _network_bytes(self) -> int:
        return 4 * sum(
            one.numel()
            for name in self.config.variants
            for one in self._population.learner(name).online.state_dict().values()
        )

    def _snapshot_at_most(self, completed: int) -> int:
        """Return the largest size of the snapshot of a later boundary."""
        infos, config = self._sizes(), self.config
        learners = sum(one.bytes for one in infos if one.path.startswith("learner"))
        others = sum(one.bytes for one in infos) - learners
        games = games_per_generation(config) * (completed - self.completed)
        capacity = config.replay.recent_capacity + config.replay.historical_capacity
        # Both players insert each ply. The number of rows does not limit the size, because one
        # row keeps its complete game, and later generations have more of such games.
        rows = min(2 * games * config.rules.max_plies, len(config.variants) * capacity)
        memory = ROW_BYTES * rows
        memory += min(games, rows) * game_bytes_at_most(config.rules, config.starts)
        # Online, target, and two moments, with the documents that the first snapshot lacks.
        documents = len(config.variants) * AGENT_BYTES
        return max(learners, 4 * self._network_bytes() + documents) + others + memory + (1 << 20)

    def _sizes(self) -> list[FileInfo]:
        head = self.store.head.snapshot
        return file_infos(read_manifest(self.store.snapshot(head), head))

    def require_space(self, generations: int) -> int:
        """Raise ``NoSpaceError`` if so many generations may not fit. Returns the estimate."""
        needed = self.projected_bytes(generations)
        self.store.require_space(needed)
        return needed

    # Ending

    def close(self) -> None:
        """Let others use the run. Everything that was published stays."""
        self._population.abandon("its run was closed")
        self.store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()


def evaluated_content(evaluation: RunEvaluation | None) -> dict[str, Any]:
    """Return a part of the first event, so that a damaged ``run.json`` hides no evaluation."""
    return {} if evaluation is None else {"evaluation": evaluation.to_record()}


def _require_learners(learners: int, config: PopulationConfig) -> None:
    try:
        require_learners(learners, config)
    except ValueError as error:
        raise StateError(str(error)) from None


def _require_profile(
    saved: dict[str, Any], current: dict[str, Any], *, is_strict: bool
) -> list[str]:
    """Return what is different. Raises ``UnsupportedError`` if that forbids to go on."""
    problems, notes = compare_environments(saved, current, is_strict=is_strict)
    if problems:
        raise UnsupportedError(f"the run cannot go on in this process: {'; '.join(problems)}")
    return notes


def _require_same_run(head: Commit, config: PopulationConfig, snapshot: Snapshot) -> None:
    state = snapshot.state
    if state.config.to_record() != config.to_record():
        raise StateError(f"{head.snapshot.id} has another configuration than run.json")
    if state.boundary.completed != head.completed:
        raise StateError(f"{head.snapshot.id} does not have {head.completed} generations")
