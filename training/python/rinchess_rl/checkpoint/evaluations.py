"""The evaluation of a stored run: what is due, playing it, and reports that can be made again.

    boundary with pending pairs -> one commit for each finished pair -> files for people

Contestants always come from published exports and never from the population in memory, so a
round needs nothing but the directory. ``EVALUATION.md`` defines the protocol.
"""

import hashlib
import io
import os
import secrets
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rinchess_rl.checkpoint.bundle import check_bundle, read_bundle
from rinchess_rl.checkpoint.control import ControlError, Fixture
from rinchess_rl.checkpoint.files import names_in, read_file, sync_directory, write_new
from rinchess_rl.checkpoint.records import Commit, Reference
from rinchess_rl.checkpoint.store import RunStore, StoredResult
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.evaluation.play import Effort, Games, play_pairs
from rinchess_rl.evaluation.report import (
    REPORT_VERSION,
    ReportSource,
    Round,
    build_report,
    report_names,
)
from rinchess_rl.evaluation.results import PairResult, Side, check_games
from rinchess_rl.evaluation.schedule import Contestant, Pairing, plan_round
from rinchess_rl.evaluation.score import SIGNAL_ROUNDS
from rinchess_rl.learning.agent import Agent
from rinchess_rl.population.collect import Actor, Clock, NetworkActor
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.population.runner import fingerprint
from rinchess_rl.population.storage import ExportedAgent, import_state
from rinchess_rl.population.telemetry import synchronizer
from rinchess_rl.strict import NUMBER, StateError, dumps, loads

REPORTS = "reports"
MANIFEST = "manifest.json"
ROUND = "round"
"""The part of a generation's event that says which games its boundary needs."""

PLY_BYTES = 30
"""The most that a ply needs in the event, the table, and the PGN of its game."""
GAME_BYTES = 3_000
"""The most that a game needs apart from its plies."""
PENDING_BYTES = 160
"""The most that a commit needs for each pair that remains."""
RESULT_BYTES = 4_000
"""The most that the commit of a pair and its event need apart from the games."""
REPORT_BYTES = 1 << 19
"""The most that the tables of a report need."""
REPORT_LIMIT = 1 << 28
"""The largest file of a report that is read."""


class LimitError(ControlError):
    """The run is complete: it has as many generations as it was created for."""


# What a boundary needs


def require_possible(evaluation: RunEvaluation, config: PopulationConfig, device: str) -> None:
    """Raise ``StateError`` unless a run with this configuration can be evaluated."""
    definition = evaluation.definition
    if config.tournament is None:
        raise StateError(
            "only runs of eight instances can be evaluated; those of four agents stay as they are"
        )
    if config.rules.draw_policy != "auto":
        raise StateError(
            "a run in which claims are actions cannot be evaluated: the protocol needs automatic "
            "claims, and its agents have never played with them"
        )
    if definition.rules.history != config.rules.history:
        raise StateError("the evaluation shows another number of positions than the training")
    if definition.device != device:
        raise StateError(f"the evaluation is defined for {definition.device}, not for {device}")


def fixtures_of(plan: Sequence[Pairing], definition: str, snapshot: str) -> dict[Fixture, Pairing]:
    """Return the work of a round by its durable names."""
    return {Fixture(snapshot, definition, one.name): one for one in plan}


def plan_of(
    evaluation: RunEvaluation, config: PopulationConfig, completed: int
) -> tuple[Pairing, ...]:
    """Return the games of a boundary. Nothing else decides about them."""
    return plan_round(completed, tuple(config.variants), evaluation.definition)


def round_document(
    evaluation: RunEvaluation,
    config: PopulationConfig,
    completed: int,
    current: str,
    exported: Mapping[int, Reference],
) -> dict[str, Any] | None:
    """Return what is published together with the pending work, or ``None`` without any."""
    plan = plan_of(evaluation, config, completed)
    if not plan:
        return None
    anchors = evaluation.definition.cadence.anchors(completed)
    return {
        "definition": evaluation.definition.name,
        "completed": completed,
        "export": current,
        "anchors": [
            {"completed": one, "export": _known(exported, one).to_record()} for one in anchors
        ],
        "pairs": len(plan),
        "plan_sha256": hashlib.sha256(dumps([one.name for one in plan])).hexdigest(),
    }


def _known(exported: Mapping[int, Reference], completed: int) -> Reference:
    if completed not in exported:
        raise StateError(
            f"the export of all agents at C = {completed} is missing from this directory. It "
            "cannot be made again, and no other one may replace it. Recover from a copy of the "
            "run that has it" + (f", or to a boundary before {completed}" if completed else "")
        )
    return exported[completed]


def require_exports(
    directory: Path, exported: Mapping[int, Reference], needed: Iterable[int]
) -> None:
    """Check the files of some exports. Raises ``StateError`` that names the boundary."""
    for completed in needed:
        reference = _known(exported, completed)
        try:
            check_bundle(directory / "exports" / reference.id, reference)
        except StateError as error:
            raise StateError(
                f"the export {reference.id} of C = {completed} is needed for the evaluation and "
                f"cannot be used: {error}"
            ) from None


# Contestants


def load_contestants(
    store: RunStore, config: PopulationConfig, completed: int
) -> dict[Contestant, tuple[ExportedAgent, Side]]:
    """Return all agents of one boundary on the CPU, after everything about them was checked."""
    reference = _known(store.exported(), completed)
    label = f"the export {reference.id} of C = {completed}"
    try:
        manifest, files = read_bundle(store.export(reference), reference)
        about = loads(files["set.json"], "set.json")
        expected = {
            "completed": completed,
            "generation": completed - 1 if completed else None,
            "run": manifest["run"],
        }
        if wrong := [name for name, value in expected.items() if about.get(name) != value]:
            raise StateError(f"it is another set: {wrong}")
        if manifest["completed"] != completed or about["agents"].keys() != config.variants.keys():
            raise StateError("it has other agents")
        models, found = config.models(), {}
        for name in config.variants:
            state = torch.load(
                io.BytesIO(files[f"{name}.pt"]), map_location="cpu", weights_only=True
            )
            one = import_state(state)
            about_it = (one.name, one.generation, one.updates, one.variant.to_dict())
            if about_it != (name, expected["generation"], about["updates"], about["agents"][name]):
                raise StateError(f"{name}.pt contains {one.name} after {one.updates} updates")
            if one.agent.network.config != models[name]:
                raise StateError(f"{name} has another network than its run")
            side = Side(
                agent=name,
                completed=completed,
                run=manifest["run"],
                export=reference.id,
                export_sha256=reference.sha256,
                weights_sha256=fingerprint(one.agent),
                variant=one.variant.name,
                updates=one.updates,
            )
            found[Contestant(name, completed)] = (one, side)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        raise StateError(f"{label} cannot be used: {error}") from None
    return found


def frozen_actor(agent: Agent, device: torch.device, perspective: str) -> NetworkActor:
    """Return an agent that can only be asked for values."""
    return NetworkActor(agent.to(device).eval().requires_grad_(False), perspective)


# Results


def read_result(
    fixture: Fixture, content: Any, config: PopulationConfig, evaluation: RunEvaluation
) -> PairResult:
    """Return a result after everything was checked that needs no export.

    That is its form, what it is about, and both games by the rules. Raises ``StateError``.
    """
    result = PairResult.from_document(content)
    found = (result.pairing.name, result.snapshot, result.definition, result.configuration)
    names = (fixture.fixture, fixture.snapshot, evaluation.definition.name, config.identity())
    if found != names or fixture.definition != evaluation.definition.name:
        raise StateError(f"the result of {fixture.fixture} is about something else")
    check_games([result], evaluation.definition, workers=1)
    return result


@dataclass(slots=True)
class ResultChecker:
    """Decides whether a result is the one of a fixture. ``record_result`` asks it every time.

    It cannot know whether the networks would really choose these moves, because that would need
    all games to be played again on the same device and in the same batches.
    """

    store: RunStore
    config: PopulationConfig
    evaluation: RunEvaluation
    sides: dict[Contestant, Side] = field(default_factory=dict)
    """Contestants whose exports were read already."""

    def check(self, fixture: Fixture, content: Any) -> PairResult:
        """Return a result, or raise ``StateError`` if anything about it is wrong."""
        result = read_result(fixture, content, self.config, self.evaluation)
        for who, side in zip(result.pairing.contestants, result.sides, strict=True):
            if who not in self.sides:
                found = load_contestants(self.store, self.config, who.completed)
                self.sides |= {one: own for one, (_, own) in found.items()}
            if (expected := self.sides[who]) != side:
                if (side.export, side.export_sha256) != (expected.export, expected.export_sha256):
                    raise StateError(f"{fixture.fixture} was played by agents of another export")
                raise StateError(f"{fixture.fixture} was not played by the exported {who}")
        return result


# Playing


@dataclass(slots=True)
class Progress:
    """What one call has done."""

    played: int = 0
    """Pairs that were published."""
    pending: int = 0
    """Pairs that remain."""
    efforts: list[Effort] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    reports: list[Path] = field(default_factory=list)
    """Directories that were written now."""
    warnings: list[str] = field(default_factory=list)


def evaluate_pending(
    checker: ResultChecker,
    device: torch.device,
    *,
    workers: int | None = None,
    may_begin: Callable[[], bool] = lambda: True,
    environment: Mapping[str, Any] | None = None,
) -> Progress:
    """Play what is pending, publish each pair at once, and write the reports that are missing.

    ``may_begin`` is asked before each pair, so somebody can stop in between without losing one.
    An error leaves everything pending that was not published, and nobody has lost because of it.
    """
    store, config, evaluation = checker.store, checker.config, checker.evaluation
    store.require_writer()
    definition, progress = evaluation.definition, Progress()
    require_possible(evaluation, config, device.type)
    head, clock = store.head, Clock(synchronizer(device))
    pending = head.control.pending
    if pending:
        plan = fixtures_of(
            plan_of(evaluation, config, head.completed), definition.name, head.snapshot.id
        )
        _require_plan(plan, pending, store.results(), has_gap=_has_gap(store, head.completed))
        waiting = set(pending)
        remaining = [pairing for fixture, pairing in plan.items() if fixture in waiting]
        fixtures = {pairing: fixture for fixture, pairing in plan.items()}
        with clock.phase("loading"):
            now = _Side.load(store, config, head.completed, device, definition.rules.perspective)
            checker.sides |= now.sides
        last = time.perf_counter()

        def publish(sides: Mapping[Contestant, Side]) -> Callable[[Pairing, Games], None]:
            def finished(pairing: Pairing, games: Games) -> None:
                nonlocal last
                one, two = pairing.contestants
                result = PairResult(
                    pairing,
                    definition.name,
                    config.identity(),
                    head.snapshot.id,
                    (sides[one], sides[two]),
                    games,
                )
                seconds, last = time.perf_counter() - last, time.perf_counter()
                store.record_result(
                    fixtures[pairing],
                    result.to_document(),
                    telemetry={"seconds": seconds, "environment": dict(environment or {})},
                )
                progress.played += 1

            return finished

        waves: dict[int, list[Pairing]] = {}
        for pairing in remaining:
            waves.setdefault(pairing.second.completed, []).append(pairing)
        # The league has no other contestants. Then one set of earlier selves after the other, so
        # that never more than two sets are on the device.
        for completed in sorted(waves, key=lambda count: (count != head.completed, count)):
            if not may_begin():
                break
            others = _Side({}, {})
            if completed != head.completed:
                with clock.phase("loading"):
                    others = _Side.load(
                        store, config, completed, device, definition.rules.perspective
                    )
                    checker.sides |= others.sides
            effort = play_pairs(
                waves[completed],
                {**now.actors, **others.actors},
                definition,
                publish({**now.sides, **others.sides}),
                may_begin=may_begin,
                workers=workers,
                clock=clock,
            )
            progress.efforts.append(effort)
    progress.pending = len(store.head.control.pending)
    with clock.phase("reports"):
        try:
            progress.reports = write_missing_reports(store, config, evaluation)
        except (OSError, StateError) as error:
            progress.warnings.append(f"the reports can be made again later: {error}")
    progress.seconds = dict(clock.seconds)
    return progress


@dataclass(slots=True)
class _Side:
    """All contestants of one boundary, ready to play."""

    actors: dict[Contestant, Actor]
    sides: dict[Contestant, Side]

    @classmethod
    def load(
        cls,
        store: RunStore,
        config: PopulationConfig,
        completed: int,
        device: torch.device,
        perspective: str,
    ) -> "_Side":
        found = load_contestants(store, config, completed)
        return cls(
            {who: frozen_actor(one.agent, device, perspective) for who, (one, _) in found.items()},
            {who: side for who, (_, side) in found.items()},
        )


def _has_gap(store: RunStore, completed: int) -> bool:
    """Return whether some results of a round were lost, because it was recovered without them.

    Then the pending work still says what remains, and the report says what is unknown.
    """
    receipt, first = store.identity.get("receipt") or {}, store.history[0]
    return receipt.get("history_gap") is not None and first.completed == completed


def _require_plan(
    plan: Mapping[Fixture, Pairing],
    pending: Sequence[Fixture],
    results: Mapping[Fixture, str],
    *,
    has_gap: bool = False,
) -> None:
    """Raise ``StateError`` unless each planned pair is either pending or has a result."""
    waiting, done = set(pending), {one for one in plan if one in results}
    if foreign := sorted(waiting - plan.keys()):
        raise StateError(
            f"{len(foreign)} pending fixtures do not belong to this evaluation, such as "
            f"{foreign[0].fixture!r} of {foreign[0].definition!r}"
        )
    if waiting & done or (waiting | done != plan.keys() and not has_gap):
        raise StateError("the pending work and the results are not those of the plan")


# Rounds in the history


def boundaries(store: RunStore) -> dict[int, Commit]:
    """Return the first commit of each boundary whose games belong to this run and directory."""
    found: dict[int, Commit] = {}
    for commit in store.history:
        if commit.event.kind in ("generation", "recovery"):
            found.setdefault(commit.completed, commit)
    return found


@dataclass(slots=True)
class _Index:
    """Which results there are, without their content."""

    results: Mapping[Fixture, str]
    by_round: dict[int, dict[Pairing, Fixture]]

    @classmethod
    def of(cls, store: RunStore, definition: str) -> "_Index":
        results = store.results()
        found: dict[int, dict[Pairing, Fixture]] = {}
        for fixture in results:
            if fixture.definition == definition:
                pairing = Pairing.from_name(fixture.fixture)
                found.setdefault(pairing.completed, {})[pairing] = fixture
        return cls(results, found)


def _needed_for_report(
    index: _Index, evaluation: RunEvaluation, completed: int
) -> tuple[dict[Pairing, Fixture], dict[Pairing, Fixture], dict[int, dict[Pairing, Fixture]]]:
    """Return the results of a round, of the last league, and against the same earlier selves."""
    cadence = evaluation.definition.cadence
    own = index.by_round.get(completed, {})
    league: dict[Pairing, Fixture] = {}
    if not cadence.has_league(completed):
        counts = [n for n in index.by_round if n < completed and cadence.has_league(n)]
        if counts:
            league = {
                pairing: fixture
                for pairing, fixture in index.by_round[max(counts)].items()
                if pairing.kind == "league"
            }
    anchors = set(cadence.anchors(completed))
    earlier: dict[int, dict[Pairing, Fixture]] = {}
    for count in sorted(index.by_round):
        if count < completed:
            found = {
                pairing: fixture
                for pairing, fixture in index.by_round[count].items()
                if pairing.kind == "history" and pairing.second.completed in anchors
            }
            if found:
                earlier[count] = found
    return own, league, earlier


def report_name(store: RunStore, evaluation: RunEvaluation, completed: int) -> str:
    """Return the name of the directory with the report of a round."""
    return f"C{completed:08d}-{evaluation.definition.short}-{store.branch}"


def write_missing_reports(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation
) -> list[Path]:
    """Write the reports of all finished rounds that are missing or damaged."""
    written = []
    index = _Index.of(store, evaluation.definition.name)
    for completed, place, source in _damaged(store, config, evaluation, index):
        files = report_files(store, config, evaluation, completed, index)
        _write_report(store.directory, place, files, source)
        written.append(place)
    return written


def damaged_reports(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation
) -> list[str]:
    """Return the names of the reports that ``write_missing_reports`` would write."""
    index = _Index.of(store, evaluation.definition.name)
    return [place.name for _, place, _ in _damaged(store, config, evaluation, index)]


def _damaged(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation, index: _Index
) -> Iterator[tuple[int, Path, str]]:
    """Yield finished rounds whose report is not what was written, with the hash of its source."""
    known = store.with_content()
    waiting = {one.snapshot for one in store.head.control.pending}
    for completed, commit in boundaries(store).items():
        plan = plan_of(evaluation, config, completed)
        if not plan or commit.snapshot.id in waiting or completed not in index.by_round:
            continue
        place = store.directory / REPORTS / report_name(store, evaluation, completed)
        source = _source_digest(index, evaluation, completed)
        own = index.by_round[completed]
        names = report_names(pairing for pairing, fixture in own.items() if fixture in known)
        if not _is_intact(place, source, names):
            yield completed, place, source


def _source_digest(index: _Index, evaluation: RunEvaluation, completed: int) -> str:
    """Return a hash of all results that a report is made from."""
    own, league, earlier = _needed_for_report(index, evaluation, completed)
    rows = [
        [fixture.fixture, index.results[fixture]]
        for part in (own, league, *earlier.values())
        for fixture in sorted(part.values())
    ]
    return hashlib.sha256(dumps([REPORT_VERSION, rows])).hexdigest()


def _is_intact(place: Path, source: str, names: set[str]) -> bool:
    """Compare every file with its hash. The results say which files there are, not the manifest.

    Other files do not matter: some programs leave their own in each directory that they show.
    """
    try:
        found = loads(read_file(place / MANIFEST, 1 << 22), MANIFEST)
        return (
            type(found) is dict
            and found.keys() == {"source", "files"}
            and found["source"] == source
            and type(found["files"]) is dict
            and found["files"].keys() == names
            and all(
                hashlib.sha256(read_file(place / name, REPORT_LIMIT)).hexdigest() == expected
                for name, expected in found["files"].items()
            )
        )
    except StateError:
        return False


def _write_report(directory: Path, place: Path, files: Mapping[str, bytes], source: str) -> None:
    """Write everything under another name first, so a report is complete or absent."""
    place.parent.mkdir(exist_ok=True)
    staged = directory / "staging" / f"report-{secrets.token_hex(6)}"
    try:
        write_files(staged, files)
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        write_new(staged / MANIFEST, [dumps({"source": source, "files": hashes})])
        if os.path.lexists(place):  # Damaged, or from other results, and it can be made again.
            old = directory / "staging" / f"old-{staged.name}"
            os.rename(place, old)
            shutil.rmtree(old)
        os.rename(staged, place)
        sync_directory(place.parent)
    except BaseException:
        shutil.rmtree(staged, ignore_errors=True)
        raise


def write_files(place: Path, files: Mapping[str, bytes]) -> None:
    """Write files into a new directory."""
    place.mkdir(parents=True)
    for name, data in files.items():
        target = place / name
        target.parent.mkdir(exist_ok=True)
        write_new(target, [data])


def report_files(
    store: RunStore,
    config: PopulationConfig,
    evaluation: RunEvaluation,
    completed: int,
    index: _Index | None = None,
) -> dict[str, bytes]:
    """Return the files of the report of a round, from published results only.

    Works with a run that was opened for reading, and plays nothing.
    """
    definition = evaluation.definition
    index = index or _Index.of(store, definition.name)
    commit = boundaries(store).get(completed)
    plan = plan_of(evaluation, config, completed)
    if commit is None or not plan or completed not in index.by_round:
        counts = [n for n in index.by_round if n in boundaries(store)]
        raise StateError(f"there are no results for C = {completed}, only for {counts}")
    own, league, earlier = _needed_for_report(index, evaluation, completed)
    wanted = {*own.values(), *league.values()}.union(*(one.values() for one in earlier.values()))
    stored = store.stored_results(wanted)

    def make(count: int, planned: Iterable[Pairing], fixtures: Mapping[Pairing, Fixture]) -> Round:
        entries: dict[Pairing, PairResult | None] = {}
        dates = {}
        for pairing in planned:
            found = stored.get(fixtures[pairing]) if pairing in fixtures else None
            entries[pairing] = None
            if found is not None:
                entries[pairing] = read_result(found.fixture, found.result, config, evaluation)
                dates[pairing] = found.created[:10]
        return Round(count, entries, dates)

    def planned(count: int, fixtures: Mapping[Pairing, Fixture]) -> list[Pairing]:
        """Return the plan of another round as far as the report uses it."""
        kinds = {(one.kind, one.second.completed) for one in fixtures}
        return [
            one
            for one in plan_of(evaluation, config, count)
            if (one.kind, one.second.completed) in kinds
        ]

    round_ = make(completed, plan, own)
    notes = []
    if own.keys() != set(plan) or any(one is None for one in round_.entries.values()):
        notes.append("Some results are pending, or this branch only knows their hashes.")
    count = next(iter(league)).completed if league else 0
    mine = [stored[one] for one in own.values() if one in stored]
    return build_report(
        ReportSource(
            is_official=True,
            run=config.run,
            branch=store.branch,
            label=config.label,
            configuration=config.identity(),
            snapshot=commit.snapshot.id,
            agents=tuple(config.variants),
            definition=definition,
            round=round_,
            last_league=make(count, planned(count, league), league) if league else None,
            earlier={n: make(n, planned(n, one), one) for n, one in earlier.items()},
            costs=_costs(mine),
            notes=tuple(notes),
        )
    )


def _costs(results: Sequence[StoredResult]) -> dict[str, Any]:
    """Add up what is stored next to the results. Nobody checks that, so it can be anything."""
    found = [one.telemetry for one in results if type(one.telemetry) is dict]
    environments = Counter(
        ", ".join(f"{name} {value}" for name, value in about.items())
        for one in found
        if type(about := one.get("environment")) is dict
    )
    times: list[Any] = [one.get("seconds") for one in found]
    return {
        "seconds": round(sum(one for one in times if type(one) in NUMBER), 3),
        "pairs of games by environment": dict(sorted(environments.items())),
    }


# Checking


def verify_rounds(store: RunStore, config: PopulationConfig, evaluation: RunEvaluation) -> int:
    """Compare all rounds with their plans, and play all games again. Returns the pairs.

    Results of which a recovered run only knows the hash cannot be checked.
    """
    needed = evaluation.definition.cadence.kept(store.head.completed)
    require_exports(store.directory, store.exported(), needed)
    checker = ResultChecker(store, config, evaluation)
    return sum(_check_round(checker, commit) for commit in boundaries(store).values())


def require_round(checker: ResultChecker) -> None:
    """Raise ``StateError`` if the games of the present boundary cannot be trusted.

    Results are checked before they are published. This finds those that came in another way, so
    that nobody trains on from there.
    """
    completed = checker.store.head.completed
    commit = boundaries(checker.store).get(completed)
    if commit is None:
        return
    try:
        _check_round(checker, commit)
    except StateError as error:
        raise StateError(
            f"the evaluation of C = {completed} cannot be used: {error}. Recover to a boundary "
            "before it"
        ) from None


def _check_round(checker: ResultChecker, commit: Commit) -> int:
    """Compare a round with its plan, and check all of its results. Returns their number."""
    store, config, evaluation = checker.store, checker.config, checker.evaluation
    definition, completed = evaluation.definition, commit.completed
    plan = plan_of(evaluation, config, completed)
    if commit.event.kind == "generation":
        if commit.export is None and definition.cadence.is_exported(completed):
            raise StateError(f"the agents of C = {completed} were not exported")
        current = commit.export.id if commit.export else ""
        expected = round_document(evaluation, config, completed, current, store.exported())
        if store.event(commit).get(ROUND) != expected:
            raise StateError(f"C = {completed} was published with other games than it needs")
    fixtures, results = fixtures_of(plan, definition.name, commit.snapshot.id), store.results()
    own = [one for one in store.head.control.pending if one.snapshot == commit.snapshot.id]
    if commit.event.kind == "recovery" and not own and not fixtures.keys() & results.keys():
        return 0  # The source was a fork that began here, or its results are not known.
    _require_plan(fixtures, own, results, has_gap=_has_gap(store, completed))
    found = store.stored_results(fixtures)
    for fixture, stored in found.items():
        checker.check(fixture, stored.result)
    return len(found)


# Space


def evaluation_bytes(
    evaluation: RunEvaluation, config: PopulationConfig, counts: Iterable[int]
) -> int:
    """Return what the games of some boundaries need at most, with commits and reports."""
    definition, total = evaluation.definition, 0
    for completed in counts:
        pairs = len(plan_of(evaluation, config, completed))
        if pairs:
            games = 2 * pairs * (PLY_BYTES * definition.rules.max_plies + GAME_BYTES)
            commits = PENDING_BYTES * pairs * (pairs - 1) // 2 + RESULT_BYTES * pairs
            total += games + commits + REPORT_BYTES + PENDING_BYTES * pairs
    return total


# Carrying to another directory


def needed_exports(evaluation: RunEvaluation, completed: int) -> tuple[int, ...]:
    """Return the exports that another directory needs to go on from a boundary."""
    cadence = evaluation.definition.cadence
    own = {completed} if cadence.is_exported(completed) else set()
    return tuple(sorted(own.union(cadence.kept(completed))))


def carried_results(
    store: RunStore, evaluation: RunEvaluation, completed: int
) -> list[dict[str, Any]]:
    """Return the results that a recovered run needs for its next reports.

    These are the present round, the last league, and what the latest major rounds contain about
    earlier selves. All others stay in the source, and only their hashes are known.
    """
    definition = evaluation.definition
    index = _Index.of(store, definition.name)
    own, league, _ = _needed_for_report(index, evaluation, completed)
    first = completed - SIGNAL_ROUNDS * definition.cadence.major
    wanted = {*own.values(), *league.values()} | {
        fixture
        for count, found in index.by_round.items()
        if first < count <= completed
        for pairing, fixture in found.items()
        if pairing.kind == "history"
    }
    return [one.to_record() for one in store.stored_results(wanted).values()]


def reports_in(directory: Path) -> list[str]:
    """Return the names of all reports."""
    place = directory / REPORTS
    return sorted(names_in(place)) if place.is_dir() else []
