"""The reports of finished rounds, made from published results only.

They are files for people. A report that is missing or damaged is made again without playing.
"""

import os
import secrets
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from rinchess_rl.checkpoint.bundle import MANIFEST
from rinchess_rl.checkpoint.contestants import read_result
from rinchess_rl.checkpoint.control import Fixture
from rinchess_rl.checkpoint.files import names_in, read_file, sha256_of, sync_directory, write_new
from rinchess_rl.checkpoint.rounds import Index, boundaries, needed_for_report, plan_of
from rinchess_rl.checkpoint.store import RunStore, StoredResult
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.evaluation.report import (
    REPORT_VERSION,
    ReportSource,
    Round,
    build_report,
    report_names,
)
from rinchess_rl.evaluation.results import PairResult
from rinchess_rl.evaluation.schedule import Pairing
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.strict import NUMBER, StateError, dumps, loads

REPORTS = "reports"
REPORT_LIMIT = 1 << 28
"""The largest file of a report that is read."""


def report_name(store: RunStore, evaluation: RunEvaluation, completed: int) -> str:
    """Return the name of the directory with the report of a round."""
    return f"C{completed:08d}-{evaluation.definition.short}-{store.branch}"


def write_missing_reports(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation
) -> list[Path]:
    """Write the reports of all finished rounds that are missing or damaged."""
    written = []
    index = Index.of(store, evaluation.definition.name)
    for completed, place, source in _damaged(store, config, evaluation, index):
        files = report_files(store, config, evaluation, completed, index)
        _write_report(store.directory, place, files, source)
        written.append(place)
    return written


def damaged_reports(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation
) -> list[str]:
    """Return the names of the reports that ``write_missing_reports`` would write."""
    index = Index.of(store, evaluation.definition.name)
    return [place.name for _, place, _ in _damaged(store, config, evaluation, index)]


def _damaged(
    store: RunStore, config: PopulationConfig, evaluation: RunEvaluation, index: Index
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


def _source_digest(index: Index, evaluation: RunEvaluation, completed: int) -> str:
    """Return a hash of all results that a report is made from."""
    own, league, earlier = needed_for_report(index, evaluation, completed)
    rows = [
        [fixture.fixture, index.results[fixture]]
        for part in (own, league, *earlier.values())
        for fixture in sorted(part.values())
    ]
    return sha256_of(dumps([REPORT_VERSION, rows]))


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
                sha256_of(read_file(place / name, REPORT_LIMIT)) == expected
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
        hashes = {name: sha256_of(data) for name, data in files.items()}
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
    index: Index | None = None,
) -> dict[str, bytes]:
    """Return the files of the report of a round, from published results only.

    Works with a run that was opened for reading, and plays nothing.
    """
    definition = evaluation.definition
    index = index or Index.of(store, definition.name)
    commit = boundaries(store).get(completed)
    plan = plan_of(evaluation, config, completed)
    if commit is None or not plan or completed not in index.by_round:
        counts = [n for n in index.by_round if n in boundaries(store)]
        raise StateError(f"there are no results for C = {completed}, only for {counts}")
    own, league, earlier = needed_for_report(index, evaluation, completed)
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


def reports_in(directory: Path) -> list[str]:
    """Return the names of all reports."""
    place = directory / REPORTS
    return sorted(names_in(place)) if place.is_dir() else []
