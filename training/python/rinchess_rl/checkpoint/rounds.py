"""Which games a boundary needs, and which results of them a run has.

Nothing here plays, and nothing reads a network.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rinchess_rl.checkpoint.bundle import check_bundle
from rinchess_rl.checkpoint.control import ControlError, Fixture
from rinchess_rl.checkpoint.files import sha256_of
from rinchess_rl.checkpoint.records import Commit, Reference
from rinchess_rl.checkpoint.store import RunStore
from rinchess_rl.evaluation.definition import RunEvaluation
from rinchess_rl.evaluation.schedule import Pairing, plan_round
from rinchess_rl.evaluation.score import SIGNAL_ROUNDS
from rinchess_rl.population.config import PopulationConfig
from rinchess_rl.strict import StateError, dumps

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
            {"completed": one, "export": known_export(exported, one).to_record()} for one in anchors
        ],
        "pairs": len(plan),
        "plan_sha256": sha256_of(dumps([one.name for one in plan])),
    }


def known_export(exported: Mapping[int, Reference], completed: int) -> Reference:
    """Return the export of a boundary. Raises ``StateError`` if there is none."""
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
        reference = known_export(exported, completed)
        try:
            check_bundle(directory / "exports" / reference.id, reference)
        except StateError as error:
            raise StateError(
                f"the export {reference.id} of C = {completed} is needed for the evaluation and "
                f"cannot be used: {error}"
            ) from None


def has_gap(store: RunStore, completed: int) -> bool:
    """Return whether some results of a round were lost, because it was recovered without them.

    Then the pending work still says what remains, and the report says what is unknown.
    """
    receipt, first = store.identity.get("receipt") or {}, store.history[0]
    return receipt.get("history_gap") is not None and first.completed == completed


def require_plan(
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
class Index:
    """Which results there are, without their content."""

    results: Mapping[Fixture, str]
    by_round: dict[int, dict[Pairing, Fixture]]

    @classmethod
    def of(cls, store: RunStore, definition: str) -> "Index":
        """Sort the results of one definition by their rounds."""
        results = store.results()
        found: dict[int, dict[Pairing, Fixture]] = {}
        for fixture in results:
            if fixture.definition == definition:
                pairing = Pairing.from_name(fixture.fixture)
                found.setdefault(pairing.completed, {})[pairing] = fixture
        return cls(results, found)


def needed_for_report(
    index: Index, evaluation: RunEvaluation, completed: int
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
    index = Index.of(store, definition.name)
    own, league, _ = needed_for_report(index, evaluation, completed)
    first = completed - SIGNAL_ROUNDS * definition.cadence.major
    wanted = {*own.values(), *league.values()} | {
        fixture
        for count, found in index.by_round.items()
        if first < count <= completed
        for pairing, fixture in found.items()
        if pairing.kind == "history"
    }
    return [one.to_record() for one in store.stored_results(wanted).values()]
