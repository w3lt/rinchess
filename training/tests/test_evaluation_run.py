"""Runs that are evaluated: when, by whom, after which crash, and without which influence."""

import json
import shutil
import signal
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import SMALL  # noqa: E402
from eight_cases import small8  # noqa: E402
from evaluation_child import CHANGES, Greedy, limited, protocol  # noqa: E402
from mutants import mutant  # noqa: E402
from population_cases import different, smoke  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    ControlError,
    LimitError,
    ManagedRun,
    RunStore,
    StateError,
    bundle,
    contestants,
    evaluations,
    exhibit,
    fork,
    inspect,
    recover,
    report_files,
    reports,
    session,
    verify,
)
from rinchess_rl.checkpoint.identity import check_identity, evaluation_of  # noqa: E402
from rinchess_rl.checkpoint.randomness import capture_random  # noqa: E402
from rinchess_rl.checkpoint.snapshot import Snapshot, read_snapshot  # noqa: E402
from rinchess_rl.evaluation import (  # noqa: E402
    EvaluationError,
    Pairing,
    PairResult,
    pilot_evaluation,
    plan_round,
)
from rinchess_rl.population import EIGHT  # noqa: E402
from rinchess_rl.population.collect import NetworkActor  # noqa: E402
from rinchess_rl.replay import GameRules  # noqa: E402
from rinchess_rl.strict import dumps  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

CHILD = Path(__file__).with_name("evaluation_child.py")
IDS = tuple(sorted(EIGHT))
OPTIONS: dict[str, Any] = {"reserve": 0, "workers": 1}
PAIRS = {1: 16, 2: 56 + 16, 3: 16, 4: 56 + 64}


def child(directory: Path, action: str, completed: int, **more: Any) -> int:
    task = {"action": action, "directory": str(directory), "completed": completed, **more}
    command = [sys.executable, str(CHILD), json.dumps(task)]
    done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
    assert done.returncode in (0, -signal.SIGKILL), done.stderr
    return done.returncode


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Play runs with and without an evaluation, each by its own process.

    ``three`` is settled at C = 3 and ``due`` has a major round of which nothing was played.
    """
    place = tmp_path_factory.mktemp("runs")

    def usual() -> None:
        assert child(place / "three", "create", 3) == 0
        shutil.copytree(place / "three", place / "due")
        assert child(place / "due", "resume", 4, results=0) == 0
        shutil.copytree(place / "due", place / "four")
        assert child(place / "four", "resume", 4) == 0

    def strict() -> None:
        more = {"is_strict": True, "is_greedy": True}
        assert child(place / "strict", "create", 2, results=30, **more) == 0
        assert child(place / "strict", "resume", 4, results=50, **more) == 0
        assert child(place / "strict", "resume", 4, **more) == 0

    def without() -> None:
        more = {"is_strict": True, "has_evaluation": False}
        assert child(place / "without", "create", 4, **more) == 0

    with ThreadPoolExecutor(3) as pool:
        for job in [pool.submit(one) for one in (usual, strict, without)]:
            job.result()
    return place


@pytest.fixture
def copy(runs: Path, tmp_path: Path) -> Any:
    """Return a function that copies one of the runs."""

    def make(name: str, to: str = "a") -> Path:
        shutil.copytree(runs / name, tmp_path / to)
        return tmp_path / to

    return make


def snapshots(directory: Path) -> dict[int, Snapshot]:
    with RunStore.read(directory) as store:
        return {
            one.completed: read_snapshot(store.snapshot(one.snapshot), one.snapshot)
            for one in store.history
            if store.snapshot(one.snapshot).is_dir()
        }


def played(directory: Path) -> dict[str, Any]:
    """Return all games by their fixtures, with the weights of who played them."""
    with RunStore.read(directory) as store:
        found = {}
        for fixture, one in store.stored_results(store.results()).items():
            result = PairResult.from_document(one.result)
            assert fixture.fixture not in found
            found[fixture.fixture] = [
                [(game.moves, game.outcome, game.reason) for game in result.games],
                [side.weights_sha256 for side in result.sides],
                [row.probability or 0 for game in result.games for row in game.opening],
            ]
        return found


def assert_same_games(one: dict[str, Any], two: dict[str, Any]) -> None:
    """Compare moves and weights exactly, and probabilities nearly.

    Networks give slightly other values in other batches, and after an interruption the batches
    are others.
    """
    assert one.keys() == two.keys()
    for name, (games, weights, chances) in one.items():
        assert (games, weights) == tuple(two[name][:2]), name
        assert chances == pytest.approx(two[name][2], abs=1e-4)


def count_results(directory: Path) -> Counter[str]:
    """Count how often each fixture has a commit."""
    with RunStore.read(directory) as store:
        return Counter(
            one.event.fixture.fixture for one in store.history if one.event.fixture is not None
        )


def resumed(directory: Path, **more: Any) -> ManagedRun:
    return ManagedRun.resume(directory, probes=False, **OPTIONS, **more)


def report_of(directory: Path, completed: int) -> Path:
    (found,) = (directory / "reports").glob(f"C{completed:08d}-*")
    return found


def contents(place: Path) -> dict[str, bytes]:
    return {str(p.relative_to(place)): p.read_bytes() for p in place.rglob("*") if p.is_file()}


def test_every_round_is_played_once(runs: Path) -> None:
    found = verify(runs / "four")
    assert found.evaluated == sum(PAIRS.values())
    assert len(found.exports) == 5
    names = count_results(runs / "four")
    assert set(names.values()) == {1}
    assert names.keys() == {
        one.name for n in PAIRS for one in plan_round(n, IDS, protocol().definition)
    }
    with RunStore.read(runs / "four") as store:
        generations = [one for one in store.history if one.event.kind == "generation"]
        assert [len(one.control.pending) for one in generations] == list(PAIRS.values())
        assert sorted(store.exported()) == [0, 1, 2, 3, 4]
    about = inspect(runs / "four")["evaluation"]
    assert (about["state"], about["pending_pairs"], len(about["reports"])) == ("complete", 0, 4)
    assert inspect(runs / "due")["evaluation"]["state"] == "evaluating"
    assert inspect(runs / "three")["evaluation"]["state"] == "training"


def test_the_evaluation_changes_no_training(runs: Path) -> None:
    """The evaluated run was interrupted twice, and its contestants used all global generators."""
    control, evaluated = snapshots(runs / "without"), snapshots(runs / "strict")
    assert control.keys() == evaluated.keys()
    assert max(control) == 4
    for count, one in control.items():
        assert different(one.state, evaluated[count].state) == [], count
        assert one.randomness.differences(evaluated[count].randomness) == []
    learned = control[4].state
    assert learned.boundary.report is not None
    assert all(one.updates for one in learned.learners.values())
    assert_same_games(played(runs / "strict"), played(runs / "four"))
    assert inspect(runs / "without").keys() == inspect(runs / "four").keys() - {"evaluation"}


def test_global_random_numbers_survive_errors(copy: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(contestants, "NetworkActor", Greedy)
    with resumed(copy("due")) as run:
        before = capture_random(torch.device("cpu"))
        run.evaluate(limited(3))
        assert capture_random(torch.device("cpu")).differences(before) == []

        def fail(*_: Any, **__: Any) -> None:
            raise EvaluationError("a test")

        with monkeypatch.context() as patch:
            patch.setattr(contestants, "check_games", fail)
            with pytest.raises(EvaluationError):
                run.evaluate()
        assert capture_random(torch.device("cpu")).differences(before) == []
        assert len(run.control.pending) == PAIRS[4] - 2  # Asked once for the whole league.
        # Without the protection, the same work changes them.
        monkeypatch.setattr(session, "undisturbed", lambda *_: nullcontext())
        run.evaluate(limited(2))
        assert capture_random(torch.device("cpu")).differences(before) != []


@pytest.mark.parametrize(
    ("kill", "kill_at"),
    [
        ("event", 3),
        ("commit", 3),
        ("head written", 3),
        ("head replaced", 3),
        ("published", 3),
        ("event", PAIRS[4] - 1),
        ("head replaced", PAIRS[4] - 1),
        ("report", 0),
    ],
)
def test_a_round_survives_a_kill(runs: Path, copy: Any, kill: str, kill_at: int) -> None:
    """The run is at its limit, so only the evaluation goes on, and nothing is played twice."""
    place = copy("due")
    assert child(place, "resume", 4, kill=kill, kill_at=kill_at) == -signal.SIGKILL
    pending = len(RunStore.read(place).head.control.pending)
    is_durable = kill in ("head replaced", "published")
    assert pending == (0 if kill == "report" else PAIRS[4] - kill_at - is_durable)
    assert not list((place / "reports").glob("C00000004-*"))
    with resumed(place) as run:
        with pytest.raises((ControlError, LimitError)):
            run.run_generation()
        done = run.evaluate()
        assert done.played == pending
        assert done.pending == 0
        assert [one.name[:9] for one in done.reports] == ["C00000004"]
        assert run.is_complete
        with pytest.raises(LimitError, match="complete"):
            run.run_generation()
        again = run.evaluate()
        assert again.played == 0
        assert again.reports == []
    assert set(count_results(place).values()) == {1}
    assert_same_games(played(place), played(runs / "four"))
    assert verify(place).evaluated == sum(PAIRS.values())
    assert_same_reports(place, runs / "four")


def assert_same_reports(one: Path, two: Path) -> None:
    """Compare everything except costs and names that are random."""
    first, second = report_of(one, 4), report_of(two, 4)
    assert contents(first).keys() == contents(second).keys()
    for name, data in contents(first).items():
        if name.endswith(".csv"):
            assert data == (second / name).read_bytes()
    documents = [json.loads((place / "report.json").read_text()) for place in (first, second)]
    for document in documents:
        for part in ("league", "history"):
            for mode in ("greedy", "sampled"):
                del document["games"][part][mode]["drawn_plies"]  # Averages of probabilities.
    for name in ("league", "history", "anchors_over_time", "flat_signals", "games", "coverage"):
        assert documents[0][name] == documents[1][name]


def test_lost_reports_are_made_again(copy: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without any game, and with the same bytes."""
    place = copy("four")
    whole = {one.name: contents(one) for one in (place / "reports").iterdir()}
    names = sorted(whole)
    shutil.rmtree(place / "reports" / names[0])
    (place / "reports" / names[1] / "report.md").unlink()
    (place / "reports" / names[2] / "games.csv").write_text("damaged")

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("a game")

    monkeypatch.setattr(evaluations, "play_pairs", fail)
    with resumed(place) as run:
        assert sorted(one.name for one in run.evaluate().reports) == names[:3]
    assert {one.name: contents(one) for one in (place / "reports").iterdir()} == whole
    with RunStore.read(place) as store:
        found = evaluation_of(store.identity)
        assert found is not None
        files = report_files(store, check_identity(store.identity), found, 4)
        assert files == {n: d for n, d in whole[names[3]].items() if n != "manifest.json"}
        with pytest.raises(StateError, match=r"only for \[1, 2, 3, 4\]"):
            report_files(store, check_identity(store.identity), found, 5)


def test_a_failed_report_loses_nothing(copy: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    place = copy("four")
    shutil.rmtree(place / "reports")

    def fail(*_: Any) -> None:
        raise OSError("no space")

    with resumed(place) as run:
        with monkeypatch.context() as patch:
            patch.setattr(reports, "write_files", fail)
            assert "no space" in run.evaluate().warnings[0]
        assert len(run.evaluate().reports) == 4


# Evaluations that cannot be played


def damage(directory: Path, completed: int, how: str) -> str:
    with RunStore.read(directory) as store:
        reference = store.exported()[completed]
        place = store.export(reference)
    if how == "missing":
        shutil.rmtree(place)
    elif how == "corrupt":
        data = bytearray((place / "beta1.pt").read_bytes())
        data[len(data) // 2] ^= 1
        (place / "beta1.pt").write_bytes(data)
    else:  # Two agents of the same variant have files of the same size.
        one, two = (place / f"{name}.pt" for name in ("alpha1", "alpha2"))
        one_data, two_data = one.read_bytes(), two.read_bytes()
        one.write_bytes(two_data)
        two.write_bytes(one_data)
    return reference.id


@pytest.mark.parametrize("how", ["missing", "corrupt", "exchanged"])
@pytest.mark.parametrize("completed", [0, 1])
def test_an_anchor_that_cannot_be_used_is_named(
    copy: Any, tmp_path: Path, how: str, completed: int
) -> None:
    """Before a generation is played for nothing, and nobody takes its place."""
    place = copy("three")
    name = damage(place, completed, how)
    with pytest.raises(StateError, match=f"{name}.* C = {completed}"):
        resumed(place)
    with pytest.raises(StateError):
        verify(place)
    ids = {one["completed"]: one["snapshot"] for one in inspect(place)["snapshots"]}
    with pytest.raises(StateError, match=f"{name}.* C = {completed}"):
        fork(place, tmp_path / "b", "b", "a test", reserve=0)
    assert not (tmp_path / "b").exists() or not list((tmp_path / "b").iterdir())
    if completed == 1:  # Offered on request only.
        with pytest.raises(StateError, match="C = 1"):
            recover(place, tmp_path / "c", ids[2], "a test", reserve=0)


def test_an_anchor_that_breaks_during_a_run(copy: Any) -> None:
    with resumed(copy("three")) as run:
        damage(run.store.directory, 0, "corrupt")
        with pytest.raises(StateError, match="C = 0"):
            run.run_generation()
        assert run.completed == 3
    with resumed(copy("due", "b")) as run:
        damage(run.store.directory, 2, "exchanged")
        with pytest.raises(StateError, match="C = 2"):
            run.evaluate()
        # The league and the anchors before it are published, and the rest is pending.
        assert len(run.control.pending) == 2 * 16


def test_a_forged_set_with_right_checksums_is_refused(
    copy: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two instances of a variant have equal shapes, so only their names tell them apart."""
    with resumed(copy("due")) as run:
        reading = bundle.read_bundle

        def exchanged(*arguments: Any) -> Any:
            manifest, files = reading(*arguments)
            files = {**files, "alpha1.pt": files["alpha2.pt"], "alpha2.pt": files["alpha1.pt"]}
            return manifest, files

        monkeypatch.setattr(contestants, "read_bundle", exchanged)
        with pytest.raises(StateError, match=r"alpha1\.pt contains alpha2"):
            run.evaluate()
        assert len(run.control.pending) == PAIRS[4]


def test_an_error_leaves_the_work(copy: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A value that is no number is nobody's loss."""
    values, count = NetworkActor.values, 0

    def broken(self: Any, observation: Any) -> Any:
        nonlocal count
        q = values(self, observation)
        count += 1
        return q * float("nan") if count > 40 else q

    with resumed(copy("due")) as run:
        with monkeypatch.context() as patch:
            patch.setattr(NetworkActor, "values", broken)
            with pytest.raises(EvaluationError, match=r"C4/.*not finite"):
                run.evaluate()
        remaining = len(run.control.pending)
        assert 0 < remaining < PAIRS[4]
        assert run.evaluate().played == remaining


def test_a_decision_to_stop_is_no_end_of_the_games(copy: Any) -> None:
    """The games that were due are still played, and then the run stays stopped."""
    place = copy("due")
    with resumed(place) as run:
        run.evaluate(limited(5))
        verify(place)  # Also in the middle of a round.
        run.store.stop("a test")
        assert run.evaluate().pending == 0
        assert run.control.stop == "a test"
    about = inspect(place)["evaluation"]
    assert (about["pending_pairs"], about["state"]) == (0, "complete")


# Other directories


def test_a_recovery_in_the_middle_of_a_round(runs: Path, copy: Any, tmp_path: Path) -> None:
    """It keeps what was played, plays the rest, and needs nothing from its source."""
    source = copy("due")
    assert child(source, "resume", 4, results=70) == 0
    name = inspect(source)["head"]["id"]
    recover(source, tmp_path / "b", name, "a test", reserve=0)
    source.rename(tmp_path / "gone")
    with resumed(tmp_path / "b") as run:
        pending = len(run.control.pending)
        assert 0 < pending < 64  # The league and a part of the history are done.
        assert run.evaluate().played == pending
        assert run.is_complete
    assert verify(tmp_path / "b").evaluated >= PAIRS[4]
    assert_same_reports(tmp_path / "b", runs / "four")
    mine, original = (
        {n: one for n, one in played(place).items() if n.startswith("C4/")}
        for place in (tmp_path / "b", runs / "four")
    )
    assert_same_games(mine, original)
    # Again, and from a boundary before, after which everything is as it was.
    recover(tmp_path / "b", tmp_path / "c", snapshot_at(tmp_path / "b", 4), "a test", reserve=0)
    with resumed(tmp_path / "c") as run:
        assert run.is_complete
        assert run.evaluate().played == 0
    assert_same_reports(tmp_path / "c", runs / "four")


def snapshot_at(directory: Path, completed: int) -> str:
    found: dict[int, str] = {
        one["completed"]: one["snapshot"] for one in inspect(directory)["snapshots"]
    }
    return found[completed]


def test_a_fork_plays_the_original_weights(runs: Path, copy: Any, tmp_path: Path) -> None:
    """The fork at C75 of the brief, whose major round needs G0 and G25 of the parent."""
    source = copy("three")
    changes = {"delta1": "free"}
    fork(source, tmp_path / "b", "b", "a test", schedules=changes, limit=5, reserve=0)
    source.rename(tmp_path / "gone")
    with RunStore.read(tmp_path / "gone") as one, RunStore.read(tmp_path / "b") as two:
        assert two.exported() == one.exported()
        for reference in two.exported().values():
            assert contents(two.export(reference)) == contents(one.export(reference))
    with resumed(tmp_path / "b") as run:
        assert run.control.pending == ()
        assert run.evaluate().played == 0
        run.run_generation()
        assert run.evaluate().played == PAIRS[4]
        assert not run.is_complete
        run.run_generation()
        run.evaluate()
        assert run.is_complete
    assert verify(tmp_path / "b").evaluated == PAIRS[4] + 16
    original, mine = played(runs / "four"), played(tmp_path / "b")
    for name in ("C4/history/delta1+C0/greedy/0", "C4/history/alpha1+C1/sampled/1"):
        assert original[name][1][1] == mine[name][1][1]  # The weights of the earlier self.
    same = [n for n in original if n.startswith("C4/history") and "delta1" not in n]
    assert_same_games({n: original[n] for n in same}, {n: mine[n] for n in same})
    receipt = inspect(tmp_path / "b")["receipt"]
    assert receipt["limit"] == {"from": 4, "to": 5}
    text = (report_of(tmp_path / "b", 4) / "report.md").read_text()
    assert "insufficient evidence" in text


def test_a_recovery_of_a_fork_at_its_first_boundary(copy: Any, tmp_path: Path) -> None:
    fork(copy("three"), tmp_path / "b", "b", "a test", reserve=0)
    recover(tmp_path / "b", tmp_path / "c", snapshot_at(tmp_path / "b", 3), "a test", reserve=0)
    assert verify(tmp_path / "c").evaluated == 0
    with resumed(tmp_path / "c") as run:
        assert run.evaluate().reports == []
        run.run_generation()
        assert len(run.control.pending) == PAIRS[4]


def test_a_recovery_with_a_gap_finishes_its_round(copy: Any, tmp_path: Path) -> None:
    """What was settled before the damage is unknown, and the report says so."""
    source = copy("due")
    assert child(source, "resume", 4, results=5) == 0
    with RunStore.read(source) as store:
        commits = [
            one for one in store.history if one.event.fixture is not None and one.completed == 4
        ]
        lost, last = commits[-3], commits[-1]
    (source / "commits" / f"{lost.id}.json").write_text("damaged")
    recover(source, tmp_path / "b", last.id, "a test", reserve=0)
    receipt = inspect(tmp_path / "b")["receipt"]
    assert receipt["history_gap"] is not None
    assert receipt["exports_by_manifest"].keys() == {"0", "1", "2", "3", "4"}
    with resumed(tmp_path / "b") as run:
        assert run.evaluate().played == PAIRS[4] - len(commits)
        assert run.is_complete
    # The lost commit was the third one from the end, so two results after it are known.
    known = PAIRS[4] - len(commits) + 2
    assert verify(tmp_path / "b").evaluated == known
    text = (report_of(tmp_path / "b", 4) / "report.md").read_text()
    assert f"INCOMPLETE: {PAIRS[4] - known} pairs" in text
    # Two sets of the same boundary cannot be told apart.
    (place,) = (source / "exports").glob("e00000000-*")
    twin = source / "exports/e00000000-000000000000"
    shutil.copytree(place, twin)
    manifest = json.loads((twin / "manifest.json").read_bytes())
    (twin / "manifest.json").write_bytes(dumps(manifest | {"id": twin.name}))
    with pytest.raises(StateError, match="uncertain which of"):
        recover(source, tmp_path / "c", last.id, "a test", reserve=0)


def test_a_damaged_identity_hides_no_evaluation(copy: Any, tmp_path: Path) -> None:
    place = copy("three")
    (place / "run.json").write_text("damaged")
    recover(place, tmp_path / "b", last_snapshot(place), "x", reserve=0)
    with resumed(tmp_path / "b") as run:
        assert run.evaluation == protocol()
    first = min((place / "events").iterdir())
    first.write_text("damaged")
    with pytest.raises(StateError, match="nobody knows which one"):
        recover(place, tmp_path / "c", last_snapshot(place), "x", reserve=0)


def last_snapshot(directory: Path) -> str:
    return max(one.name for one in (directory / "snapshots").iterdir())


# What cannot be evaluated


def test_only_new_runs_of_eight_can_be_evaluated(tmp_path: Path, copy: Any) -> None:
    explicit = GameRules(draw_policy="explicit", max_plies=4, perspective="actor", history=8)
    cases = [
        (smoke(model=SMALL).config, protocol(), "eight instances"),
        (small8(**{**CHANGES, "rules": explicit}), protocol(), "automatic"),
        (small8(**CHANGES), protocol(device="mps"), "for mps, not for cpu"),
    ]
    for config, evaluation, text in cases:
        with pytest.raises(StateError, match=text):
            ManagedRun.create(tmp_path / "x", config, evaluation=evaluation, **OPTIONS)
        assert not (tmp_path / "x").exists()
    with pytest.raises(StateError, match="own schedule"):
        resumed(copy("three"), schedule=lambda *_: [])
    with (
        ManagedRun.create(tmp_path / "old", small8(**CHANGES), probes=False, **OPTIONS) as run,
        pytest.raises(ControlError, match="none can be added"),
    ):
        run.evaluate()
    with pytest.raises(StateError, match="has a limit"):
        fork(tmp_path / "old", tmp_path / "new", "b", "x", limit=9, reserve=0)
    assert "evaluation" not in json.loads((tmp_path / "old/run.json").read_text())
    assert not list((tmp_path / "old/exports").iterdir())


def test_changed_definitions_are_refused(copy: Any) -> None:
    place = copy("three")
    identity = json.loads((place / "run.json").read_text())
    for change in ({"limit": 99}, protocol(seed=5).to_record()):
        changed = identity | {"evaluation": identity["evaluation"] | change}
        (place / "run.json").write_bytes(dumps(changed))
        with pytest.raises(StateError):
            resumed(place)
    del identity["evaluation"]
    (place / "run.json").write_bytes(dumps(identity))
    with pytest.raises(StateError):
        resumed(place)


def test_a_run_that_forgets_its_schedule_is_noticed(copy: Any) -> None:
    """A mutant whose resumed runs have no evaluation any more."""
    old = "            schedule = self._evaluation_work\n"
    wrong = mutant(session, old, "")
    place = copy("three")
    with wrong.ManagedRun.resume(place, probes=False, **OPTIONS) as run:
        run.run_generation()
        assert run.control.pending == ()
    with pytest.raises(StateError, match="not those of the plan"):
        verify(place)


def test_a_result_of_other_weights_is_noticed(copy: Any) -> None:
    """``verify`` compares every result with the export, also if nobody checked it before."""
    with resumed(copy("due")) as run:
        name = "C4/league/alpha1+alpha2/greedy/0"
        (fixture,) = [one for one in run.control.pending if one.fixture == name]
        with RunStore.read(run.store.directory) as store:
            (other,) = [
                one
                for one in store.stored_results(store.results()).values()
                if one.fixture.fixture == "C2/league/alpha1+alpha2/greedy/0"
            ]
        wrong = PairResult.from_document(other.result)
        pairing = Pairing.from_name(fixture.fixture)
        one, two = (replace(side, completed=4) for side in wrong.sides)
        moved = replace(wrong, pairing=pairing, snapshot=fixture.snapshot, sides=(one, two))
        with pytest.raises(StateError, match="another export"):
            run.record_result(fixture, moved.to_document())
        run.store._admit = lambda *_: None
        run.record_result(fixture, moved.to_document())
        run.evaluate()
        place = run.store.directory
    with pytest.raises(StateError, match="another export"):
        verify(place)


def test_an_exhibition_changes_nothing(copy: Any) -> None:
    for name in ("due", "without"):  # Also while a round is pending, and without an evaluation.
        place = copy(name, name)
        before = contents(place)
        files = exhibit(place, torch.device("cpu"), agents=["gamma2", "alpha1"], sampled=1)
        assert contents(place) == before
        assert "belongs to no round" in files["report.md"].decode()
        assert "pgn/exhibition-alpha1-gamma2.pgn" in files
    with pytest.raises(StateError, match="no agents"):
        exhibit(place, torch.device("cpu"), agents=["gamma3", "alpha1"])


def test_the_space_is_estimated(runs: Path, copy: Any, tmp_path: Path) -> None:
    """Everything that a major round writes, with games as long as the rules allow."""
    place = copy("three")
    before = sum(map(len, contents(place).values()))
    with resumed(place) as run:
        estimate = run.projected_bytes(1)
        run.run_generation()
        assert run.projected_bytes(0) > 0
        run.evaluate()
        assert run.projected_bytes(0) == 0
    assert sum(map(len, contents(place).values())) - before < estimate


def test_the_pilot_has_the_numbers_of_the_brief() -> None:
    definition = pilot_evaluation(seed=1, device="mps")
    assert (definition.greedy, definition.sampled, definition.sampled_plies) == (1, 4, 6)
    assert (definition.temperature, definition.exploration.epsilon) == (0.1, 0.0)
    assert (definition.rules.max_plies, definition.rules.draw_policy) == (400, "auto")
