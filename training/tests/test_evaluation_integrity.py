"""Wrong results never enter an evaluated run, and damaged reports are found and made again."""

import copy
import json
import random
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from evaluation_child import limited, work  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    ConflictError,
    ManagedRun,
    RunStore,
    StateError,
    evaluations,
    recover,
    reports,
    verify,
)
from rinchess_rl.checkpoint.control import Fixture  # noqa: E402
from rinchess_rl.checkpoint.randomness import capture_random  # noqa: E402
from rinchess_rl.evaluation.results import DrawnPly, PlayedGame  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

CPU = torch.device("cpu")
OPTIONS: dict[str, Any] = {"reserve": 0, "workers": 1, "probes": False}
FIRST = "C2/history/gamma2+C1/greedy/0"
SECOND = "C2/history/gamma2+C1/sampled/1"

type Documents = dict[str, Any]


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return ``open`` with two pairs that wait at C = 2, and ``done`` without any."""
    place = tmp_path_factory.mktemp("runs")
    work("create", str(place / "done"), 1)
    with ManagedRun.resume(place / "done", **OPTIONS) as run:
        run.run_generation()
        run.evaluate(limited(72))  # Asked before each wave and each of its pairs.
        assert [one.fixture for one in run.control.pending] == [FIRST, SECOND]
        shutil.copytree(place / "done", place / "open")
        run.evaluate()
    return place


@pytest.fixture
def documents(runs: Path) -> Documents:
    """Return the right results of the two pairs that wait in ``open``."""
    with RunStore.read(runs / "done") as store:
        found = store.stored_results(store.results())
        return copy.deepcopy({one.fixture: found[one].result for one in found})


@pytest.fixture
def place(runs: Path, tmp_path: Path) -> Path:
    shutil.copytree(runs / "open", tmp_path / "a")
    return tmp_path / "a"


def fixture_of(run: ManagedRun, name: str = FIRST) -> Fixture:
    (found,) = [one for one in run.control.pending if one.fixture == name]
    return found


# Results


def change_side(**changes: Any) -> Callable[[Documents], Any]:
    def change(found: Documents) -> Any:
        found[FIRST]["sides"][0].update(changes)
        return found[FIRST]

    return change


def change_top(**changes: Any) -> Callable[[Documents], Any]:
    return lambda found: found[FIRST] | changes


def change_game(name: str = FIRST, **changes: Any) -> Callable[[Documents], Any]:
    """Change a game so that its own hash is right again."""

    def change(found: Documents) -> Any:
        game = PlayedGame.from_record(found[name]["games"][0])
        found[name]["games"][0] = replace(game, **changes).to_record()
        return found[name]

    return change


def change_legs(change: Callable[[list[Any]], Any]) -> Callable[[Documents], Any]:
    def changed(found: Documents) -> Any:
        change(found[FIRST]["games"])
        return found[FIRST]

    return changed


WRONG: dict[str, Callable[[Documents], Any]] = {
    "a generic result": lambda _: {"score": 1},
    "no record": lambda _: [None],
    "nothing": lambda _: None,
    "another fixture": lambda found: found[SECOND],
    "another round": lambda found: found["C1/history/gamma2+C0/greedy/0"],
    "another snapshot": change_top(snapshot="s00000009-000000000000"),
    "another definition": change_top(definition="evaluation-1-" + "0" * 32),
    "another configuration": change_top(configuration="0" * 64),
    "a renamed result": lambda found: found[SECOND] | {"fixture": FIRST},
    "another agent": change_side(agent="gamma1"),
    "another boundary": change_side(completed=1),
    "another run": change_side(run="other"),
    "another export": change_side(export="e00000002-000000000000"),
    "another manifest": change_side(export_sha256="0" * 64),
    "other weights": change_side(weights_sha256="0" * 64),
    "another variant": change_side(variant="free"),
    "other updates": change_side(updates=999),
    "a missing leg": change_legs(lambda games: games.pop()),
    "no legs": change_legs(lambda games: games.clear()),
    "a leg twice": change_legs(lambda games: games.__setitem__(1, games[0])),
    "three legs": change_legs(lambda games: games.append(games[0])),
    "exchanged legs": change_legs(lambda games: games.reverse()),
    "an illegal move": change_game(moves=("e2e5", "e7e5", "g1f3", "b8c6")),
    "no move": change_game(moves=("e2e4", "?", "g1f3", "b8c6")),
    "a game that goes on": change_game(moves=("e2e4", "e7e5")),
    "a game without moves": change_game(moves=(), opening=()),
    "too many moves": change_game(moves=("e2e4", "e7e5", "g1f3", "b8c6", "f1c4")),
    "a winner of a cutoff": change_game(outcome="1-0"),
    "an unknown outcome": change_game(outcome="?"),
    "another reason": change_game(reason="checkmate"),
    "an opening without values": change_game(SECOND, opening=(DrawnPly(20, None, None),) * 2),
    "no opening": change_game(opening=()),
    "a probability above one": change_game(SECOND, opening=(DrawnPly(20, 1.5, 1.0),) * 2),
    "a probability of zero": change_game(SECOND, opening=(DrawnPly(20, 0.0, 1.0),) * 2),
    "too much entropy": change_game(SECOND, opening=(DrawnPly(20, 0.5, 9.0),) * 2),
    "no legal moves": change_game(opening=(DrawnPly(0, None, None),) * 2),
}
ABOUT_SECOND = {
    "an opening without values",
    "a probability above one",
    "a probability of zero",
    "too much entropy",
}


def test_wrong_results_are_refused(place: Path, documents: Documents) -> None:
    """By both public interfaces, without any change, and the right results still fit."""
    with ManagedRun.resume(place, **OPTIONS) as run:
        head, before = run.store.head, capture_random(CPU)
        for name, change in WRONG.items():
            fixture = fixture_of(run, SECOND if name in ABOUT_SECOND else FIRST)
            for record in (run.record_result, run.store.record_result):
                wrong = change(copy.deepcopy(documents))
                try:
                    record(fixture, wrong)
                except StateError:
                    assert run.store.head == head, name
                else:
                    pytest.fail(f"{name} was accepted by {record.__qualname__}")
        assert not before.differences(capture_random(CPU))
        for name in (FIRST, SECOND):
            fixture = fixture_of(run, name)
            assert run.record_result(fixture, documents[name]) is not None
            assert run.record_result(fixture, documents[name]) is None  # A retry.
            with pytest.raises(ConflictError):
                run.record_result(fixture, {"score": 1})
        assert run.evaluate().warnings == []
        run.run_generation()
    assert verify(place).evaluated == 16 + 72


def test_random_damage_only_raises_state_errors(place: Path, documents: Documents) -> None:
    """Nothing that JSON can say ends in another exception, or removes work."""
    rng = random.Random(1)
    values: tuple[Any, ...] = (
        None,
        True,
        -1,
        0,
        1,
        2**70,
        0.5,
        "",
        "x",
        "é2é4",
        "C2",
        [],
        {},
        [[]],
        {"a": 1},
    )

    def places(value: Any) -> list[tuple[Any, Any]]:
        if type(value) not in (dict, list):
            return []
        keys = list(value) if type(value) is dict else list(range(len(value)))
        return [(value, key) for key in keys] + [two for key in keys for two in places(value[key])]

    with ManagedRun.resume(place, **OPTIONS) as run:
        for _ in range(400):
            name = rng.choice((FIRST, SECOND))
            wrong = copy.deepcopy(documents[name])
            where, key = rng.choice(places(wrong))
            old = where[key]
            where[key] = copy.deepcopy(rng.choice(values))
            if where[key] == old:
                continue
            is_claim = type(where) is list and len(where) == 3 and type(old) is not dict
            try:
                if is_claim:  # What a network said about its opening can only be possible or not.
                    assert run.store._admit is not None
                    run.store._admit(fixture_of(run, name), wrong)
                    continue
                run.record_result(fixture_of(run, name), wrong)
            except StateError:
                continue
            pytest.fail(f"{key!r} became {where[key]!r} instead of {old!r}")


def test_a_store_without_the_check_takes_no_results(place: Path, documents: Documents) -> None:
    """Whoever opens the directory alone cannot know what was right."""
    with RunStore.open(place, reserve=0) as store:
        (fixture, _) = store.head.control.pending
        with pytest.raises(StateError, match="ManagedRun"):
            store.record_result(fixture, documents[FIRST])
        assert len(store.head.control.pending) == 2


PUBLIC = {
    # Opening and closing
    "create", "open", "read", "close",
    # Looking
    "branch", "event", "export", "exported", "head", "history", "leftovers", "require_space",
    "require_writer", "results", "retained", "snapshot", "stored_results", "with_content",
    # Results, which are checked, and decisions, which leave the pending work as it is
    "record_result", "stop", "clear_stop", "pin",
    # Afterwards
    "prune", "tidy", "write_summary",
}  # fmt: skip
"""What a store offers to everybody. Whatever is added must not publish an unchecked result."""


def test_only_checked_results_can_be_published_by_the_public_interface() -> None:
    assert {name for name in vars(RunStore) if not name.startswith("_")} == PUBLIC


def test_the_check_cannot_be_replaced_from_outside(place: Path) -> None:
    """An attribute without an underscore neither shows the check nor turns it off."""
    with ManagedRun.resume(place, **OPTIONS) as run:
        assert not hasattr(run.store, "admit")
        vars(run.store)["admit"] = lambda *_: None
        head = run.store.head
        for record in (run.record_result, run.store.record_result):
            with pytest.raises(StateError):
                record(fixture_of(run), {"score": 1})
        assert run.store.head == head


def test_decisions_leave_the_pending_pairs(place: Path) -> None:
    """The other public ways to publish something remove no work of an evaluated run."""
    with ManagedRun.resume(place, **OPTIONS) as run:
        store, pending = run.store, run.control.pending
        name = store.head.snapshot.id
        decisions: tuple[Callable[[], object], ...] = (
            lambda: store.pin(name, "keep it"),
            lambda: store.stop("a pause"),
            lambda: store.clear_stop("go on"),
            lambda: store.pin(name, None),
        )
        for decide in decisions:
            decide()
            assert store.head.control.pending == pending
    with ManagedRun.resume(place, **OPTIONS) as run:
        assert run.control.pending == pending


def forced(place: Path, content: Any) -> None:
    """Publish a result without any check, as an earlier revision did."""
    with ManagedRun.resume(place, **OPTIONS) as run:
        run.store._admit = lambda *_: None
        run.record_result(fixture_of(run), content)


@pytest.mark.parametrize(
    "name", ["a generic result", "another fixture", "other weights", "an illegal move"]
)
def test_a_wrong_result_on_the_disk_ends_the_training(
    name: str, place: Path, documents: Documents
) -> None:
    forced(place, WRONG[name](documents))
    with pytest.raises(StateError, match=r"C = 2 cannot be used.*[Rr]ecover"):
        ManagedRun.resume(place, **OPTIONS)
    with pytest.raises(StateError):
        verify(place)
    with RunStore.read(place) as store:
        (earlier,) = {one.snapshot.id for one in store.history if one.completed == 1}
    recover(place, place.with_name("b"), earlier, "a wrong result", reserve=0)
    with ManagedRun.resume(place.with_name("b"), **OPTIONS) as run:
        run.run_generation()
        assert (run.evaluate().played, run.completed) == (72, 2)


def test_work_that_vanished_ends_the_training(place: Path) -> None:
    """Pending pairs that were removed without any result."""
    with ManagedRun.resume(place, **OPTIONS) as run:
        control = replace(run.control, pending=run.control.pending[:1])
        run.store._publish(kind="stop", event_id="x", content={}, control=control)
    with pytest.raises(StateError, match="not those of the plan"):
        ManagedRun.resume(place, **OPTIONS)


def test_damaged_telemetry_breaks_no_report(place: Path, documents: Documents) -> None:
    """It is no part of a result, and nobody promised what is in it."""
    odd: list[Any] = [{"seconds": "x", "environment": [1]}, ["y"]]
    with ManagedRun.resume(place, **OPTIONS) as run:
        for name, telemetry in zip((FIRST, SECOND), odd, strict=True):
            run.store.record_result(fixture_of(run, name), documents[name], telemetry=telemetry)
        done = run.evaluate()
        assert (done.warnings, len(done.reports)) == ([], 1)


# Reports


def contents(place: Path) -> dict[str, bytes]:
    return {str(p.relative_to(place)): p.read_bytes() for p in place.rglob("*") if p.is_file()}


def test_every_damage_of_a_report_is_repaired(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From the published results, without a game, and with the same bytes."""
    shutil.copytree(runs / "done", tmp_path / "a")
    (report,) = (tmp_path / "a/reports").glob("C00000002-*")
    whole = contents(report)
    pgn = "pgn/league-alpha1-alpha2.pgn"

    def fail(*_: Any, **__: Any) -> None:
        raise AssertionError("a game")

    def flip(name: str) -> None:
        data = bytearray(whole[name])
        data[len(data) // 2] ^= 1
        (report / name).write_bytes(data)

    def manifest(change: Callable[[Any], Any]) -> None:
        found = json.loads(whole["manifest.json"])
        change(found)
        (report / "manifest.json").write_text(json.dumps(found))

    def lose(name: str) -> None:
        (report / name).unlink()
        manifest(lambda found: found["files"].pop(name))

    def link() -> None:
        (tmp_path / "elsewhere").write_bytes(whole[pgn])
        (report / pgn).unlink()
        (report / pgn).symlink_to(tmp_path / "elsewhere")

    damages: dict[str, Callable[[], Any]] = {
        **{name: lambda name=name: flip(name) for name in whole},
        "a lost game file that the manifest does not name": lambda: lose(pgn),
        "a lost report that the manifest does not name": lambda: lose("report.md"),
        "a file that only the manifest does not name": lambda: manifest(
            lambda found: found["files"].pop("games.csv")
        ),
        "an empty manifest": lambda: manifest(lambda found: found.update(files={})),
        "a manifest with more": lambda: manifest(
            lambda found: found["files"].update({"../../../HEAD": "0" * 64})
        ),
        "the sizes of an earlier revision": lambda: manifest(
            lambda found: found.update(files={n: len(d) for n, d in whole.items()})
        ),
        "a manifest that is a list": lambda: (report / "manifest.json").write_text("[]"),
        "no manifest": lambda: (report / "manifest.json").unlink(),
        "a shorter file": lambda: (report / pgn).write_bytes(whole[pgn][:-1]),
        "a link": link,
    }
    monkeypatch.setattr(evaluations, "play_pairs", fail)
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert run.evaluate().reports == []
        assert run.evaluation is not None
        head = run.store.head
        for name, damage in damages.items():
            damage()
            assert reports.damaged_reports(run.store, run.config, run.evaluation) == [
                report.name
            ], name
            done = run.evaluate()
            assert (done.reports, done.warnings) == ([report], []), name
            assert contents(report) == whole, name
        assert run.store.head == head


def test_verify_names_damaged_reports_and_changes_nothing(runs: Path, tmp_path: Path) -> None:
    place = tmp_path / "a"
    shutil.copytree(runs / "done", place)
    assert verify(place).reports_to_make == ()
    first, second = sorted((place / "reports").iterdir())
    data = (first / "games.csv").read_bytes()
    (first / "games.csv").write_bytes(data.replace(b"max-plies", b"checkmate", 1))
    shutil.rmtree(second)
    before = contents(place)
    assert verify(place).reports_to_make == (first.name, second.name)
    assert contents(place) == before


def test_files_of_somebody_else_are_no_damage(runs: Path, tmp_path: Path) -> None:
    """The Finder leaves ``.DS_Store`` in every directory that it shows."""
    shutil.copytree(runs / "done", tmp_path / "a")
    (report,) = (tmp_path / "a/reports").glob("C00000002-*")
    (report / ".DS_Store").write_bytes(b"x")
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert run.evaluate().reports == []
    assert (report / ".DS_Store").exists()
