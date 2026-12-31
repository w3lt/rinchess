"""Managed runs of eight instances: files, exports, forks, recoveries, and older programs."""

import json
import shutil
import signal
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import SMALL  # noqa: E402
from eight_cases import IDS, population8, real8, small8  # noqa: E402
from population_cases import different, smoke, without_times  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    ManagedRun,
    StateError,
    fork,
    inspect,
    recover,
    session,
    snapshot,
    verify,
    verify_snapshot,
)
from rinchess_rl.checkpoint.identity import RUN_VERSIONS, check_identity  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    EIGHT_FREE,
    VARIANTS,
    load_exported,
    save_exported,
    smoke8_config,
)
from rinchess_rl.replay import GameRules  # noqa: E402
from rinchess_rl.replay.storage import ROW_BYTES, game_bytes_at_most  # noqa: E402
from rinchess_rl.strict import versions  # noqa: E402
from test_checkpoint_crash import assert_same_run, child  # noqa: E402
from test_checkpoint_run import FORGED, document, forged, swap  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

OPTIONS: dict[str, Any] = {"probes": False, "reserve": 0, "workers": 1}


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a run with the real schedule after one generation of each kind."""
    directory = tmp_path_factory.mktemp("eight") / "a"
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    with ManagedRun.create(directory, real8(), **OPTIONS) as run:
        for _ in range(2):
            run.run_generation()
    torch.set_num_threads(count)
    return directory


def snapshots(directory: Path) -> dict[int, str]:
    return {one["completed"]: one["snapshot"] for one in inspect(directory)["snapshots"]}


def test_every_branch_keeps_the_turn(played: Path, tmp_path: Path) -> None:
    """Resumed, forked, and recovered runs play generation 2 by the quotas of generation 2."""
    control = population8(real8())
    for _ in range(3):
        expected = without_times(control.run_generation())
    shutil.copytree(played, tmp_path / "a")
    fork(played, tmp_path / "b", "b", "a control", reserve=0)
    fork(played, tmp_path / "c", "c", "less noise", schedules={"delta1": "free"}, reserve=0)
    recover(played, tmp_path / "d", snapshots(played)[1], "an odd boundary", reserve=0)
    found = {}
    for name in "abcd":
        with ManagedRun.resume(tmp_path / name, **OPTIONS) as run:
            if name == "d":
                assert run.completed == 1
                run.run_generation()
            assert run.completed == 2
            found[name] = without_times(run.run_generation().report)
            assert run.config.tournament == control.config.tournament
    assert found["a"] == found["d"] == expected
    for name in "bc":
        assert (found[name].pop("run"), found[name].pop("configuration")) != ("real8", None)
        assert found[name]["tournament"] == expected["tournament"]
        assert found[name]["agents"].keys() == set(IDS)
    text = json.dumps(found["b"], sort_keys=True).replace("b/", "real8/")
    del expected["run"], expected["configuration"]
    assert text == json.dumps(expected, sort_keys=True)
    # A fork of one sibling changes neither the other one nor the family.
    agents = found["c"]["agents"]
    assert (agents["delta1"]["variant"], agents["delta2"]["variant"]) == ("free", "exploratory")
    assert agents["delta1"]["template"] == agents["delta2"]["template"] == "exploratory"
    usual = expected["agents"]
    assert agents["delta1"]["policy"]["temperature"] < usual["delta1"]["policy"]["temperature"]
    assert agents["delta2"]["policy"]["temperature"] == usual["delta2"]["policy"]["temperature"]
    assert verify(tmp_path / "c").commits == 2


@pytest.mark.parametrize("variants", [None, EIGHT_FREE], ids=["fork", "free"])
def test_ten_generations_export_eight_agents(tmp_path: Path, variants: Any) -> None:
    """The cadence does not need real games, so these have one ply."""
    rules = GameRules(draw_policy="auto", max_plies=1, perspective="actor", history=8)
    changes: dict[str, Any] = {"rules": rules, "warmup": 0, "replay_ratio": Fraction(1, 4)}
    if variants is not None:
        changes["variants"] = variants
    place = tmp_path / "a"
    ManagedRun.create(place, small8(**changes), **OPTIONS).close()
    if variants is None:  # The override has to survive everything that follows.
        fork(place, tmp_path / "b", "b", "a test", schedules={"delta1": "free"}, reserve=0)
        place = tmp_path / "b"
    for count in (4, 6):
        with ManagedRun.resume(place, **OPTIONS) as run:
            for _ in range(count):
                run.run_generation()
            reference = run.store.head.export
            assert (reference is None) == (count == 4)
            if reference is None:
                continue
            directory = run.store.export(reference)
            files = {one.name for one in directory.glob("*.pt")}
            assert files == {f"{name}.pt" for name in IDS}
            description = json.loads((directory / "set.json").read_bytes())
            assert set(description["agents"]) == set(description["tournament"]["roster"]) == {*IDS}
            weights = set()
            for name in IDS:
                exported = load_exported(directory / f"{name}.pt")
                assert (exported.name, exported.generation) == (name, 9)
                assert exported.updates == run.boundary.updates > 0
                assert exported.variant == run.config.variants[name]
                expected = run.population.learner(name).online.state_dict()
                found = exported.agent.state_dict()
                assert all(torch.equal(tensor, expected[key]) for key, tensor in found.items())
                weights.add(next(t for t in found.values() if t.ndim == 2).numpy().tobytes())
            assert len(weights) == 8
            if variants is None:
                assert run.config.variants["delta1"] == VARIANTS["free"]
                assert run.config.variants["delta2"] == VARIANTS["exploratory"]
                assert list(description["overrides"]) == ["delta1"]
    assert len(verify(place).exports) == 1


def test_a_roster_cannot_change(played: Path, tmp_path: Path) -> None:
    with ManagedRun.create(tmp_path / "four", smoke(model=SMALL).config, **OPTIONS) as run:
        run.run_generation()
    for source, schedules, message in (
        (played, {"delta": "free"}, "no agent 'delta'"),
        (played, {"beta1": "free"}, "no migration"),
        (tmp_path / "four", {"delta1": "free"}, "no agent 'delta1'"),
    ):
        with pytest.raises(StateError, match=message):
            fork(source, tmp_path / "x", "x", "a test", schedules=schedules, reserve=0)
    # Exchange what the directory says about itself, with right hashes.
    for source, other in ((played, small8()), (tmp_path / "four", small8(run="smoke"))):
        copy = tmp_path / f"copy of {source.name}"
        shutil.copytree(source, copy)
        config = other if source != played else smoke(model=SMALL, run="real8").config
        identity = json.loads((copy / "run.json").read_bytes())
        identity |= {
            "version": config.record_version,
            "configuration": config.to_record(),
            "configuration_sha256": config.identity(),
        }
        (copy / "run.json").write_text(json.dumps(identity))
        with pytest.raises(StateError):
            ManagedRun.resume(copy, **OPTIONS)


def test_versions_tell_older_programs(played: Path, tmp_path: Path) -> None:
    """Programs from before only accept 1, by the rule that they used."""
    identity = json.loads((played / "run.json").read_bytes())
    place = played / "snapshots" / snapshots(played)[2]
    manifest = json.loads(next(place.glob("manifest*")).read_bytes())
    for found in (identity, manifest):
        assert found["version"] == 2
        with pytest.raises(StateError, match="version is 2, and this version only reads 1"):
            versions(found, "x", version=1)
    ManagedRun.create(tmp_path / "four", smoke(model=SMALL).config, **OPTIONS).close()
    assert json.loads((tmp_path / "four/run.json").read_bytes())["version"] == 1
    for version in (1, 3):
        with pytest.raises(StateError, match="version"):
            check_identity(identity | {"version": version})
        with pytest.raises(StateError, match="version"):
            snapshot_with(played, tmp_path / str(version), version)


def snapshot_with(played: Path, directory: Path, version: int) -> None:
    directory.mkdir()
    text = json.dumps({"version": version}).encode()
    place, reference = forged(played, directory, lambda files: files.update(manifest=text))
    verify_snapshot(place, reference)


def exchange(one: str, two: str) -> Callable[[Any], None]:
    def edit(files: Any) -> None:
        for kind in ("json", "bin"):
            swap(files, f"learner-{one}.{kind}", f"learner-{two}.{kind}")

    return edit


FORGERIES: dict[str, Callable[[Any], Any]] = {
    "siblings": exchange("beta1", "beta2"),
    "equal networks": exchange("alpha1", "delta1"),
    "a missing learner": lambda files: files.pop("learner-gamma2.bin"),
    "carry": FORGED["carry"],
    "the memory": FORGED["the memory"],
    "quotas": document(
        "configuration.json",
        lambda d: swap(d["tournament"], "first", "second"),
    ),
    "a replica": document(
        "configuration.json", lambda d: d["tournament"]["roster"]["beta1"].update(replica=2)
    ),
    "random numbers of siblings": document(
        "replay.json",
        lambda d: swap(
            d["document"]["members"]["beta1"], "draws", "reservoir"
        ),
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", FORGERIES)
def test_right_checksums_do_not_make_eight(played: Path, tmp_path: Path, name: str) -> None:
    place, reference = forged(played, tmp_path, FORGERIES[name])
    with pytest.raises(StateError):
        verify_snapshot(place, reference)


def test_a_killed_process_repeats_the_whole_generation(tmp_path: Path) -> None:
    """Seven learners were done when the eighth was killed. Traces come from other processes."""
    task = {"is_eight": True}
    control = {"action": "create", "directory": str(tmp_path / "four"), "generations": 4}
    first = {"action": "create", "directory": str(tmp_path / "two"), "generations": 2}
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(child, (control | task, first | task))) == [0, 0]
    kills = {"learning gamma2": 2, "payload learner-gamma2.bin": 2, "commit": 2, "head replaced": 3}

    def kill(name: str) -> None:
        shutil.copytree(tmp_path / "two", directory := tmp_path / name)
        resume = {"action": "resume", "directory": str(directory)} | task
        assert child(resume | {"generations": 1, "kill": name}) == -signal.SIGKILL
        assert inspect(directory)["completed"] == kills[name]
        assert child(resume | {"generations": 4 - kills[name]}) == 0

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(kill, kills))
    for name in kills:
        assert_same_run(tmp_path / name, tmp_path / "four")


def test_a_failed_publication_goes_back(tmp_path: Path) -> None:
    config = small8(warmup=0)
    run = ManagedRun.create(tmp_path / "a", config, **OPTIONS)
    run.run_generation()
    saved = run.population.capture()

    def fail(name: str) -> None:
        if name == "snapshots renamed":
            raise OSError("broken")

    run.store._step = fail
    with pytest.raises(Exception, match="broken"):
        run.run_generation()
    run.close()
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as again:
        assert again.completed == 1
        assert different(again.population.capture(), saved) == []
        again.run_generation()


# Space


def test_space_is_estimated_for_eight_memories(tmp_path: Path) -> None:
    with ManagedRun.create(tmp_path / "a", real8(), **OPTIONS) as run:
        longest = run._snapshot_at_most(10**6)
        capacity = run.config.replay.recent_capacity + run.config.replay.historical_capacity
        assert capacity == 760
        rows = 8 * 760
        game = game_bytes_at_most(run.config.rules, run.config.starts)
        # Without later games there is no memory, so nothing else can hide a missing one.
        assert longest - run._snapshot_at_most(0) == rows * (ROW_BYTES + game)
        estimate = run.projected_bytes(2)
        for _ in range(2):
            run.run_generation()
    used = sum(one.stat().st_size for one in (tmp_path / "a").rglob("*") if one.is_file())
    assert used < estimate


def test_exports_and_reports_of_eight_fit_the_estimate(tmp_path: Path) -> None:
    """Fixed sizes for four agents were too small: one MiB for a set, and 256 KiB for a report."""
    config = smoke8_config(warmup=0)  # The networks of the pilot.
    options = {**OPTIONS, "probes": True}
    with ManagedRun.create(tmp_path / "a", config, **options) as run:
        done = run.run_generation()
        states = [run.population.exported(name) for name in IDS]
        numbers = run._network_bytes()
    for one in states:
        save_exported(one, tmp_path / f"{one.name}.pt")
    size = sum(one.stat().st_size for one in tmp_path.glob("*.pt"))
    assert 1 << 20 < size - numbers < 8 * session.AGENT_BYTES
    report = 2 * len(done.report.document)
    assert 1 << 18 < report < 8 * session.REPORT_BYTES
    assert snapshot.SNAPSHOT_VERSIONS == RUN_VERSIONS == (1, 2)
