"""Managed runs of a small population, and damaged snapshots."""

import errno
import json
import random
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from checkpoint_child import (  # noqa: E402
    SMALL,
    fake_schedule,
    greedy_schedule,
    seed_everything,
    use_random_numbers,
)
from mutants import mutant  # noqa: E402
from population_cases import EVERYTHING, different, smoke, without_times  # noqa: E402
from replay_games import Driver  # noqa: E402
from rinchess_rl.checkpoint import (  # noqa: E402
    ControlError,
    Fixture,
    ManagedRun,
    NoSpaceError,
    PublicationError,
    StateError,
    UnsupportedError,
    inspect,
    session,
    snapshot,
    verify,
    verify_snapshot,
)
from rinchess_rl.checkpoint.arrays import chunks, contents, parse  # noqa: E402
from rinchess_rl.checkpoint.bundle import Draft, read_bundle, write_bundle  # noqa: E402
from rinchess_rl.checkpoint.randomness import capture_random  # noqa: E402
from rinchess_rl.checkpoint.records import Reference  # noqa: E402
from rinchess_rl.checkpoint.store import RunStore  # noqa: E402
from rinchess_rl.population import (  # noqa: E402
    AGENTS,
    PopulationConfig,
    PopulationInvalidError,
    load_exported,
    runner,
)
from rinchess_rl.population.state import origin_of  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    GameRules,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    StartConfig,
    pair_games,
)
from rinchess_rl.replay.storage import pack  # noqa: E402
from rinchess_rl.strict import dumps  # noqa: E402

pytestmark = pytest.mark.usefixtures("one_thread")

CPU = torch.device("cpu")
OPTIONS: dict[str, Any] = {"probes": False, "reserve": 0}


def configuration(**changes: Any) -> PopulationConfig:
    return smoke(**{**EVERYTHING, "model": SMALL, **changes}).config


@pytest.fixture(scope="module")
def played(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a run whose third generation had full tiers, derived games, and updates."""
    directory = tmp_path_factory.mktemp("played") / "a"
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    with ManagedRun.create(directory, configuration(), **OPTIONS) as run:
        for _ in range(3):
            run.run_generation()
    torch.set_num_threads(count)
    return directory


# Several learners


def test_the_number_of_learners_can_change_at_every_start(tmp_path: Path) -> None:
    usual = smoke(**{**EVERYTHING, "model": SMALL})
    ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS).close()
    for learners in (1, 3, 1, 2):
        with ManagedRun.resume(tmp_path / "a", learners=learners, **OPTIONS) as run:
            report = run.run_generation().report
            assert without_times(report) == without_times(usual.run_generation())
            assert different(run.population.capture(), usual.capture()) == []
            # Only a process with several of them says how many.
            head = run.store.head.snapshot
            saved = snapshot.read_snapshot(run.store.snapshot(head), head).environment
            assert saved.get("learners", 1) == learners
            assert ("learners" in saved) == (learners > 1)
    assert usual.boundary.updates > 0
    verify(tmp_path / "a")


def test_a_run_of_one_learner_gets_no_note(played: Path, tmp_path: Path) -> None:
    shutil.copytree(played, tmp_path / "a")
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert not any("learners" in note for note in run.notes)
    with ManagedRun.resume(tmp_path / "a", learners=2, **OPTIONS) as run:
        assert "learners was None and is 2" in run.notes


@pytest.mark.parametrize("learners", [0, 5, True])
def test_impossible_numbers_of_learners_leave_nothing(
    played: Path, tmp_path: Path, learners: int
) -> None:
    with pytest.raises(StateError, match="1 to 4 agents"):
        ManagedRun.create(tmp_path / "new", configuration(), learners=learners, **OPTIONS)
    assert not (tmp_path / "new").exists()
    shutil.copytree(played, tmp_path / "a")
    with pytest.raises(StateError, match="1 to 4 agents"):
        ManagedRun.resume(tmp_path / "a", learners=learners, **OPTIONS)
    ManagedRun.resume(tmp_path / "a", **OPTIONS).close()  # Nobody holds it.


def test_equal_bits_need_one_learner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The rest of the strict profile. Threads between operations can only be set in a new process.
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 1)
    options = {**OPTIONS, "workers": 1}
    usual = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        with pytest.raises(UnsupportedError, match="equal bits need learners = 1, not 2"):
            ManagedRun.create(
                tmp_path / "a", configuration(), is_strict=True, learners=2, **options
            )
        assert not (tmp_path / "a").exists()
        # Whoever resumes it does not have to know that it is strict.
        ManagedRun.create(tmp_path / "a", configuration(), is_strict=True, **options).close()
        with pytest.raises(UnsupportedError, match="equal bits need learners = 1, not 2"):
            ManagedRun.resume(tmp_path / "a", learners=2, **options)
        ManagedRun.resume(tmp_path / "a", **options).close()
    finally:
        torch.use_deterministic_algorithms(usual)


# Sessions


def test_publishing_changes_nothing(tmp_path: Path) -> None:
    """A run that is stored and resumed all the time equals one that is never stored."""
    usual = smoke(**{**EVERYTHING, "model": SMALL})
    run = ManagedRun.create(tmp_path / "a", usual.config, **OPTIONS)
    before = capture_random(CPU)
    for number in range(4):
        done = run.run_generation()
        assert without_times(done.report) == without_times(usual.run_generation())
        assert different(run.population.capture(), usual.capture()) == []
        assert (done.published.commit.completed, run.completed) == (number + 1, number + 1)
        if number % 2:
            run.close()
            run = ManagedRun.resume(tmp_path / "a", **OPTIONS)
            assert different(run.population.capture(), usual.capture()) == []
    run.close()
    assert capture_random(CPU).differences(before) == []


def test_a_new_run_is_published_before_it_begins(tmp_path: Path) -> None:
    with ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS) as run:
        assert (run.completed, run.boundary.generation) == (0, None)
        assert run.store.head.export is None
        assert run.notes == ()
    found = inspect(tmp_path / "a")
    assert (found["completed"], found["last_generation"], found["next_generation"]) == (0, None, 0)
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert run.completed == 0
        assert run.run_generation().report.generation == 0


def test_resuming_restores_the_random_numbers_last(tmp_path: Path) -> None:
    ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS).close()
    expected = (random.random(), np.random.rand(), torch.rand(1))  # noqa: NPY002
    ManagedRun.resume(tmp_path / "a", **OPTIONS).close()
    assert (random.random(), np.random.rand(), torch.rand(1)) == expected  # noqa: NPY002


def test_a_failed_publication_ends_the_run(tmp_path: Path) -> None:
    run = ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS)

    def fail(name: str) -> None:
        if name == "manifest":
            raise OSError(errno.ENOSPC, "the disk is full")

    run.store._step = fail
    with pytest.raises(PublicationError, match="disk is full"):
        run.run_generation()
    run.store._step = lambda _: None
    assert run.boundary.completed == 1  # The memory is ahead, so it must not be used again.
    with pytest.raises(PublicationError):
        run.run_generation()
    with pytest.raises(PopulationInvalidError, match="not published"):
        run.population.run_generation()
    run.close()
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert run.completed == 0
        run.run_generation()


def test_an_interrupted_generation_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ManagedRun.create(tmp_path / "a", configuration(warmup=0), **OPTIONS)
    usual = smoke(**{**EVERYTHING, "model": SMALL, "warmup": 0})
    learn = type(run.population)._learn

    def interrupted(self: Any, name: str, *more: Any) -> Any:
        if name == "gamma":
            raise KeyboardInterrupt
        return learn(self, name, *more)

    with monkeypatch.context() as patched:
        patched.setattr(type(run.population), "_learn", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run.run_generation()
    with pytest.raises(PopulationInvalidError):
        run.run_generation()
    run.close()
    with ManagedRun.resume(tmp_path / "a", **OPTIONS) as run:
        assert without_times(run.run_generation().report) == without_times(usual.run_generation())


def test_a_run_waits_for_its_evaluation(tmp_path: Path) -> None:
    options: dict[str, Any] = OPTIONS | {"schedule": fake_schedule}
    with ManagedRun.create(tmp_path / "a", configuration(), **options) as run:
        for _ in range(3):
            run.run_generation()
        one, two = run.control.pending
        with pytest.raises(ControlError, match="pending"):
            run.run_generation()
        run.record_result(one, {"score": 1})
    with ManagedRun.resume(tmp_path / "a", **options) as run:
        assert run.control.pending == (two,)
        run.record_result(two, {"score": 0}, stop="it plays well")
        with pytest.raises(ControlError, match="it plays well"):
            run.run_generation()
        run.store.clear_stop("a test")
        assert run.run_generation().report.generation == 3


def test_a_run_without_an_evaluation_takes_any_result(tmp_path: Path) -> None:
    """By both interfaces, and also from a store that was opened alone."""
    options: dict[str, Any] = OPTIONS | {"schedule": fake_schedule}
    with ManagedRun.create(tmp_path / "a", configuration(), **options) as run:
        for _ in range(3):
            run.run_generation()
        one, two = run.control.pending
        assert run.record_result(one, [None, {"format": "rinchess-evaluation-pair"}]) is not None
        shutil.copytree(tmp_path / "a", tmp_path / "b")
        assert run.store.record_result(two, None, telemetry={"seconds": 1}) is not None
        assert run.run_generation().report.generation == 3
    with RunStore.open(tmp_path / "b", reserve=0) as store:
        assert store.record_result(two, "won", stop="it plays well") is not None
        store.clear_stop("a test")
    with ManagedRun.resume(tmp_path / "b", **options) as run:
        assert run.run_generation().report.generation == 3
    for place in (tmp_path / "a", tmp_path / "b"):
        verify(place)
        with RunStore.read(place) as store:
            assert store.results().keys() == {one, two}


def test_work_with_similar_names_lets_the_run_go_on(tmp_path: Path) -> None:
    def schedule(completed: int, snapshot: str) -> list[Fixture]:
        if completed != 1:
            return []
        return [Fixture(snapshot, "a/b", "c"), Fixture(snapshot, "a", "b/c")]

    options: dict[str, Any] = OPTIONS | {"schedule": schedule}
    with ManagedRun.create(tmp_path / "a", configuration(), **options) as run:
        run.run_generation()
        one, two = run.control.pending
        assert run.record_result(one, {"score": 1}) is not None
    with ManagedRun.resume(tmp_path / "a", **options) as run:
        assert run.record_result(one, {"score": 1}) is None
        assert run.record_result(two, {"score": 2}) is not None
        assert run.run_generation().published.commit.completed == 2
    assert verify(tmp_path / "a").commits == 5


# Work of others must not reach the random numbers of a run


def use_numbers_while_learning(patch: pytest.MonkeyPatch) -> None:
    """Let a learner depend on the global generators, as dropout would. Today none does."""
    learn = runner.Population._learn

    def noisy(self: Any, name: str, *more: Any) -> Any:
        found = learn(self, name, *more)
        weight = next(self._learners[name].online.parameters())
        numbers = (random.random(), np.random.rand())  # noqa: NPY002
        weight.data += 1e-3 * (sum(numbers) + torch.rand(weight.shape))
        return found

    patch.setattr(runner.Population, "_learn", noisy)


def play_greedily(
    place: Path, *, is_greedy: bool, is_split: bool, count: int = 4
) -> tuple[list[snapshot.Snapshot], list[Any]]:
    """Return the snapshot of each generation, and the next random numbers after each."""
    options: dict[str, Any] = OPTIONS | {"schedule": greedy_schedule if is_greedy else None}
    seed_everything()
    run = ManagedRun.create(place, configuration(), **options)
    snapshots, following = [], []
    for _ in range(count):
        run.run_generation()
        snapshots.append(published(run))
        if is_split:  # A new process begins with other numbers.
            run.close()
            use_random_numbers(5)
            run = ManagedRun.resume(place, **options)
        before = capture_random(CPU)
        following.append((random.random(), np.random.rand(), torch.rand(3).tolist()))  # noqa: NPY002
        assert before.differences(snapshots[-1].randomness) == []
        for fixture in run.control.pending:
            if is_greedy:
                use_random_numbers()
            run.record_result(fixture, {"score": 1})
    run.close()
    return snapshots, following


def published(run: ManagedRun) -> snapshot.Snapshot:
    head = run.store.head.snapshot
    return snapshot.read_snapshot(run.store.snapshot(head), head)


def test_an_evaluation_cannot_use_the_random_numbers_of_the_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_numbers_while_learning(monkeypatch)
    usual, numbers = play_greedily(tmp_path / "a", is_greedy=False, is_split=False)
    assert usual[0].randomness.differences(usual[-1].randomness)  # The training does use them.
    for is_split in (False, True):
        place = tmp_path / f"greedy-{is_split}"
        found, following = play_greedily(place, is_greedy=True, is_split=is_split)
        assert following == numbers
        for one, two in zip(found, usual, strict=True):
            assert different(one.state, two.state) == []
            assert one.randomness.differences(two.randomness) == []


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt, SystemExit])
def test_a_schedule_that_fails_leaves_the_random_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    use_numbers_while_learning(monkeypatch)
    usual, _ = play_greedily(tmp_path / "a", is_greedy=False, is_split=False, count=2)

    def failing(completed: int, snapshot: str) -> Iterator[Fixture]:
        if completed == 2:
            use_random_numbers()
            yield Fixture(snapshot, "fake/1", "0")
            use_random_numbers()
            raise error("no")

    seed_everything()
    with ManagedRun.create(tmp_path / "b", configuration(), schedule=failing, **OPTIONS) as run:
        run.run_generation()
        with pytest.raises(error):
            run.run_generation()
        # They are those at the end of the generation that got lost, and not those of the schedule.
        assert capture_random(CPU).differences(usual[1].randomness) == []
        assert (run.completed, run.control.pending) == (1, ())
        with pytest.raises(StateError, match="not the published one"):
            run.run_generation()
    with ManagedRun.resume(tmp_path / "b", **OPTIONS) as run:
        run.run_generation()
        found = published(run)
    assert different(found.state, usual[1].state) == []
    assert found.randomness.differences(usual[1].randomness) == []


def test_work_must_be_about_the_new_snapshot(tmp_path: Path) -> None:
    def schedule(completed: int, snapshot: str) -> list[Fixture]:
        return [Fixture("s00000001-000000000000", "fake/1", "0")]

    with ManagedRun.create(tmp_path / "a", configuration(), schedule=schedule, **OPTIONS) as run:
        assert run.control.pending == ()  # Never for the initial boundary.
        with pytest.raises(StateError, match="about the new snapshot"):
            run.run_generation()


def test_the_exports_of_ten_generations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS) as run:
        for _ in range(10):
            done = run.run_generation()
        (reference,) = [one.export for one in run.store.history if one.export is not None]
        assert done.published.commit.export == reference
        place = run.store.export(reference)
        description = json.loads((place / "set.json").read_bytes())
        assert (description["completed"], description["generation"]) == (10, 9)
        assert description["snapshot"] == run.store.head.snapshot.id
        for name in AGENTS:
            exported = load_exported(place / f"{name}.pt")
            assert (exported.name, exported.generation) == (name, 9)
            assert exported.updates == run.boundary.updates > 0
            assert exported.variant == run.config.variants[name]
            expected = run.population.learner(name).online.state_dict()
            for key, tensor in exported.agent.state_dict().items():
                assert torch.equal(tensor, expected[key])
    assert len(verify(tmp_path / "a").exports) == 1


def test_space_is_estimated(tmp_path: Path) -> None:
    with ManagedRun.create(tmp_path / "a", configuration(), **OPTIONS) as run:
        estimate = run.require_space(4)
        assert run.projected_bytes(100) > estimate
        run.store.reserve = 2 * shutil.disk_usage(tmp_path).total
        with pytest.raises(NoSpaceError):
            run.require_space(1)
        run.store.reserve = 0
        for _ in range(4):
            run.run_generation()
    used = sum(one.stat().st_size for one in (tmp_path / "a").rglob("*") if one.is_file())
    assert used < estimate


def test_the_estimate_holds_if_each_row_keeps_another_game(tmp_path: Path) -> None:
    """A game can be much larger than its rows, and a long run approaches one row for each."""
    config = configuration(
        rules=GameRules(draw_policy="auto", max_plies=400, perspective="actor", history=8),
        starts=StartConfig(quotas={Source.STANDARD: 5, Source.CAPTURES: 5}),
        replay=ReplayConfig(recent_capacity=50, historical_capacity=600),
    )
    origin = origin_of(config)
    memory = ReplayMemory(
        origin.run, origin.agents, origin.rules, seed=origin.seed, config=origin.config
    )
    planner = Planner(origin.run, origin.rules, seed=origin.seed, config=config.starts)
    with ManagedRun.create(tmp_path / "a", config, **OPTIONS) as run:
        for number in range(3):
            view = memory.freeze(number)
            starts = [one for pair in memory.pairs for one in planner.plan(pair, number, view)]
            view.release()
            memory.commit(number, Driver(1).play(pair_games(starts), origin.rules))
            _, arrays = pack(memory.capture(), origin)
            size = sum(one.nbytes for one in arrays.values())
            assert size > 1200 * len(memory.capture().games())
            assert size < run._snapshot_at_most(number + 1) - run._snapshot_at_most(0) < 3 * size


def test_another_environment_is_refused(played: Path, tmp_path: Path) -> None:
    before = capture_random(CPU)
    if torch.backends.mps.is_available():
        with pytest.raises(UnsupportedError, match="device was 'cpu' and is 'mps'"):
            ManagedRun.resume(played, "mps", **OPTIONS)
    torch.set_default_dtype(torch.float64)
    try:
        with pytest.raises(UnsupportedError, match="default_dtype"):
            ManagedRun.resume(played, **OPTIONS)
    finally:
        torch.set_default_dtype(torch.float32)
    with pytest.raises(UnsupportedError, match="equal bits need"):
        ManagedRun.create(tmp_path / "a", configuration(), is_strict=True, workers=2)
    assert not (tmp_path / "a").exists()
    assert capture_random(CPU).differences(before) == []


def test_a_copy_elsewhere_is_the_same_run(played: Path, tmp_path: Path) -> None:
    shutil.copytree(played, tmp_path / "elsewhere")
    with ManagedRun.resume(tmp_path / "elsewhere", workers=2, **OPTIONS) as run:
        assert any(note.startswith("workers was") for note in run.notes)
        run.run_generation()


# Damaged snapshots


def current(directory: Path) -> tuple[Path, Reference]:
    with RunStore.read(directory) as store:
        reference = store.head.snapshot
        return store.snapshot(reference), reference


@pytest.mark.parametrize("name", ["learner-alpha.bin", "replay.bin", "boundary.json", "random.bin"])
@pytest.mark.parametrize("how", ["truncated", "altered", "missing"])
def test_a_damaged_file_is_noticed(played: Path, tmp_path: Path, name: str, how: str) -> None:
    shutil.copytree(played, tmp_path / "a")
    place, _ = current(tmp_path / "a")
    data = bytearray((place / name).read_bytes())
    if how == "missing":
        (place / name).unlink()
    else:
        data[len(data) // 2] ^= 1
        (place / name).write_bytes(data[:-1] if how == "truncated" else data)
    before = capture_random(CPU)
    for use in (verify, lambda one: ManagedRun.resume(one, **OPTIONS)):
        with pytest.raises(StateError):
            use(tmp_path / "a")
    assert capture_random(CPU).differences(before) == []


type Parts = dict[str, bytes]


def forged(played: Path, target: Path, change: Callable[[Parts], Any]) -> tuple[Path, Reference]:
    """Return a snapshot with other contents, whose checksums are all right."""
    manifest, files = read_bundle(*current(played))
    change(files)
    head = {name: value for name, value in manifest.items() if name != "files"}
    if "manifest" in files:
        head |= json.loads(files.pop("manifest"))
    draft = Draft(manifest["id"], head, {name: [data] for name, data in files.items()})
    place = target / manifest["id"]
    return place, write_bundle(place, draft, lambda _: None)


def document(name: str, change: Callable[[Any], Any]) -> Callable[[Parts], None]:
    def edit(files: Parts) -> None:
        found = json.loads(files[name])
        change(found)
        files[name] = dumps(found)

    return edit


def arrays(stem: str, change: Callable[[dict[str, Any]], Any]) -> Callable[[Parts], None]:
    def edit(files: Parts) -> None:
        table = json.loads(files[f"{stem}.json"])
        found = {n: a.copy() for n, a in parse(table["arrays"], files[f"{stem}.bin"], "").items()}
        change(found)
        table["arrays"] = contents(found)
        files[f"{stem}.json"], files[f"{stem}.bin"] = dumps(table), b"".join(chunks(found))

    return edit


def swap_agents(files: Parts, kinds: tuple[str, ...]) -> None:
    for kind in kinds:
        one, two = f"learner-alpha.{kind}", f"learner-beta.{kind}"
        files[one], files[two] = files[two], files[one]


def swap(values: Any, one: Any, two: Any) -> None:
    values[one], values[two] = values[two], values[one]


def only(found: dict[str, Any], end: str) -> Any:
    """Return the first array whose name ends like this."""
    return next(array for name, array in found.items() if name.endswith(end))


def duplicate_row(found: dict[str, Any]) -> None:
    for end in ("/serials", "/plies"):
        array = only(found, end)
        array[1] = array[0]


def shorten(found: dict[str, Any]) -> None:
    name = next(name for name, array in found.items() if array.ndim == 2)
    found[name] = found[name][:-1]


def swap_moves(data: Any) -> None:
    """Exchange the first two moves of the first game, each of which has two bytes."""
    data[:4] = data[[2, 3, 0, 1]]


def set_first(array: Any, value: Any) -> None:
    array.flat[0] = value


def boundary(**changes: Any) -> Callable[[Parts], None]:
    return document("boundary.json", lambda d: d["boundary"].update(changes))


FORGED: dict[str, Callable[[Parts], Any]] = {
    "carry": boundary(carry=0),
    "updates": boundary(updates=1),
    "generation": boundary(generation=1),
    "warm-up": boundary(first_eligible=1),
    "eligible": boundary(eligible_insertions=1),
    "agents": lambda files: files.pop("learner-beta.bin"),
    "more files": lambda files: files.update({"more.bin": b""}),
    "names of the optimizer": document(
        "learner-alpha.json", lambda d: swap(d["document"]["optimizer"]["names"], 0, 1)
    ),
    "names of tensors": document(
        "learner-alpha.json", lambda d: d["arrays"][0].update(name="online/other")
    ),
    "options": document(
        "learner-alpha.json", lambda d: d["document"]["optimizer"]["options"].update(eps=1.0)
    ),
    "a moment": arrays("learner-alpha", lambda a: a.pop(next(n for n in a if "exp_avg/" in n))),
    "a step": arrays("learner-alpha", lambda a: set_first(only(a, a_step(a)), 1)),
    "not finite": arrays("learner-alpha", lambda a: set_first(next(iter(a.values())), np.nan)),
    "a shape": arrays("learner-alpha", shorten),
    "a duplicate row": arrays("replay", duplicate_row),
    "a serial number": arrays("replay", lambda a: set_first(a["game/serial"], 10**6)),
    "a move": arrays("replay", lambda a: swap_moves(a["game/actions/bytes"])),
    "the memory": document("replay.json", lambda d: d["document"].update(serial=1)),
    "configuration": document("configuration.json", lambda d: d.update(warmup=1)),
    "the seed": document("configuration.json", lambda d: d.update(seed=1)),
    "ancestors": document(
        "boundary.json", lambda d: d["ancestry"].append({"run": "smoke", "until": 0})
    ),
    "environment": document("boundary.json", lambda d: d["environment"].pop("is_strict")),
    "random": arrays("random", lambda a: a.pop("numpy")),
    "version": lambda files: files.update(manifest=b'{"version":2}'),
    "versions": lambda files: files.update(manifest=b'{"versions":{"replay":1}}'),
    "format": lambda files: files.update(manifest=b'{"format":"rinchess-population-agent"}'),
    "completed": lambda files: files.update(manifest=b'{"completed":2}'),
    "counts": lambda files: files.update(manifest=b'{"counts":{}}'),
}


def a_step(found: dict[str, Any]) -> str:
    return next(name for name in found if name.startswith("step/"))


@pytest.mark.parametrize("name", FORGED)
def test_right_checksums_do_not_make_a_state(played: Path, tmp_path: Path, name: str) -> None:
    place, reference = forged(played, tmp_path, FORGED[name])
    with pytest.raises(StateError):
        verify_snapshot(place, reference)


def test_an_unchanged_forgery_is_right(played: Path, tmp_path: Path) -> None:
    place, reference = forged(played, tmp_path, lambda files: None)
    found, population = verify_snapshot(place, reference)
    assert different(found.state, population.capture()) == []


@pytest.mark.parametrize("kinds", [("json", "bin"), ("bin",)])
def test_exchanged_agents_are_noticed(played: Path, tmp_path: Path, kinds: tuple[str, ...]) -> None:
    """Their tensors have equal shapes, so the files have to say whose they are."""
    place, reference = forged(played, tmp_path, lambda files: swap_agents(files, kinds))
    with pytest.raises(StateError):
        verify_snapshot(place, reference)


# Tests of the tests


def test_a_target_from_the_online_network_would_be_noticed(played: Path) -> None:
    place, reference = current(played)
    broken = mutant(snapshot, "tensors=parts[kind],", 'tensors=parts["online"],')
    found, again = snapshot.read_snapshot(place, reference), broken.read_snapshot(place, reference)
    wrong = snapshot.snapshot_differences(found, again)
    assert any("target" in one for one in wrong)


def test_a_lost_carry_would_be_noticed(played: Path) -> None:
    place, reference = current(played)
    assert snapshot.read_snapshot(place, reference).state.boundary.carry > 0
    old = "    return Boundary(**found)\n"
    broken = mutant(snapshot, old, old.replace("**found", '**found | {"carry": 0}'))
    with pytest.raises(StateError, match="carry"):
        broken.read_snapshot(place, reference)


def test_random_numbers_restored_too_early_would_be_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    restore = (
        "            restore_random(snapshot.randomness, device)  # Nothing may come after this.\n"
    )
    before = "            notes = _require_profile(saved, environment(), is_strict=is_strict)\n"
    # Building networks leaves the generators alone today. So something has to use them here.
    broken = mutant(session, before, restore + before + "            torch.rand(1)\n")
    monkeypatch.setitem(broken.__dict__, "restore_random", once(broken.restore_random))
    monkeypatch.setattr(sys.modules[__name__], "ManagedRun", broken.ManagedRun)
    with pytest.raises(AssertionError):
        test_resuming_restores_the_random_numbers_last(tmp_path)


def once(function: Callable[..., None]) -> Callable[..., None]:
    """Return a function that only works the first time."""
    calls: list[int] = []

    def call(*arguments: Any) -> None:
        if not calls:
            function(*arguments)
        calls.append(1)

    return call
