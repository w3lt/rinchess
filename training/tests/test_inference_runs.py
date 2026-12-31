"""Agents of a run become files, by the number of completed generations."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
for package in ("onnx", "onnxscript", "onnxruntime"):
    pytest.importorskip(package, reason="needs the packages of the group onnx")

import export_agent  # noqa: E402
import onnx  # noqa: E402
from eight_cases import small8  # noqa: E402
from evaluation_child import CHANGES, protocol  # noqa: E402
from rinchess_rl.checkpoint import ManagedRun, StateError  # noqa: E402
from rinchess_rl.evaluation import Cadence  # noqa: E402
from rinchess_rl.inference import TemplateCache, compare, export_agents, read_about  # noqa: E402
from rinchess_rl.population import load_exported  # noqa: E402
from rinchess_rl.population.weights import fingerprint  # noqa: E402
from rinchess_rl.replay import GameRules  # noqa: E402
from test_checkpoint_programs import run  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def place(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a run with exports at G0 and G2, and none at G1."""
    directory = tmp_path_factory.mktemp("runs") / "first"
    evaluation = protocol(cadence=Cadence(4, 2, 8))
    with ManagedRun.create(
        directory, small8(**CHANGES), CPU, workers=1, probes=False, evaluation=evaluation
    ) as one:
        for _ in range(2):
            one.run_generation()
            one.evaluate()
    return directory


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> TemplateCache:
    return TemplateCache(tmp_path_factory.mktemp("templates"))


def exported(place: Path, completed: int, name: str) -> Path:
    (path,) = (place / "exports").glob(f"*{completed:08}-*/{name}.pt")
    return path


@pytest.mark.parametrize("completed", [0, 2])
def test_the_files_are_the_agents_of_the_run(
    completed: int, place: Path, cache: TemplateCache, tmp_path: Path
) -> None:
    before = {one: one.read_bytes() for one in place.rglob("*") if one.is_file()}
    names = ("alpha1", "beta2", "delta1", "gamma2")
    paths = export_agents(place, completed, names, tmp_path / "out", cache)
    assert [one.name for one in paths] == [f"{name}-G{completed}.onnx" for name in names]
    designs = {}
    for name, path in zip(names, paths, strict=True):
        source, about = load_exported(exported(place, completed, name)), read_about(path)
        # What a run stores is the last generation, and nothing before the first one.
        assert source.generation == (completed - 1 if completed else None)
        assert (about["agent"], about["completed"]) == (name, completed)
        assert (about["run"], about["updates"]) == ("smoke8", source.updates)
        assert about["weights"] == fingerprint(source.agent)
        compare(source.agent, path.read_bytes())
        designs[name] = about["design"]
    assert designs == {
        "alpha1": "free",
        "beta2": "relational",
        "delta1": "exploratory",
        "gamma2": "spatial",
    }
    assert before == {one: one.read_bytes() for one in place.rglob("*") if one.is_file()}


def test_only_what_exists_can_be_exported(
    place: Path, cache: TemplateCache, tmp_path: Path
) -> None:
    output = tmp_path / "out"
    with pytest.raises(StateError, match=r"no agents were exported at G1; there are: G0, G2"):
        export_agents(place, 1, None, output, cache)
    with pytest.raises(StateError, match=r"no agents \['alpha'\], only \['alpha1', "):
        export_agents(place, 2, ["alpha1", "alpha"], output, cache)
    assert not output.exists()


def test_agents_that_claim_draws_are_refused(cache: TemplateCache, tmp_path: Path) -> None:
    rules = GameRules(draw_policy="explicit", max_plies=4, perspective="actor", history=8)
    directory = tmp_path / "claims"
    config = small8(**{**CHANGES, "rules": rules})
    ManagedRun.create(directory, config, CPU, workers=1, probes=False).close()
    with pytest.raises(StateError, match="claim draws as actions"):
        export_agents(directory, 0, None, tmp_path / "out", cache)


def test_only_the_same_agent_is_replaced(place: Path, cache: TemplateCache, tmp_path: Path) -> None:
    (path,) = export_agents(place, 2, ["alpha1"], tmp_path, cache)
    data = path.read_bytes()
    assert export_agents(place, 2, ["alpha1"], tmp_path, cache) == [path]
    assert path.read_bytes() == data

    model = onnx.load(path)
    about = read_about(path)
    onnx.helper.set_model_props(model, {"rinchess": json.dumps({**about, "run": "second"})})
    onnx.save(model, path)
    other = path.read_bytes()
    # Nothing is written, not even the agent whose name is free.
    with pytest.raises(StateError, match="another agent, of the run second"):
        export_agents(place, 2, ["beta1", "alpha1"], tmp_path, cache)
    assert [one.read_bytes() for one in tmp_path.iterdir()] == [other]
    path.write_text("mine")
    with pytest.raises(StateError, match="in the way"):
        export_agents(place, 2, ["alpha1"], tmp_path, cache)
    assert path.read_text() == "mine"


def test_the_program(
    place: Path,
    cache: TemplateCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    arguments = (place, "--templates", cache.directory, "--agents", "gamma1", "--completed")
    run(monkeypatch, export_agent, *arguments, 2)
    assert capsys.readouterr().out.split() == ["results/agents/first/gamma1-G2.onnx"]
    assert read_about(tmp_path / "results/agents/first/gamma1-G2.onnx")["agent"] == "gamma1"
    with pytest.raises(SystemExit, match="StateError: no agents were exported at G1"):
        run(monkeypatch, export_agent, *arguments, 1)
    with pytest.raises(SystemExit, match="2"):
        run(monkeypatch, export_agent, *arguments, -1)
