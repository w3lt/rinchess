"""Exported agents compute what PyTorch computes, and nothing else becomes a file."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
for package in ("onnx", "onnxscript", "onnxruntime"):
    pytest.importorskip(package, reason="needs the packages of the group onnx")

import onnx  # noqa: E402
import rinchess_rl  # noqa: E402
import torch  # noqa: E402
from inference_cases import DESIGNS, about, agent, small  # noqa: E402
from model_cases import SQUARE, ordinary, rows, with_empty_rows  # noqa: E402
from rinchess_rl import CONTRACT_VERSION, MODEL_INPUTS, Observation  # noqa: E402
from rinchess_rl.inference import (  # noqa: E402
    INPUTS,
    ExportError,
    TemplateCache,
    compare,
    feed,
    files,
    make_template,
    read_about,
    template,
    write_agent,
)
from rinchess_rl.inference.files import open_session, put_weights, require_close  # noqa: E402
from rinchess_rl.inference.template import random_boards, template_key  # noqa: E402
from rinchess_rl.learning import legal_argmax  # noqa: E402
from rinchess_rl.learning.agent import Agent, InputPolicy  # noqa: E402
from rinchess_rl.model import ModelConfig, preset  # noqa: E402
from rinchess_rl.population.weights import fingerprint  # noqa: E402


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> TemplateCache:
    return TemplateCache(tmp_path_factory.mktemp("templates"))


def require_equal(session: Any, player: Agent, observation: Observation) -> None:
    inputs = player.prepare(observation, perspective="actor")
    with torch.inference_mode():
        expected = player(inputs)
    legal = inputs.legal_mask
    q, action = session.run(None, feed(observation, player.network.config))
    has_action = legal.any(dim=1).numpy()
    assert (action[~has_action] == legal.shape[1]).all()
    assert (q[~legal.numpy()] == 0).all()
    require_close(
        expected.numpy()[has_action],
        legal_argmax(expected, legal).numpy()[has_action],
        q[has_action],
        action[has_action],
        legal.numpy()[has_action],
    )


@pytest.mark.parametrize("design", DESIGNS)
def test_a_file_computes_what_the_agent_computes(
    design: str, cache: TemplateCache, tmp_path: Path
) -> None:
    player, path = agent(design, seed=3), tmp_path / "a.onnx"
    write_agent(player, about(design), path, cache)
    session = open_session(path.read_bytes())
    assert [one.name for one in session.get_inputs()] == list(INPUTS)
    for boards in (1, 3, 8, 32):
        for plies in (0, 7, 50, 150):
            require_equal(session, player, random_boards(boards, plies, 8, seed=boards))
    # Castling, en passant, promotions, few pieces, claims, a mate, and an empty slot.
    _, special = ordinary()
    require_equal(session, player, special)
    for row in range(8):
        require_equal(session, player, rows(special, [row]))
    require_equal(session, player, with_empty_rows())


@pytest.mark.parametrize("design", DESIGNS)
def test_weights_in_a_template_are_like_a_direct_export(
    design: str, cache: TemplateCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    player = agent(design, seed=4)
    config = player.network.config
    replaced = cache.get(config, player.policy)
    put_weights(replaced, player)
    monkeypatch.setattr(template, "TEMPLATE_SEED", 4)
    direct = make_template(config, player.policy)
    boards = feed(random_boards(5, 40, 8, seed=9), config)
    one, two = (open_session(m.SerializeToString()).run(None, boards) for m in (replaced, direct))
    for left, right in zip(one, two, strict=True):
        np.testing.assert_array_equal(left, right)


def test_the_file_describes_the_agent(cache: TemplateCache, tmp_path: Path) -> None:
    player, path = agent(seed=1), tmp_path / "a.onnx"
    described = about("free", agent="alpha1", run="first", completed=50, updates=1234)
    write_agent(player, described, path, cache)
    assert read_about(path) == {
        "format": "rinchess-onnx-agent",
        "version": 1,
        "contract": CONTRACT_VERSION,
        "inputs": [[name, kind] for name, kind in INPUTS.items()],
        "history": 8,
        "perspective": "actor",
        "draw_policy": "auto",
        "agent": "alpha1",
        "design": "free",
        "run": "first",
        "completed": 50,
        "updates": 1234,
        "weights": fingerprint(player),
    }
    assert list(INPUTS)[: len(MODEL_INPUTS)] == list(MODEL_INPUTS)
    assert [one.name for one in tmp_path.iterdir()] == ["a.onnx"]


def test_nothing_of_this_machine_is_in_a_file(cache: TemplateCache, tmp_path: Path) -> None:
    write_agent(agent(), about(), tmp_path / "a.onnx", cache)
    data = (tmp_path / "a.onnx").read_bytes()
    for text in (str(Path.home()), str(Path(torch.__file__).parent), ".py", "def forward"):
        assert text.encode() not in data


def test_other_files_have_no_agent(tmp_path: Path, cache: TemplateCache) -> None:
    path = tmp_path / "a.onnx"
    path.write_bytes(b"no model")
    with pytest.raises(ValueError, match="no ONNX file"):
        read_about(path)
    model = cache.get(small(), InputPolicy())
    onnx.save(model, path)
    with pytest.raises(ValueError, match="no agent"):
        read_about(path)
    onnx.helper.set_model_props(model, {"rinchess": json.dumps({"format": "x"})})
    onnx.save(model, path)
    with pytest.raises(ValueError, match="another format"):
        read_about(path)


# Templates


def test_a_design_is_exported_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = []

    def counted(config: ModelConfig, policy: InputPolicy) -> onnx.ModelProto:
        made.append(config)
        return make_template(config, policy)

    monkeypatch.setattr(template, "make_template", counted)
    cache = TemplateCache(tmp_path / "templates")
    for seed in (1, 2):
        write_agent(agent(seed=seed), about(), tmp_path / f"{seed}.onnx", cache)
    # Options that never change a result need no template of their own.
    write_agent(agent(action_chunk=3, checkpoint=True), about(), tmp_path / "3.onnx", cache)
    assert len(made) == 1
    (path,) = cache.directory.iterdir()

    path.write_bytes(path.read_bytes()[:-1])
    write_agent(agent(seed=1), about(), tmp_path / "again.onnx", cache)
    assert len(made) == 2
    assert (tmp_path / "again.onnx").read_bytes() == (tmp_path / "1.onnx").read_bytes()
    assert [one.name for one in cache.directory.iterdir()] == [path.name]


def test_the_key_contains_everything_that_is_fixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, policy = small(), InputPolicy()
    key = template_key(config, policy)
    assert key == template_key(small(action_chunk=3, checkpoint=True), policy)
    others = {
        template_key(config, InputPolicy("visible")),
        *(template_key(small(**DESIGNS[name]), policy) for name in ("relational", "spatial")),
        *(template_key(small(**one), policy) for one in ({"history": 4}, {"blocks": 2})),
        template_key(small(head="standard"), policy),
    }
    monkeypatch.setattr(template, "version", lambda _: "0")
    others.add(template_key(config, policy))
    monkeypatch.undo()
    (tmp_path / "__init__.py").write_text("changed = True\n")
    monkeypatch.setattr(rinchess_rl, "__file__", str(tmp_path / "__init__.py"))
    others.add(template_key(config, policy))
    assert key not in others
    assert len(others) == 8


# What must not become a file


@pytest.mark.parametrize(
    "config",
    [
        preset("tiny", **SQUARE),
        preset("tiny", relations="geometry+attacks"),
        preset("tiny", relations="tokens", explicit_bias=False, geometry_mlp=False),
    ],
)
def test_networks_with_other_inputs_are_refused(config: ModelConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only networks with pieces and all relations"):
        make_template(config, InputPolicy())
    assert not list(tmp_path.iterdir())


def test_weights_must_fit_exactly(cache: TemplateCache) -> None:
    player = agent()

    def fresh() -> tuple[Any, Any]:
        model = cache.get(player.network.config, player.policy)
        weights = model.graph.initializer
        return model, next(one for one in weights if one.name.endswith("project.weight"))

    missing, weight = fresh()
    missing.graph.initializer.remove(weight)
    extra, _ = fresh()
    extra.graph.initializer.add(name="agent.surprise")
    for model in (missing, extra):
        with pytest.raises(ExportError, match="missing or unknown"):
            put_weights(model, player)
    turned, weight = fresh()
    weight.dims.insert(0, 1)
    with pytest.raises(ExportError, match="has the shape"):
        put_weights(turned, player)
    with pytest.raises(ExportError, match="missing or unknown"):
        put_weights(cache.get(player.network.config, player.policy), agent(blocks=2))


def test_a_wrong_file_is_noticed(cache: TemplateCache, tmp_path: Path) -> None:
    player, other = agent(seed=1), agent(seed=2)
    write_agent(player, about(), tmp_path / "a.onnx", cache)
    data = (tmp_path / "a.onnx").read_bytes()
    compare(player, data)
    with pytest.raises(ExportError, match="differs by"):
        compare(other, data)


def test_differences_beyond_the_limits_are_errors() -> None:
    legal = np.array([[True, True, False]])
    expected, best = np.array([[0.5, 0.4999, 0.0]], np.float32), np.array([0])

    def check(q: Any, action: int) -> None:
        require_close(expected, best, np.array([q], np.float32), np.array([action]), legal)

    check([0.5, 0.4999, 0], 0)
    with pytest.raises(ExportError, match="another action"):
        check([0.5, 0.4999, 0], 1)
    expected[0, 1] = 0.499999  # So close that another order of a sum decides.
    check([0.499999, 0.5, 0], 1)
    with pytest.raises(ExportError, match="not legal"):
        check([0.5, 0.499999, 0], 2)
    with pytest.raises(ExportError, match="differs by"):
        check([0.50002, 0.499999, 0], 0)
    with pytest.raises(ExportError, match="not finite"):
        check([0.5, np.nan, 0], 0)


@pytest.mark.parametrize("name", ["compare", "write_whole"])
def test_a_failure_leaves_the_earlier_file(
    name: str, cache: TemplateCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.onnx"
    write_agent(agent(seed=1), about(), path, cache)
    before = path.read_bytes()
    if name == "compare":
        monkeypatch.setattr(files, "VALUE_LIMIT", -1.0)
        expected: type[BaseException] = ExportError
    else:

        def interrupted(*_: Any) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr("os.replace", interrupted)
        expected = KeyboardInterrupt
    with pytest.raises(expected):
        write_agent(agent(seed=2), about(), path, cache)
    assert path.read_bytes() == before
    assert [one.name for one in tmp_path.iterdir()] == ["a.onnx"]
