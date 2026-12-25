"""All planned comparisons run, and nothing in them is dead."""

import re
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from model_cases import ordinary, with_empty_rows  # noqa: E402
from rinchess_rl.model import (  # noqa: E402
    EXPERIMENTS,
    ModelConfig,
    ablation,
    all_ablations,
    build_model,
    diagnose,
    load_model,
    parameter_count,
    prepare,
    preset,
    save_model,
)
from rinchess_rl.model.diagnostics import probe_loss  # noqa: E402

VARIANTS = all_ablations("tiny")


@pytest.fixture(params=list(VARIANTS.values()), ids=list(VARIANTS))
def config(request: pytest.FixtureRequest) -> ModelConfig:
    found: ModelConfig = request.param
    return found


def test_all_experiments_exist() -> None:
    assert list(EXPERIMENTS) == [f"A{number}" for number in range(12)]
    assert all_ablations().keys() == VARIANTS.keys()
    assert VARIANTS["A5/feedback"] == preset("tiny")


def differing(first: ModelConfig, second: ModelConfig) -> set[str]:
    one, two = first.to_dict(), second.to_dict()
    return {name for name in one if one[name] != two[name]}


def test_variants_differ_only_in_what_is_compared() -> None:
    def options(experiment: str, first: str, second: str) -> set[str]:
        return differing(ablation(experiment, first), ablation(experiment, second))

    baseline = differing(ablation("A0", "squares"), ablation("A1", "pieces-and-space"))
    assert baseline == {"backbone", "gated_influence"}
    assert options("A2", "bias-off", "full") == {"explicit_bias"}
    assert options("A3", "no-edges", "nodes") == {"dynamic_edges", "edge_nodes"}
    assert options("A4", "nodes", "nodes+composition") == {"edge_composition"}
    assert options("A5", "reads", "feedback") == {"global_feedback", "edge_feedback"}
    assert options("A6", "K=1", "K=8") == {"global_tokens"}
    assert options("A7", "file+rank", "file+rank+geometry") == {"geometry_mlp"}
    assert options("A8", "unified", "separate") == {"influence_heads"}
    assert options("A9", "softmax", "softmax+gates") == {"gated_influence"}
    assert options("A10", "direct", "relational") == {"decoder"}
    assert options("A10", "relational-pooled-edges", "relational") == {"edge_access"}
    assert options("A11", "standard", "dueling") == {"head"}


def test_everything_that_is_enabled_works(config: ModelConfig) -> None:
    inputs = prepare(ordinary()[1], config, perspective="actor")
    reports = diagnose(build_model(config, seed=0), inputs)
    sick = {name for name, report in reports.items() if not report.is_healthy}
    if config.global_tokens == 1:
        # A softmax over one token is always 1, whatever is asked of it. So exactly the
        # queries and keys of attention to the global tokens get no gradient.
        reads = r"\w*(feedback|exchange)\.(norm|attention\.query|attention\.source\.key)"
        reads += r"|reads\.globals\.(query|source\.key)|pool(\.read\.(query|source\.key))?"
        assert sick == {name for name in reports if re.search(rf"\.({reads})$", name)}
        model = build_model(config, seed=0)
        probe_loss(model(inputs), inputs.legal_mask).backward()  # type: ignore[no-untyped-call]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    else:
        assert not sick


def test_features_that_are_excluded_cannot_leak() -> None:
    inputs = prepare(ordinary()[1], VARIANTS["A2/full"], perspective="actor")
    for name, channels in {"tokens": 0, "attacks": 1, "geometry": 12}.items():
        config = VARIANTS[f"A2/{name}"]
        prepared = prepare(ordinary()[1], config, perspective="actor")
        relations = prepared.piece_to_square
        assert (0 if relations is None else relations.shape[-1]) == channels
        model = build_model(config, seed=0)
        has_geometry = any("squares.geometry" in n for n, _ in model.named_parameters())
        assert has_geometry == (name == "geometry")
    assert inputs.piece_to_square is not None


def test_a_file_restores_the_network(config: ModelConfig, tmp_path: Path) -> None:
    model = build_model(config, seed=3).eval()
    save_model(model, tmp_path / "model.pt")
    torch.manual_seed(99)
    restored = load_model(tmp_path / "model.pt").eval()
    assert restored.config == config
    inputs = prepare(with_empty_rows(), config, perspective="actor")
    assert torch.equal(model(inputs), restored(inputs))


def test_a_file_for_another_contract_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    save_model(build_model(preset("tiny"), seed=0), path)
    state = torch.load(path, weights_only=True)
    torch.save({**state, "contract": 0}, path)
    with pytest.raises(ValueError, match="contract"):
        load_model(path)


@pytest.mark.parametrize("name", ["small", "base"])
def test_larger_presets_run(name: str) -> None:
    config = preset(name)
    model = build_model(config, seed=0).eval()
    with torch.no_grad():
        q = model(prepare(with_empty_rows(), config, perspective="actor"))
    assert torch.isfinite(q).all()
    assert q[0].any()


def test_diagnostics_find_dead_and_infinite_layers() -> None:
    config = preset("tiny")
    model: Any = build_model(config, seed=0)
    inputs = prepare(ordinary()[1], config, perspective="actor")
    before = {name: p.clone() for name, p in model.named_parameters()}
    reports = diagnose(model, inputs)
    assert sum(report.parameters for report in reports.values()) == parameter_count(model)
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())
    with torch.no_grad():
        model.blocks[0].influence.output.weight.zero_()
    reports = diagnose(model, inputs)
    # Nothing behind a closed door gets a gradient.
    assert not reports["blocks.0.influence.value"].is_healthy
    assert reports["blocks.1.influence.value"].is_healthy
    with torch.no_grad():
        model.context.numbers.weight.fill_(torch.inf)
    assert not diagnose(model, inputs)["context.numbers"].is_healthy


def test_the_probe_ignores_padding() -> None:
    q = torch.tensor([[1.0, 2.0, 50.0]])
    legal = torch.tensor([[True, True, False]])
    assert probe_loss(q, legal).item() == (1 * 1 + 2 * 2) / 2
