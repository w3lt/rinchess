"""All planned comparisons run, and nothing in them is dead."""

import math
import re
from collections.abc import Mapping
from dataclasses import replace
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
from rinchess_rl.model.diagnostics import LayerReport, probe_loss  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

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
    control = ablation("A1", "pieces-and-space-softmax")
    assert differing(ablation("A0", "squares"), control) == {"backbone"}
    assert options("A1", "pieces-and-space", "pieces-and-space-softmax") == {"gated_influence"}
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


def without_influence(reports: Mapping[str, LayerReport], config: ModelConfig) -> set[str]:
    """Return the modules that cannot change any result, whatever their parameters are.

    A softmax over one token is always 1, whatever is asked of it. So with one global token
    these are exactly the queries and keys of attention to the global tokens.
    """
    if config.global_tokens > 1:
        return set()
    reads = r"\w*(feedback|exchange)\.(norm|attention\.query|attention\.source\.key)"
    reads += r"|reads\.globals\.(query|source\.key)|pool(\.read\.(query|source\.key))?"
    return {name for name in reports if re.search(rf"\.({reads})$", name)}


def rounding_of(reports: Mapping[str, LayerReport]) -> float:
    """Return one unit of rounding of the gradient of all parameters together.

    The derivative of a softmax over one token is a difference of equal numbers. Some
    kernels of PyTorch round them differently, depending on the processor and the width of a
    head, so instead of 0 a few billionths of the complete gradient can remain.
    """
    norms = [r.gradient_norm for r in reports.values() if math.isfinite(r.gradient_norm)]
    return float(torch.finfo(torch.float32).eps) * math.hypot(*norms)


def wrong_modules(reports: Mapping[str, LayerReport], inactive: set[str]) -> set[str]:
    """Return modules that are dead or infinite, or inactive with more than rounding.

    Rounding is accepted only for ``inactive`` modules. All others must be healthy.
    """
    limit = rounding_of(reports)
    wrong = set()
    for name, report in reports.items():
        if name not in inactive:
            is_right = report.is_healthy
        else:
            numbers = (report.activation_rms, report.activation_max, report.gradient_norm)
            is_right = all(map(math.isfinite, numbers)) and report.gradient_norm <= limit
        if not is_right:
            wrong.add(name)
    return wrong


def test_everything_that_is_enabled_works(config: ModelConfig) -> None:
    inputs = prepare(ordinary()[1], config, perspective="actor")
    reports = diagnose(build_model(config, seed=0), inputs)
    assert not wrong_modules(reports, without_influence(reports, config))


# On the CPU of a Mac, only the wider heads of "small" show rounding. Elsewhere "tiny" does.
@pytest.mark.parametrize("base", ["tiny", "small"])
def test_only_attention_to_a_single_token_is_inactive(base: str) -> None:
    config = ablation("A6", "K=1", base)
    inputs = prepare(ordinary()[1], config, perspective="actor")
    reports = diagnose(build_model(config, seed=0), inputs)
    inactive = without_influence(reports, config)
    assert inactive
    assert not wrong_modules(reports, inactive)
    # The gradients alone lead to the same modules: no other one is that small.
    limit = rounding_of(reports)
    assert {name for name, r in reports.items() if r.gradient_norm <= limit} == inactive
    # Without optimized kernels nothing is rounded, and the gradients are exactly zero.
    with sdpa_kernel(SDPBackend.MATH):
        reports = diagnose(build_model(config, seed=0), inputs)
    assert {name for name, report in reports.items() if not report.is_healthy} == inactive
    assert all(reports[name].gradient_norm == 0 for name in inactive)


@pytest.mark.parametrize(("variant", "is_inactive"), [("K=1", True), ("K=4", False)])
def test_inactive_parameters_do_not_change_values(variant: str, is_inactive: bool) -> None:
    config = ablation("A6", variant, "tiny")
    inputs = prepare(ordinary()[1], config, perspective="actor")
    model = build_model(config, seed=0).eval()
    generator = torch.Generator().manual_seed(1)
    names = without_influence(diagnose(model, inputs), ablation("A6", "K=1", "tiny"))
    with torch.no_grad():
        expected = model(inputs)
        for name in names:
            for parameter in model.get_submodule(name).parameters(recurse=False):
                parameter.copy_(torch.randn(parameter.shape, generator=generator))
        found = model(inputs)
    assert torch.allclose(found, expected, rtol=1e-5, atol=1e-5) == is_inactive


def test_rounding_is_accepted_only_where_nothing_can_be_learned() -> None:
    good = LayerReport(1, 1.0, 1.0, 100.0)
    # The largest remainder that was seen, with PyTorch 2.16.0+cpu on Linux.
    rounded = replace(good, gradient_norm=9.59e-7)
    assert not wrong_modules({"active": good, "inactive": rounded}, {"inactive"})
    assert not wrong_modules(
        {"active": good, "inactive": replace(good, gradient_norm=0.0)}, {"inactive"}
    )
    for bad in (
        replace(good, gradient_norm=1e-3),
        replace(good, gradient_norm=math.nan),
        replace(good, gradient_norm=math.inf),
        replace(good, activation_max=math.inf),
    ):
        assert wrong_modules({"active": good, "inactive": bad}, {"inactive"}) == {"inactive"}
    for bad in (replace(good, gradient_norm=0.0), replace(good, gradient_norm=math.nan)):
        assert wrong_modules({"active": good, "dead": bad}, {"inactive"}) == {"dead"}


def test_a_dead_module_is_found_beside_inactive_ones() -> None:
    config = VARIANTS["A6/K=1"]
    inputs = prepare(ordinary()[1], config, perspective="actor")
    model: Any = build_model(config, seed=0)
    with torch.no_grad():
        model.blocks[0].influence.output.weight.zero_()
    reports = diagnose(model, inputs)
    wrong = wrong_modules(reports, without_influence(reports, config))
    assert "blocks.0.influence.value" in wrong
    assert all(name.startswith("blocks.0.influence.") for name in wrong)


def test_the_softmax_control_has_no_gates() -> None:
    names = {
        variant: {name for name, _ in build_model(config, seed=0).named_parameters()}
        for variant, config in VARIANTS.items()
        if variant.startswith("A1/")
    }
    removed = names["A1/pieces-and-space"] - names["A1/pieces-and-space-softmax"]
    assert names["A1/pieces-and-space-softmax"] < names["A1/pieces-and-space"]
    assert removed
    assert all(".influence.gate_" in name for name in removed)


@pytest.mark.parametrize(
    ("experiment", "variant", "expected"),
    [
        ("A0", "squares", 2_350_402),
        ("A1", "pieces-and-space-softmax", 4_656_298),
        ("A1", "pieces-and-space", 4_774_582),
    ],
)
def test_the_documented_sizes_of_the_first_comparison(
    experiment: str, variant: str, expected: int
) -> None:
    assert parameter_count(build_model(ablation(experiment, variant), seed=0)) == expected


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
