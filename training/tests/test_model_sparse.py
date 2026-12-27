"""Entmax-1.5 against an independent definition, and where the networks use it."""

import copy
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from model_cases import SQUARE, ordinary  # noqa: E402
from mutants import mutant  # noqa: E402
from rinchess_rl.model import (  # noqa: E402
    ModelConfig,
    build_model,
    parameter_count,
    prepare,
    preset,
)
from rinchess_rl.model import sparse as sparse_module  # noqa: E402
from rinchess_rl.model.diagnostics import probe_loss  # noqa: E402
from rinchess_rl.model.layers import CrossAttention, Read, attend, split_heads  # noqa: E402
from rinchess_rl.model.sparse import attend_sparsely, entmax15  # noqa: E402
from test_model_devices import DEVICES  # noqa: E402

TINY = preset("tiny")
SPATIAL = preset("tiny", inspection="entmax15")


def oracle(logits: Any) -> Any:
    """Return the weights of one row in FP64, by bisection for tau and nothing else."""
    shifted = [(one - max(logits.tolist())) / 2 for one in logits.double().tolist()]
    low, high = -1.0, 0.0
    for _ in range(200):
        middle = (low + high) / 2
        if sum(max(one - middle, 0.0) ** 2 for one in shifted) > 1:
            low = middle
        else:
            high = middle
    return torch.tensor([max(one - low, 0.0) ** 2 for one in shifted], dtype=torch.float64)


def cases() -> dict[str, Any]:
    generator = torch.Generator().manual_seed(0)
    random = {
        f"normal, scale {scale}": scale * torch.randn(64, generator=generator, dtype=torch.float64)
        for scale in (0.01, 0.1, 0.3, 1.0, 3.0, 30.0)
    }
    tied = torch.full((64,), -3.0, dtype=torch.float64)
    tied[[3, 17, 60]] = 1.25
    gaps = torch.zeros(64, dtype=torch.float64)
    gaps[1::2] = -1e6
    # The second one leaves the support exactly at a gap of 2.
    edge = torch.full((64,), -50.0, dtype=torch.float64)
    edge[0], edge[1] = 0.0, -2.0
    return random | {
        "uniform": torch.zeros(64, dtype=torch.float64),
        "tied maxima": tied,
        "large gaps": gaps,
        "single": torch.arange(64, dtype=torch.float64) * 5,
        "shifted up": random["normal, scale 1.0"] + 1000,
        "shifted down": random["normal, scale 1.0"] - 1000,
        "at the boundary": edge,
        "just inside": edge + torch.eye(64, dtype=torch.float64)[1] * 1e-3,
        "just outside": edge - torch.eye(64, dtype=torch.float64)[1] * 1e-3,
    }


@pytest.mark.parametrize("name", cases())
@pytest.mark.parametrize("device", DEVICES)
def test_the_weights_are_those_of_the_oracle(device: str, name: str) -> None:
    logits = cases()[name]
    expected = oracle(logits)
    found = entmax15(logits.float().to(device))
    assert found.device.type == device
    # A shift by 1000 already costs FP32 about 6e-5 in the logits.
    tolerance = 1e-4 if "shifted" in name else 2e-6
    torch.testing.assert_close(found.cpu().double(), expected, rtol=0, atol=tolerance)
    assert abs(float(found.sum()) - 1) < 1e-5
    if device == "cpu":
        exact = entmax15(logits)
        torch.testing.assert_close(exact, expected, rtol=0, atol=1e-12)
        assert ((exact > 0) == (expected > 1e-20)).all()


def test_the_convention_is_fixed_by_two_rows() -> None:
    rows = torch.tensor([[0.0, 0.0], [0.0, -2.0], [7.0, 5.0], [0.0, -1.0]])
    found = entmax15(rows)
    torch.testing.assert_close(found[0], torch.tensor([0.5, 0.5]), rtol=0, atol=1e-7)
    assert found[1:3].tolist() == [[1.0, 0.0], [1.0, 0.0]]
    # x = (0, -1/2): (1/4 + r)^2 + (r - 1/4)^2 = 1 with r^2 = 7/16.
    root = 0.4375**0.5
    expected = torch.tensor([(root + 0.25) ** 2, (root - 0.25) ** 2])
    torch.testing.assert_close(found[3], expected)


def test_rows_do_not_depend_on_each_other() -> None:
    rows = torch.stack([one.float() for one in cases().values()])
    assert torch.equal(entmax15(rows), torch.stack([entmax15(row) for row in rows]))
    assert torch.equal(entmax15(rows[:, None]), entmax15(rows)[:, None])


def numeric(logits: Any, weight: Any, step: float = 1e-6) -> Any:
    """Return the gradient of ``weight @ p`` by central differences of the oracle."""
    found = []
    for index in range(len(logits)):
        change = torch.zeros_like(logits)
        change[index] = step
        difference = oracle(logits + change) - oracle(logits - change)
        found.append(float(weight @ difference) / (2 * step))
    return torch.tensor(found, dtype=torch.float64)


SMOOTH = ("normal, scale 0.1", "normal, scale 1.0", "normal, scale 3.0", "uniform", "tied maxima")


def analytic(function: Any, logits: Any, weight: Any) -> Any:
    logits = logits.clone().requires_grad_()
    (function(logits) @ weight).backward()
    return logits.grad


@pytest.mark.parametrize("name", SMOOTH)
def test_the_gradient_is_that_of_the_definition(name: str) -> None:
    logits = cases()[name]
    weight = torch.randn(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    found = analytic(entmax15, logits, weight)
    torch.testing.assert_close(found, numeric(logits, weight), rtol=0, atol=1e-6)
    assert abs(float(found.sum())) < 1e-12  # A shift of all logits changes nothing.
    assert not found[oracle(logits) == 0].any()


@pytest.mark.parametrize("name", cases())
@pytest.mark.parametrize("device", DEVICES)
def test_gradients_are_finite_everywhere(device: str, name: str) -> None:
    logits = cases()[name].float().to(device).requires_grad_()
    entmax15(logits)[..., 1].sum().backward()  # type: ignore[no-untyped-call]
    assert logits.grad is not None
    assert logits.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("value", [torch.nan, torch.inf])
def test_what_is_not_a_number_stays_visible(value: float, device: str) -> None:
    logits = torch.zeros(2, 64)
    logits[0, 5] = value
    found = entmax15(logits.to(device)).cpu()
    assert found[0].isnan().any()
    assert found[1].isfinite().all()


def test_deliberate_errors_are_found() -> None:
    logits = cases()["normal, scale 1.0"]
    weight = torch.randn(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    expected = numeric(logits, weight)

    def detached(z: Any) -> Any:
        """Treat tau as a constant, as automatic differentiation of a detached one would."""
        shifted = (z - z.amax(dim=-1, keepdim=True)) / 2
        return (shifted - sparse_module.threshold(shifted).detach()).clamp(min=0).square()

    torch.testing.assert_close(detached(logits), entmax15(logits))  # The same values ...
    assert (analytic(detached, logits, weight) - expected).abs().max() > 1e-2  # ... only.
    wrong = mutant(sparse_module, "keepdim=True)) / 2", "keepdim=True))")
    assert (wrong.entmax15(logits) - oracle(logits)).abs().max() > 1e-2
    # Numbers at the bound have no weight, and choosing them costs precision.
    loose = mutant(sparse_module, " & (ordered > -1)", "")
    row = cases()["single"].float()
    assert (loose.entmax15(row).double() - oracle(row)).abs().max() > 2e-6


def reading(is_sparse: bool) -> tuple[Any, Any, Any, Any]:
    torch.manual_seed(0)
    read = Read(16, 8, 16, 4, is_sparse)
    generator = torch.Generator().manual_seed(2)
    query, tokens = torch.randn(2, 3, 16, generator=generator), torch.randn(2, 64, 8)
    return read, query, tokens, torch.randn(2, 4, 3, 64, generator=generator)


def test_attention_uses_all_logits_and_the_value_layer() -> None:
    read, query, tokens, bias = reading(is_sparse=True)
    heads = split_heads(read.query(query), 4).double()
    key, value = (part.double() for part in read.source(tokens))
    expected = torch.zeros(2, 4, 3, 4, dtype=torch.float64)
    for b in range(2):
        for h in range(4):
            for n in range(3):
                logits = torch.stack([heads[b, h, n] @ key[b, h, j] / 2 for j in range(64)])
                expected[b, h, n] = oracle(logits + bias[b, h, n]) @ value[b, h]
    found = read(query, tokens, None, bias)
    torch.testing.assert_close(
        found.double(), expected.transpose(1, 2).flatten(2), rtol=0, atol=1e-5
    )
    without = read(query, tokens, None, None)
    assert (without - found).abs().max() > 1e-3
    with pytest.raises(ValueError, match="all tokens exist"):
        read(query, tokens, torch.ones(2, 64, dtype=torch.bool), bias)


def test_gradients_reach_queries_keys_values_and_the_bias() -> None:
    generator = torch.Generator().manual_seed(3)
    parts = [
        torch.randn(1, 2, n, 4, generator=generator, dtype=torch.float64).requires_grad_()
        for n in (3, 8, 8)
    ]
    bias = torch.randn(1, 2, 3, 8, generator=generator, dtype=torch.float64).requires_grad_()
    assert torch.autograd.gradcheck(attend_sparsely, (*parts, bias), eps=1e-7, atol=1e-5)


def test_the_usual_attention_is_the_one_of_earlier_versions() -> None:
    read, query, tokens, bias = reading(is_sparse=False)
    key, value = read.source(tokens)
    expected = attend(split_heads(read.query(query), 4), key, value, None, bias)
    assert torch.equal(read(query, tokens, None, bias), expected.transpose(1, 2).flatten(2))


def test_only_the_inspection_of_squares_is_sparse() -> None:
    network = build_model(SPATIAL, seed=0)
    sparse = {name for name, module in network.named_modules() if getattr(module, "is_sparse", 0)}
    assert sparse == {f"blocks.{index}.inspection.attention" for index in range(3)}
    usual = build_model(TINY, seed=0)
    assert not any(getattr(module, "is_sparse", False) for module in usual.modules())
    assert parameter_count(network) == parameter_count(usual)
    for one, two in zip(network.parameters(), usual.parameters(), strict=True):
        assert torch.equal(one, two)


@pytest.mark.parametrize(
    "config", [SPATIAL, preset("tiny", gated_sum="plain")], ids=["entmax15", "plain"]
)
def test_a_changed_network_works_like_every_other_one(config: ModelConfig) -> None:
    _, observation = ordinary()
    network = build_model(config, seed=0)
    inputs = prepare(observation, config, perspective="actor")
    q = network(inputs)
    assert not torch.equal(q, build_model(TINY, seed=0)(inputs))
    probe_loss(q, inputs.legal_mask).backward()  # type: ignore[no-untyped-call]
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.isfinite().all(), name
        assert parameter.grad.any(), name
    # A copy keeps the change, like the target network of a learner.
    assert torch.equal(copy.deepcopy(network)(inputs), q)
    # Boards alone, without the padding of others, get the same values.
    for index in range(len(q)):
        width = int(observation.action_count[index])
        alone = prepare(_row(observation, index), config, perspective="actor")
        torch.testing.assert_close(network(alone)[0], q[index, :width], rtol=0, atol=2e-5)
    saving = build_model(config.replace(checkpoint=True), seed=0)
    probe_loss(saving(inputs), inputs.legal_mask).backward()  # type: ignore[no-untyped-call]
    for one, two in zip(saving.parameters(), network.parameters(), strict=True):
        assert one.grad is not None
        assert two.grad is not None
        torch.testing.assert_close(one.grad, two.grad, rtol=1e-4, atol=1e-6)


def _row(observation: Any, index: int) -> Any:
    from model_cases import rows

    return rows(observation, [index])


def test_a_missing_bias_is_found() -> None:
    wrong = mutant(sparse_module, "bias is None else logits + bias", "bias is None else logits")
    read, query, tokens, bias = reading(is_sparse=True)
    key, value = read.source(tokens)
    heads = split_heads(read.query(query), 4)
    right = attend_sparsely(heads, key, value, bias)
    assert (wrong.attend_sparsely(heads, key, value, bias) - right).abs().max() > 1e-3


def test_impossible_changes_are_errors() -> None:
    with pytest.raises(ValueError, match="gated influence, which is off"):
        preset("tiny", gated_influence=False, gated_sum="plain")
    with pytest.raises(ValueError, match="no pieces"):
        preset("tiny", **SQUARE, inspection="entmax15")
    for name in ("gated_sum", "inspection"):
        with pytest.raises(ValueError, match=name):
            preset("tiny", **{name: "other"})
    assert isinstance(CrossAttention(8, 8, 8, 2, 1).attention, Read)


def test_configurations_show_what_changed_and_nothing_else() -> None:
    names = {"gated_sum", "inspection"}
    assert not names & TINY.to_dict().keys()  # As in files of earlier versions.
    assert ModelConfig.from_dict(TINY.to_dict()) == TINY
    for config, name in ((SPATIAL, "inspection"), (preset("tiny", gated_sum="plain"), "gated_sum")):
        values = config.to_dict()
        assert names & values.keys() == {name}
        assert ModelConfig.from_dict(values) == config
    assert names <= TINY.resolved().keys()
    square = preset("tiny", **SQUARE).resolved()
    assert square["gated_sum"] is square["inspection"] is None
