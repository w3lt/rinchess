"""How pieces influence squares, and how the global tokens feed back."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from model_cases import SQUARE, ordinary  # noqa: E402
from rinchess_rl.model import ModelConfig, build_model, parameter_count, prepare, preset  # noqa: E402
from rinchess_rl.model.influence import Influence, gated_sum, side_masks  # noqa: E402
from rinchess_rl.model.layers import attend, initialize  # noqa: E402

DIRECT = preset("tiny", decoder="direct")
ALLOCATIONS = [(8, 0, 0), (4, 2, 2), (0, 4, 4)]


def created(config: ModelConfig = DIRECT) -> Any:
    torch.manual_seed(0)
    network = Influence(config)
    initialize(network)
    return network


def example() -> tuple[Any, Any, Any, Any]:
    """Return squares, five pieces, their codes, and relations. Board 1 has no opponent."""
    generator = torch.Generator().manual_seed(1)
    codes = torch.tensor([[1, 6, 7, 12, 0], [1, 6, 0, 0, 0], [0] * 5])
    return (
        torch.randn(3, 64, 32, generator=generator),
        torch.randn(3, 5, 64, generator=generator),
        codes,
        torch.randn(3, 5, 64, 18, generator=generator),
    )


def test_attention_agrees_with_its_definition() -> None:
    generator = torch.Generator().manual_seed(0)
    query, key, value = (torch.randn(2, 3, n, 4, generator=generator) for n in (5, 6, 6))
    bias = torch.randn(2, 3, 5, 6, generator=generator)
    mask = torch.rand(2, 1, 1, 6, generator=generator) > 0.4
    logits = query @ key.transpose(2, 3) / 2 + bias
    weights = logits.exp() * mask
    expected = weights / weights.sum(-1, keepdim=True) @ value
    torch.testing.assert_close(attend(query, key, value, mask, bias), expected)
    nothing = torch.zeros_like(mask)
    assert not attend(query, key, value, nothing, bias).any()
    assert not attend(query, key, value, nothing).any()


def test_gradients_of_empty_groups_are_zero() -> None:
    query, key, value = (torch.randn(1, 2, n, 4, requires_grad=True) for n in (5, 6, 6))
    mask = torch.zeros(1, 1, 1, 6, dtype=torch.bool)
    attend(query, key, value, mask, torch.zeros(1, 2, 5, 6)).sum().backward()  # type: ignore[no-untyped-call]
    for tensor in (query, key, value):
        assert tensor.grad is not None
        assert not tensor.grad.any()


def test_a_gated_sum_knows_the_number_of_pieces() -> None:
    value = torch.ones(1, 1, 9, 2)
    logits = torch.full((1, 1, 3, 9), 0.7)
    gate = torch.tensor(0.7).sigmoid()
    for count in (0, 1, 4, 9):
        mask = (torch.arange(9) < count)[None, None, None]
        found = gated_sum(logits, value, mask)
        torch.testing.assert_close(found, (gate * count**0.5).expand(1, 1, 3, 2))
        # The softmax returns the same for any number of equal pieces.
        softmax = attend(torch.ones(1, 1, 3, 2), value, value, mask)
        torch.testing.assert_close(softmax, torch.full((1, 1, 3, 2), float(count > 0)))


def test_sides_come_from_the_codes() -> None:
    codes = torch.tensor([[1, 6, 7, 12, 0]])
    masks = side_masks(codes, codes > 0)[0].int().tolist()
    assert masks == [[1, 1, 1, 1, 0], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0]]


@pytest.mark.parametrize("gated", [True, False])
@pytest.mark.parametrize("allocation", ALLOCATIONS)
def test_every_allocation_keeps_the_width(allocation: tuple[int, int, int], gated: bool) -> None:
    influence = created(DIRECT.replace(influence_heads=allocation, gated_influence=gated))
    squares, pieces, codes, relations = example()
    found = influence(squares, pieces, side_masks(codes, codes > 0), relations)
    assert found.shape == (3, 64, 32)
    assert torch.isfinite(found).all()
    assert found[:2].any()
    # A board without pieces is only the bias of the output layer, which starts at zero.
    assert not found[2].any()


def test_paired_heads_share_everything_but_the_mask() -> None:
    influence = created(DIRECT.replace(influence_heads=(0, 4, 4)))
    fused: list[Any] = []
    influence.output.register_forward_pre_hook(lambda _, args: fused.append(args[0]))
    squares, pieces, codes, relations = example()
    other_side = torch.where(codes > 6, codes - 6, codes + 6) * (codes > 0)
    influence(squares, pieces, side_masks(codes, codes > 0), relations)
    influence(squares, pieces, side_masks(other_side, codes > 0), relations)
    # Exchanging the players exchanges the heads: [relative own, opposing, gated own, opposing].
    first, second = (values.chunk(4, dim=-1) for values in fused)
    for mine, theirs in [(0, 1), (1, 0), (2, 3), (3, 2)]:
        torch.testing.assert_close(first[mine], second[theirs])
    assert not torch.allclose(first[0], first[1])
    # Board 1 has no opposing pieces, so those heads are zero before the output layer.
    assert not first[1][1].any()
    assert not first[3][1].any()
    assert first[0][1].any()


def test_ties_reduce_the_number_of_parameters() -> None:
    counts = [
        parameter_count(created(DIRECT.replace(influence_heads=allocation)))
        for allocation in ALLOCATIONS
    ]
    assert counts[0] > counts[1] > counts[2]


def test_heads_see_only_their_side() -> None:
    influence = created()
    fused: list[Any] = []
    influence.output.register_forward_pre_hook(lambda _, args: fused.append(args[0]))
    squares, pieces, codes, relations = example()
    groups = side_masks(codes, codes > 0)
    influence(squares, pieces, groups, relations)
    changed = pieces.clone()
    changed[0, 2] += 1  # An opposing pawn.
    influence(squares, changed, groups, relations)
    # Four heads of width 4 see everyone, two see own, and two see opposing pieces.
    for start in (0, 32):
        before, after = (values[0, :, start : start + 32] for values in fused)
        assert not torch.allclose(before[:, :16], after[:, :16])
        assert torch.equal(before[:, 16:24], after[:, 16:24])
        assert not torch.allclose(before[:, 24:], after[:, 24:])


@pytest.mark.parametrize("backbone", ["relational", "square"])
def test_switching_feedback_off_removes_all_ways_back(backbone: str) -> None:
    base = DIRECT if backbone == "relational" else preset("tiny", **SQUARE)
    off = base.replace(global_feedback=False, edge_feedback=False)
    model = build_model(off, seed=0)
    assert not [name for name, _ in model.named_parameters() if "feedback" in name]
    inputs = prepare(ordinary()[1], off, perspective="actor")
    states: list[Any] = []
    for context in (inputs.context, torch.zeros_like(inputs.context)):
        streams = model.encode(inputs)
        tokens = model.context(context)
        streams = type(streams)(
            streams.board, streams.squares, tokens, streams.pieces, streams.edges
        )
        for block in model.blocks:
            streams = block(streams, inputs)
        states.append(streams)
    # The global tokens differ, but nothing that reaches them does.
    assert not torch.allclose(states[0].globals, states[1].globals)
    assert torch.equal(states[0].squares, states[1].squares)
    if backbone == "relational":
        assert torch.equal(states[0].pieces, states[1].pieces)
        assert torch.equal(states[0].edges, states[1].edges)


@pytest.mark.parametrize("tokens", [1, 4, 8])
def test_any_number_of_global_tokens(tokens: int) -> None:
    config = DIRECT.replace(global_tokens=tokens)
    model = build_model(config, seed=0)
    inputs = prepare(ordinary()[1], config, perspective="actor")
    assert model.encode(inputs).globals.shape == (8, tokens, 64)
    assert torch.isfinite(model(inputs)).all()
