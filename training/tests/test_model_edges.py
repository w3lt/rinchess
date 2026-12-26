"""The states of ordered pairs of pieces."""

from typing import Any

import pytest

torch = pytest.importorskip("torch")

from model_cases import ordinary  # noqa: E402
from rinchess_rl.model import ModelConfig, build_model, parameter_count, prepare, preset  # noqa: E402
from rinchess_rl.model.backbone import PairBias  # noqa: E402
from rinchess_rl.model.edges import Composition, EdgeUpdate, compose, pair_mask  # noqa: E402
from rinchess_rl.model.layers import initialize  # noqa: E402

TINY = preset("tiny")
MASK = torch.tensor([[True] * 4, [True, True, False, False], [False] * 4])


def random_pairs(seed: int, width: int = 8) -> Any:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(3, 4, 4, width, generator=generator) * pair_mask(MASK)


def created(module: Any, config: ModelConfig = TINY) -> Any:
    torch.manual_seed(0)
    network = module(config)
    initialize(network)
    return network


def reference(first: Any, second: Any, counts: list[int]) -> Any:
    """Follow the definition, one number at a time."""
    batch, pieces, _, width = first.shape
    boards = []
    for b in range(batch):
        numbers = []
        for i in range(pieces):
            for j in range(pieces):
                for c in range(width):
                    terms = [first[b, i, k, c] * second[b, k, j, c] for k in range(pieces)]
                    numbers.append(sum(terms) / max(1, counts[b]) ** 0.5)
        boards.append(torch.stack(numbers).view(pieces, pieces, width))
    return torch.stack(boards)


def test_composition_agrees_with_its_definition() -> None:
    left, right = random_pairs(1), random_pairs(2)
    weight = random_pairs(3)
    results = []
    for function in (
        lambda a, b: compose(a, b, MASK.sum(1)),
        lambda a, b: reference(a, b, [4, 2, 0]),
    ):
        a, b = left.clone().requires_grad_(), right.clone().requires_grad_()
        found = function(a, b)
        (found * weight).sum().backward()
        results.append((found.detach(), a.grad, b.grad))
    for found, expected in zip(*results, strict=True):
        torch.testing.assert_close(found, expected)
    # The pairs are directed: exchanging the operands is something else.
    assert not torch.allclose(compose(left, right, MASK.sum(1)), compose(right, left, MASK.sum(1)))


def test_composition_follows_the_direction() -> None:
    # Only 0 -> 1 and 1 -> 2 exist, so only 0 -> 2 can follow.
    first, second = torch.zeros(1, 4, 4, 1), torch.zeros(1, 4, 4, 1)
    first[0, 0, 1] = 3
    second[0, 1, 2] = 5
    found = compose(first, second, torch.tensor([4]))
    expected = torch.zeros(1, 4, 4, 1)
    expected[0, 0, 2] = 15 / 2
    torch.testing.assert_close(found, expected)
    assert not compose(second, first, torch.tensor([4])).any()


def test_padding_never_takes_part() -> None:
    update = created(EdgeUpdate)
    edges, pieces, tokens = random_pairs(4), torch.randn(3, 4, 64), torch.randn(3, 4, 64)
    expected = update(edges, pieces, tokens, MASK)
    noise = torch.where(pair_mask(MASK), edges, 100.0)
    noisy_pieces = torch.where(MASK[..., None], pieces, -100.0)
    found = update(noise, noisy_pieces, tokens, MASK)
    torch.testing.assert_close(found, expected, rtol=0, atol=0)
    assert not found[~pair_mask(MASK)[..., 0]].any()
    composition = created(Composition)
    torch.testing.assert_close(
        composition(noise, MASK)[1, :2, :2], composition(edges, MASK)[1, :2, :2]
    )


@pytest.mark.parametrize("off", ["edge_nodes", "edge_composition", "edge_feedback"])
def test_each_change_has_its_own_switch(off: str) -> None:
    config = TINY.replace(**{off: False})
    full, partial = created(EdgeUpdate), created(EdgeUpdate, config)
    part = {"edge_nodes": "nodes", "edge_composition": "composition", "edge_feedback": "feedback"}[
        off
    ]
    assert getattr(partial, part) is None
    names = {name for name, _ in full.named_parameters()}
    kept = {name for name, _ in partial.named_parameters()}
    assert names - kept == {name for name in names if name.startswith(part)}
    # With the same parameters, the difference is exactly the missing change.
    partial.load_state_dict(full.state_dict(), strict=False)
    edges, pieces, tokens = random_pairs(4), torch.randn(3, 4, 64), torch.randn(3, 4, 64)
    difference = full(edges, pieces, tokens, MASK) - partial(edges, pieces, tokens, MASK)
    normalized = full.norm(edges)
    change = {
        "nodes": lambda: full.nodes(normalized, pieces),
        "composition": lambda: full.composition(normalized, MASK),
        "feedback": lambda: full.feedback(edges.flatten(1, 2), tokens, None).view_as(edges),
    }[part]() * pair_mask(MASK)
    assert change.any()
    torch.testing.assert_close(difference, change, atol=1e-6, rtol=1e-4)


def test_pairs_see_the_state_before_their_block() -> None:
    config = preset("tiny", influence_heads=(8, 0, 0), gated_influence=False, decoder="direct")
    model: Any = build_model(config, seed=0).eval()
    inputs = prepare(ordinary()[1], config, perspective="actor")
    seen: list[tuple[Any, ...]] = []
    states: list[Any] = [model.encode(inputs)]
    handles = []
    for block in model.blocks:
        handles.append(
            block.edge_update.register_forward_pre_hook(lambda _, args: seen.append(args))
        )
        handles.append(block.register_forward_hook(lambda _m, _a, output: states.append(output)))
    model(inputs)
    for handle in handles:
        handle.remove()
    assert len(seen) == config.blocks
    for (edges, pieces, tokens, _), before in zip(seen, states[:-1], strict=True):
        assert torch.equal(edges, before.edges)
        assert torch.equal(pieces, before.pieces)
        assert torch.equal(tokens, before.globals)


def test_an_attacker_is_told_from_its_target() -> None:
    # Swapping the direction of all pairs changes the bias of attention.
    torch.manual_seed(0)
    bias = PairBias(8, 8)
    pairs = random_pairs(5)
    straight, turned = bias(pairs), bias(pairs.transpose(1, 2))
    torch.testing.assert_close(
        straight[:, :, 0, 1], (bias.project(pairs)[:, 0, 1, :8] + bias.project(pairs)[:, 1, 0, 8:])
    )
    assert not torch.allclose(straight, turned)


def test_without_states_nothing_of_them_remains() -> None:
    options: dict[str, Any] = {
        "influence_heads": (8, 0, 0),
        "gated_influence": False,
        "decoder": "direct",
    }
    off = dict.fromkeys(("dynamic_edges", "edge_nodes", "edge_composition", "edge_feedback"), False)
    with_edges = build_model(preset("tiny", **options), seed=0)
    without = build_model(preset("tiny", **options, **off), seed=0)
    assert not [name for name, _ in without.named_parameters() if "edge" in name]
    inputs = prepare(ordinary()[1], without.config, perspective="actor")
    assert without.encode(inputs).edges is None
    # The explicit features still reach attention.
    assert any("piece_bias" in name for name, _ in without.named_parameters())
    assert parameter_count(without) < parameter_count(with_edges)
