"""The scores of actions."""

from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from model_cases import ordinary, with_empty_rows  # noqa: E402
from rinchess_rl.model import build_model, prepare, preset  # noqa: E402
from rinchess_rl.model.decoder import center, pool_edges  # noqa: E402

LEGAL = torch.tensor([[True, True, True, False], [True, False, False, False], [False] * 4])


def test_advantages_are_centered_over_legal_actions() -> None:
    value = torch.tensor([[0.5], [-2.0], [7.0]])
    advantage = torch.tensor([[1.0, 2.0, 6.0, 99.0], [4.0, 99.0, 99.0, 99.0], [99.0] * 4])
    q = center(value, advantage, LEGAL)
    expected = [[-1.5, -0.5, 3.5, 0.0], [-2.0, 0.0, 0.0, 0.0], [0.0] * 4]
    torch.testing.assert_close(q, torch.tensor(expected))
    # The same number for all legal advantages changes nothing.
    torch.testing.assert_close(center(value, advantage + 3, LEGAL), q)


def test_all_legal_advantages_get_gradients() -> None:
    advantage = torch.randn(3, 4, requires_grad=True)
    q = center(torch.zeros(3, 1), advantage, LEGAL)
    (q[0, 0] - 2 * q[0, 1] + q[1, 0]).backward()  # type: ignore[no-untyped-call]
    assert advantage.grad is not None
    # d(q0 - 2 q1)/dA = (1, -2, 0) + 1/3. A single action has nothing to be compared with.
    expected = torch.tensor([[4 / 3, -5 / 3, 1 / 3, 0.0], [0.0] * 4, [0.0] * 4])
    torch.testing.assert_close(advantage.grad, expected)


@pytest.mark.parametrize("empty", [False, True])
def test_the_value_is_the_mean_of_legal_values(empty: bool) -> None:
    config = preset("tiny")
    observation = with_empty_rows() if empty else ordinary()[1]
    inputs = prepare(observation, config, perspective="actor")
    result = build_model(config, seed=0).evaluate(inputs)
    assert result.value is not None
    assert result.advantage is not None
    count = inputs.legal_mask.sum(1)
    active = count > 0
    mean = result.q.sum(1)[active] / count[active]
    torch.testing.assert_close(mean, result.value[active])
    assert not result.advantage[~inputs.legal_mask].any()


def values_and_gradients(**changes: Any) -> tuple[Any, dict[str, Any]]:
    config = preset("tiny", **changes)
    model = build_model(config, seed=0)
    inputs = prepare(ordinary()[1], config, perspective="actor")
    q = model(inputs)
    # Every action has another weight, so the advantages matter and not only the value.
    weight = torch.randn(q.shape, generator=torch.Generator().manual_seed(0))
    (q * weight).sum().backward()
    return q.detach(), {name: p.grad for name, p in model.named_parameters()}


@pytest.mark.parametrize("access", ["direct", "pooled"])
@pytest.mark.parametrize(
    "changes", [{"action_chunk": 1}, {"action_chunk": 7}, {"checkpoint": True}]
)
def test_saving_memory_changes_no_result(access: str, changes: dict[str, Any]) -> None:
    q, gradients = values_and_gradients(edge_access=access)
    other_q, other_gradients = values_and_gradients(edge_access=access, **changes)
    torch.testing.assert_close(other_q, q, atol=1e-5, rtol=1e-4)
    for name, gradient in gradients.items():
        assert gradient is not None, name
        torch.testing.assert_close(other_gradients[name], gradient, atol=1e-4, rtol=1e-3, msg=name)


def test_pooled_pairs_are_means_of_outgoing_ones() -> None:
    edges = torch.arange(16.0).view(1, 4, 4, 1)
    mask = torch.tensor([[True, True, True, False]])
    edges = edges * (mask[:, :, None] & mask[:, None])[..., None]
    assert pool_edges(edges, mask)[0, :, 0].tolist() == [1, 5, 9, 0]


@pytest.mark.parametrize("source", ["pieces", "squares", "edges", "globals"])
def test_actions_read_every_kind_of_tokens(source: str) -> None:
    config = preset("tiny")
    model = build_model(config, seed=0).eval()
    inputs = prepare(ordinary()[1], config, perspective="actor")
    streams = model.encode(inputs)
    for block in model.blocks:
        streams = block(streams, inputs)
    actions = model.actions(streams, inputs)
    before = model.decoder(actions, streams, inputs)
    tokens = getattr(streams, source)
    changed = replace(streams, **{source: tokens + torch.randn_like(tokens)})
    assert not torch.allclose(model.decoder(actions, changed, inputs), before)


def test_actions_do_not_see_each_other() -> None:
    config = preset("tiny", head="standard")
    model = build_model(config, seed=0).eval()
    observation = ordinary()[1]
    expected = model(prepare(observation, config, perspective="actor"))
    observation.legal_mask[0, 3:] = False
    observation.from_square[0, 3:] = 64
    found = model(prepare(observation, config, perspective="actor"))
    torch.testing.assert_close(found[0, :3], expected[0, :3])
