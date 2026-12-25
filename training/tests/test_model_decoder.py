"""The scores of actions."""

import pytest

torch = pytest.importorskip("torch")

from model_cases import SQUARE, ordinary, with_empty_rows  # noqa: E402
from rinchess_rl.model import build_model, prepare, preset  # noqa: E402
from rinchess_rl.model.decoder import center  # noqa: E402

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
    config = preset("tiny", **SQUARE)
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
