"""What every network must do, whatever its options are."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model_cases import (  # noqa: E402
    KNIGHTS,
    MANY_MOVES,
    NO_EDGES,
    SQUARE,
    change,
    ordinary,
    rows,
    with_empty_rows,
)
from rinchess_rl import NO_ACTION, Observation, Start, VectorChessEnv  # noqa: E402
from rinchess_rl.model import (  # noqa: E402
    ModelConfig,
    ModelInputs,
    QNetwork,
    build_model,
    prepare,
    preset,
    select_greedy,
)

SPATIAL: dict[str, Any] = {
    "decoder": "direct",
    "gated_influence": False,
    "influence_heads": (8, 0, 0),
}
CONFIGS = {
    "tiny": preset("tiny"),
    "tiny-standard": preset("tiny", head="standard"),
    "tiny-pooled": preset("tiny", edge_access="pooled"),
    "tiny-no-edges": preset("tiny", **NO_EDGES),
    "tiny-chunked": preset("tiny", action_chunk=7, checkpoint=True),
    "baseline": preset("tiny", **SQUARE),
    "baseline-standard": preset("tiny", **SQUARE, head="standard", global_feedback=False),
    "spatial": preset("tiny", **SPATIAL, **NO_EDGES),
    "spatial-tokens": preset(
        "tiny",
        **SPATIAL,
        **NO_EDGES,
        relations="tokens",
        explicit_bias=False,
        geometry_mlp=False,
    ),
    "hybrid": preset("tiny", decoder="direct"),
    "separate": preset("tiny", decoder="direct", influence_heads=(0, 4, 4)),
    "reads-only": preset("tiny", decoder="direct", global_feedback=False, edge_feedback=False),
    "edges": preset("tiny", **SPATIAL),
    "edges-tokens": preset(
        "tiny", **SPATIAL, relations="tokens", explicit_bias=False, geometry_mlp=False
    ),
}

ACTION_ARRAYS = ("from_square", "to_square", "promotion", "action_kind", "claim_rule", "legal_mask")


@pytest.fixture(params=list(CONFIGS.values()), ids=list(CONFIGS))
def config(request: pytest.FixtureRequest) -> ModelConfig:
    found: ModelConfig = request.param
    return found


def inputs_of(observation: Observation, config: ModelConfig) -> ModelInputs:
    return prepare(observation, config, perspective="actor")


def network(config: ModelConfig) -> QNetwork:
    return build_model(config, seed=0)


def close(found: Any, expected: Any) -> None:
    torch.testing.assert_close(found, expected, atol=1e-5, rtol=1e-4)


def gradients(model: QNetwork) -> dict[str, Any]:
    found = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    return found


def test_values_are_finite_and_padding_is_zero(config: ModelConfig) -> None:
    _, observation = ordinary()
    q = network(config)(inputs_of(observation, config))
    legal = torch.tensor(observation.legal_mask)
    assert q.shape == legal.shape
    assert torch.isfinite(q).all()
    assert (q[~legal] == 0).all()
    assert (q[legal] != 0).all()
    # Different actions of one board have different values.
    assert all(len(q[b][legal[b]].unique()) > 1 for b in range(8))


def test_an_episode_can_be_played(config: ModelConfig) -> None:
    env = VectorChessEnv(4, max_plies=3, history=8, draw_policy="explicit")
    model = network(config).eval()
    observation = env.reset()
    for step in range(4):
        with torch.no_grad():
            q = model(prepare(observation, config, perspective=env.perspective))
        actions = select_greedy(q, torch.tensor(observation.legal_mask))
        assert observation.legal_mask[np.arange(4), actions.numpy()].all()
        if step < 3:
            result = env.step(actions.numpy(), observation.generation)
            observation = result.observation
    # The last boards were truncated and can still be evaluated.
    assert result.truncated.all()


def test_empty_rows_are_safe(config: ModelConfig) -> None:
    observation = with_empty_rows()
    inputs = inputs_of(observation, config)
    model = network(config)
    q = model(inputs)
    assert torch.isfinite(q).all()
    assert not q[1:].any()
    assert select_greedy(q, inputs.legal_mask)[1:].tolist() == [NO_ACTION, NO_ACTION]
    q.square().sum().backward()
    assert all(torch.isfinite(g).all() for g in gradients(model).values())


@pytest.mark.parametrize("row", [1, 2])
def test_batches_without_any_action_are_safe(config: ModelConfig, row: int) -> None:
    # Only a mate, or only an inactive slot.
    observation = rows(with_empty_rows(), [row])
    inputs = inputs_of(observation, config)
    model = network(config)
    q = model(inputs)
    assert q.shape == (1, 1)
    assert q.item() == 0
    assert select_greedy(q, inputs.legal_mask).tolist() == [NO_ACTION]
    q.sum().backward()
    assert all(torch.isfinite(g).all() for g in gradients(model).values())


def test_a_mixed_batch_agrees_with_single_boards(config: ModelConfig) -> None:
    _, observation = ordinary()
    model = network(config).eval()
    together = model(inputs_of(observation, config))
    for board in range(8):
        single = rows(observation, [board])
        found = model(inputs_of(single, config))[0]
        close(found, together[board, : len(found)])


def test_the_order_of_actions_does_not_matter(config: ModelConfig) -> None:
    _, observation = ordinary()
    order = np.random.default_rng(0).permutation(observation.legal_mask.shape[1])
    shuffled = change(
        observation, **{name: getattr(observation, name)[:, order] for name in ACTION_ARRAYS}
    )
    model = network(config).eval()
    expected = model(inputs_of(observation, config))
    close(model(inputs_of(shuffled, config))[:, np.argsort(order)], expected)


def test_padding_changes_nothing(config: ModelConfig) -> None:
    _, observation = ordinary()
    model = network(config).eval()
    expected = model(inputs_of(observation, config))
    padding = {"from_square": 64, "to_square": 64}
    wide = {
        name: np.pad(
            getattr(observation, name), ((0, 0), (0, 300)), constant_values=padding.get(name, 0)
        )
        for name in ACTION_ARRAYS
    }
    found = model(inputs_of(change(observation, **wide), config))
    assert found.shape[1] > 300
    close(found[:, : expected.shape[1]], expected)
    assert not found[:, expected.shape[1] :].any()


def test_slots_without_pieces_change_nothing(config: ModelConfig) -> None:
    if config.backbone == "square":
        pytest.skip("the baseline has no pieces")
    inputs = inputs_of(ordinary()[1], config)
    model = network(config).eval()
    batch, slots = inputs.piece_mask.shape

    def grown(tensor: Any, dims: tuple[int, ...], value: float) -> Any:
        """Add three slots with nonsense, which the mask must hide."""
        if tensor is None:
            return None
        padding = [0, 0] * tensor.ndim
        for dim in dims:
            padding[2 * (tensor.ndim - 1 - dim) + 1] = 3
        return torch.nn.functional.pad(tensor, padding, value=value)

    slot = inputs.piece_slot.masked_fill(inputs.piece_slot == slots, slots + 3)
    wide = replace(
        inputs,
        piece_square=grown(inputs.piece_square, (1,), 7),
        piece_mask=grown(inputs.piece_mask, (1,), False),
        piece_slot=slot,
        piece_to_square=grown(inputs.piece_to_square, (1,), 5.0),
        piece_to_piece=grown(inputs.piece_to_piece, (1, 2), 5.0),
    )
    assert wide.piece_mask.shape == (batch, slots + 3)
    close(model(wide), model(inputs))


def test_a_far_empty_square_can_change_a_value(config: ModelConfig) -> None:
    # History is the only thing that differs, on a square where nothing stands now.
    _, observation = ordinary()
    model = network(config).eval()
    before = model(inputs_of(observation, config))
    history = observation.history_pieces.copy()
    square = 40
    assert observation.pieces[1, square] == 0
    assert observation.history_valid[1, 1]
    history[1, 1, square] = 5
    after = model(inputs_of(change(observation, history_pieces=history), config))
    legal = torch.tensor(observation.legal_mask[1])
    assert (after[1, legal] != before[1, legal]).any()
    close(after[0], before[0])


def test_codes_of_invalid_actions_and_positions_do_not_matter(config: ModelConfig) -> None:
    _, observation = ordinary()
    model = network(config).eval()
    expected = model(inputs_of(observation, config))
    legal = observation.legal_mask
    noise = {
        name: np.where(legal, getattr(observation, name), 1).astype(np.uint8)
        for name in ACTION_ARRAYS[:-1]
    }
    history = observation.history_pieces.copy()
    history[~observation.history_valid] = 9
    changed = change(observation, history_pieces=history, **noise)
    torch.testing.assert_close(model(inputs_of(changed, config)), expected, rtol=0, atol=0)


def test_more_actions_than_a_byte_can_count(config: ModelConfig) -> None:
    env = VectorChessEnv(1, history=8, draw_policy="explicit")
    observation = env.reset(Start(MANY_MOVES))
    assert observation.legal_mask.shape[1] > 255
    model = network(config).eval()
    with torch.no_grad():
        q = model(inputs_of(observation, config))
    assert torch.isfinite(q).all()
    # A move and the claim that declares it are different actions.
    names = env.action_names(0)
    move = names.index("d7d5")
    declared = [i for i, name in enumerate(names) if name.startswith("claim") and "d7d5" in name]
    assert len(declared) == 1
    assert q[0, move] != q[0, declared[0]]


def test_one_legal_action(config: ModelConfig) -> None:
    env = VectorChessEnv(1, history=8)
    # The king must capture the queen.
    observation = env.reset(Start("k7/8/8/8/8/8/6q1/7K w - - 0 1"))
    assert observation.action_count.tolist() == [1]
    result = network(config).evaluate(inputs_of(observation, config))
    if result.value is not None:
        close(result.q[0, 0], result.value[0])
    assert select_greedy(result.q, torch.tensor(observation.legal_mask)).tolist() == [0]


def test_special_moves_have_their_own_values(config: ModelConfig) -> None:
    env, observation = ordinary()
    q = network(config)(inputs_of(observation, config))
    names = [env.action_names(slot) for slot in range(8)]
    promotions = [names[4].index(f"a7a8{piece}") for piece in "nbrq"]
    assert len(q[4, promotions].unique()) == 4
    castling = [names[2].index(move) for move in ("e1g1", "e1c1")]
    assert len(q[2, castling].unique()) == 2
    assert q[3, names[3].index("e5d6")] != 0
    claim = names[7].index("claim:threefold-repetition")
    assert observation.from_square[7, claim] == 64
    assert q[7, claim] != 0


def test_direct_and_declared_claims_differ(config: ModelConfig) -> None:
    env = VectorChessEnv(1, history=8, draw_policy="explicit")
    observation = env.reset(Start(moves=f"{KNIGHTS} g1f3 g8f6 f3g1"))
    names = env.action_names(0)
    declared = next(i for i, name in enumerate(names) if name.startswith("claim"))
    assert observation.action_kind[0, declared] == 3
    move = names.index("f6g8")
    for name in ("from_square", "to_square", "promotion"):
        assert getattr(observation, name)[0, declared] == getattr(observation, name)[0, move]
    q = network(config)(inputs_of(observation, config))
    assert q[0, declared] != q[0, move]


def test_repeated_evaluation_is_identical(config: ModelConfig) -> None:
    inputs = inputs_of(ordinary()[1], config)
    model = network(config).eval()
    other = inputs_of(with_empty_rows(), config)
    first = model(inputs)
    model(other)  # Nothing remains from this call.
    assert torch.equal(model(inputs), first)
    assert torch.equal(network(config).eval()(inputs), first)


def test_a_seed_does_not_disturb_other_random_numbers() -> None:
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    network(CONFIGS["baseline"])
    assert torch.equal(torch.rand(3), expected)


def test_inputs_for_another_configuration_are_errors(config: ModelConfig) -> None:
    model = network(config)
    with pytest.raises(ValueError, match="positions"):
        model(inputs_of(ordinary(4)[1], config.replace(history=4)))
    if config.uses_relations:
        other = config.replace(relations="geometry")
        with pytest.raises(ValueError, match="channels"):
            model(inputs_of(ordinary()[1], other))


def test_selection_ignores_illegal_actions() -> None:
    q = torch.tensor([[-3.0, -1.0, 0.0], [-2.0, -5.0, 9.0], [0.0, 0.0, 0.0]])
    legal = torch.tensor([[True, True, False], [True, True, False], [False, False, False]])
    chosen = select_greedy(q, legal)
    assert chosen.tolist() == [1, 0, NO_ACTION]
    assert chosen.dtype == torch.int64
    env = VectorChessEnv(1)
    result = env.step(select_greedy(q[2:], legal[2:]).numpy(), env.observe().generation)
    assert not result.stepped.any()
