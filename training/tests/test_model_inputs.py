"""The configuration, the adapter, and the encoders of the networks."""

import json
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from model_cases import EN_PASSANT, change, ordinary, with_empty_rows  # noqa: E402
from rinchess_rl import (  # noqa: E402
    CONTEXT_FIELDS,
    MODEL_INPUTS,
    Ablation,
    Start,
    VectorChessEnv,
    pair_features,
)
from rinchess_rl.model import PRESETS, ModelConfig, prepare, preset  # noqa: E402
from rinchess_rl.model.config import RELATION_CHANNELS  # noqa: E402
from rinchess_rl.model.encoders import (  # noqa: E402
    EdgeEncoder,
    GlobalEncoder,
    HistoryEncoder,
    PieceEncoder,
    SquareEncoder,
)
from rinchess_rl.model.inputs import RELATION_SCALES, scaled_relations  # noqa: E402
from rinchess_rl.model.layers import initialize  # noqa: E402
from rinchess_rl.tensors import pair_channels  # noqa: E402

TINY = preset("tiny")
SQUARE = {
    "backbone": "square",
    "decoder": "direct",
    "dynamic_edges": False,
    "edge_nodes": False,
    "edge_composition": False,
    "edge_feedback": False,
    "gated_influence": False,
}


def created(module: Any, config: ModelConfig = TINY) -> Any:
    torch.manual_seed(0)
    network = module(config)
    initialize(network)
    return network


def test_the_package_does_not_need_pytorch() -> None:
    code = "import sys, rinchess_rl; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_presets_are_the_specified_ones() -> None:
    table = {name: (c.width, c.square_width, c.edge_width) for name, c in PRESETS.items()}
    assert table == {"tiny": (64, 32, 8), "small": (128, 64, 16), "base": (256, 128, 32)}
    assert [c.blocks for c in PRESETS.values()] == [3, 6, 8]
    assert [c.decoder_blocks for c in PRESETS.values()] == [1, 2, 2]
    for config in PRESETS.values():
        assert (config.global_tokens, config.heads, config.expansion) == (4, 8, 4)
        assert (config.history, config.influence_heads) == (8, (4, 2, 2))
    assert preset() == ModelConfig() == PRESETS["small"]
    with pytest.raises(ValueError, match="no preset"):
        preset("huge")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"width": 100}, "divisible"),
        ({"edge_width": 12}, "divisible"),
        ({"blocks": 0}, "positive"),
        ({"blocks": True}, "positive"),
        ({"global_tokens": -1}, "positive"),
        ({"action_chunk": 0}, "positive"),
        ({"history": 2}, "history"),
        ({"head": "distributional"}, "head"),
        ({"relations": "everything"}, "everything"),
        ({"influence_heads": (4, 2, 1)}, "sum"),
        ({"influence_heads": (4, 3, 1)}, "pair"),
        ({"influence_heads": (8, 0)}, "3 numbers"),
        ({"relations": "tokens", "geometry_mlp": False}, "explicit_bias"),
        ({"relations": "tokens", "explicit_bias": False}, "geometry_mlp"),
        ({"relations": "attacks"}, "geometry_mlp"),
        ({"dynamic_edges": False}, "need dynamic_edges"),
        ({"global_feedback": False}, "edge_feedback"),
        ({"decoder": "direct", "edge_access": "pooled"}, "pooled"),
        ({**SQUARE, "decoder": "relational"}, "direct"),
        ({**SQUARE, "gated_influence": True}, "influence"),
        ({"backbone": "square"}, "dynamic_edges"),
        (
            {
                "relations": "tokens",
                "explicit_bias": False,
                "geometry_mlp": False,
                "edge_nodes": False,
                "edge_feedback": False,
            },
            "stay zero",
        ),
    ],
)
def test_contradictions_are_errors(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        preset("tiny", **changes)


def test_a_configuration_survives_json() -> None:
    config = preset("base", relations=Ablation.GEOMETRY, influence_heads=(0, 4, 4))
    values = json.loads(json.dumps(config.to_dict()))
    assert ModelConfig.from_dict(values) == config
    with pytest.raises(ValueError, match="surprise"):
        ModelConfig.from_dict({**values, "surprise": 1})
    del values["blocks"]
    with pytest.raises(ValueError, match="blocks"):
        ModelConfig.from_dict(values)


def test_options_without_effect_are_visible() -> None:
    assert None not in [v for k, v in TINY.resolved().items() if k != "action_chunk"]
    found = preset("tiny", **SQUARE).resolved()
    assert found["influence_heads"] is found["edge_width"] is found["edge_access"] is None
    assert found["decoder_blocks"] is None
    assert found["dynamic_edges"] is False


@pytest.mark.parametrize("history", [1, 4, 8])
def test_a_batch_has_the_shapes_of_the_contract(history: int) -> None:
    _, observation = ordinary(history)
    inputs = prepare(observation, preset("tiny", history=history), perspective="actor")
    assert inputs.history_pieces.shape == (8, history, 64)
    pieces = int((observation.pieces > 0).sum(1).max())
    assert inputs.piece_square.shape == inputs.piece_mask.shape == (8, pieces)
    assert inputs.piece_to_square is not None
    assert inputs.piece_to_piece is not None
    assert inputs.piece_to_square.shape == (8, pieces, 64, 18)
    assert inputs.piece_to_piece.shape == (8, pieces, pieces, 18)
    assert inputs.square_to_square is None
    for name in MODEL_INPUTS:
        np.testing.assert_array_equal(getattr(inputs, name), getattr(observation, name))
    assert not {"action_count", "generation"} & set(inputs.__dataclass_fields__)


def test_pieces_are_packed_in_ascending_order() -> None:
    _, observation = ordinary()
    inputs = prepare(observation, TINY, perspective="actor")
    slots = inputs.piece_square.shape[1]
    for board, pieces in enumerate(observation.pieces):
        occupied = np.flatnonzero(pieces)
        count = len(occupied)
        assert inputs.piece_mask[board].tolist() == [True] * count + [False] * (slots - count)
        assert inputs.piece_square[board, :count].tolist() == occupied.tolist()
        expected = np.full(65, slots)
        expected[occupied] = np.arange(count)
        assert inputs.piece_slot[board].tolist() == expected.tolist()


def test_boards_without_pieces_keep_one_slot() -> None:
    observation = VectorChessEnv(2, history=8).observe()
    inputs = prepare(observation, TINY, perspective="actor")
    assert inputs.piece_square.shape == (2, 1)
    assert not inputs.piece_mask.any()
    assert (inputs.piece_slot == 1).all()
    assert inputs.piece_to_square is not None
    assert not inputs.piece_to_square.any()


def test_only_the_perspective_of_the_actor_is_accepted() -> None:
    env = VectorChessEnv(1, perspective="absolute", history=8)
    with pytest.raises(ValueError, match="'actor'"):
        prepare(env.reset(), TINY, perspective=env.perspective)


def test_wrong_shapes_are_errors() -> None:
    _, observation = ordinary()
    with pytest.raises(ValueError, match="history_pieces"):
        prepare(observation, preset("tiny", history=4), perspective="actor")
    bad = change(observation, to_square=observation.to_square[:, 1:])
    with pytest.raises(ValueError, match="to_square"):
        prepare(bad, TINY, perspective="actor")
    names = ("from_square", "to_square", "promotion", "action_kind", "claim_rule", "legal_mask")
    empty = change(observation, **{name: getattr(observation, name)[:, :0] for name in names})
    with pytest.raises(ValueError, match="at least one action"):
        prepare(empty, TINY, perspective="actor")


@pytest.mark.parametrize("relations", list(Ablation))
def test_relations_are_those_of_the_contract(relations: Ablation) -> None:
    _, observation = ordinary()
    has_channels = relations != "tokens"
    config = preset(
        "tiny",
        relations=relations,
        explicit_bias=has_channels,
        geometry_mlp=relations not in ("tokens", "attacks"),
    )
    inputs = prepare(observation, config, perspective="actor")
    if not has_channels:
        assert inputs.piece_to_square is inputs.piece_to_piece is None
        return
    dense, names = pair_channels(
        pair_features(observation.pieces, relations), observation.pieces, "cpu"
    )
    assert len(names) == RELATION_CHANNELS[relations]
    scale = torch.tensor([RELATION_SCALES.get(name, 1.0) for name in names])
    assert inputs.piece_to_square is not None
    assert inputs.piece_to_piece is not None
    assert inputs.piece_to_square.abs().max() <= 1
    for board, pieces in enumerate(observation.pieces):
        occupied = np.flatnonzero(pieces)
        count = len(occupied)
        expected = dense[board].permute(1, 2, 0)[occupied] / scale
        torch.testing.assert_close(inputs.piece_to_square[board, :count], expected)
        torch.testing.assert_close(
            inputs.piece_to_piece[board, :count, :count], expected[:, occupied]
        )
        assert not inputs.piece_to_square[board, count:].any()
        assert not inputs.piece_to_piece[board, count:].any()
        assert not inputs.piece_to_piece[board, :, count:].any()


def test_a_pawn_attacks_in_one_direction() -> None:
    # A pawn on e4 attacks the knight on d5, which does not attack it.
    env = VectorChessEnv(1, history=8)
    observation = env.reset(Start("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1"))
    inputs = prepare(observation, TINY, perspective="actor")
    _, names = pair_channels(pair_features(observation.pieces), observation.pieces, "cpu")
    attacks = names.index("attacks")
    e4, d5 = 28, 35
    pawn, knight = inputs.piece_slot[0, e4], inputs.piece_slot[0, d5]
    assert inputs.piece_to_piece is not None
    assert inputs.piece_to_square is not None
    assert inputs.piece_to_piece[0, pawn, knight, attacks] == 1
    assert inputs.piece_to_piece[0, knight, pawn, attacks] == 0
    assert inputs.piece_to_square[0, pawn, d5, attacks] == 1
    assert inputs.piece_to_square[0, pawn, e4 + 8, attacks] == 0


def test_the_baseline_gets_all_pairs_of_squares() -> None:
    _, observation = ordinary()
    config = preset("tiny", **SQUARE)
    inputs = prepare(observation, config, perspective="actor")
    assert inputs.piece_to_square is inputs.piece_to_piece is None
    assert inputs.square_to_square is not None
    dense = scaled_relations(observation.pieces, config, "cpu")
    torch.testing.assert_close(inputs.square_to_square, dense.permute(0, 2, 3, 1))


def test_black_is_encoded_like_white() -> None:
    # After 1. e4 e5, White sees what Black sees after 1. e3 e5 2. e4: the same squares.
    env = VectorChessEnv(2, history=8)
    observation = env.reset([Start(moves="e2e4 e7e5"), Start(moves="e2e3 e7e5 e3e4")])
    np.testing.assert_array_equal(observation.pieces[0], observation.pieces[1])
    inputs = prepare(observation, TINY, perspective="actor")
    assert torch.equal(inputs.piece_square[0], inputs.piece_square[1])
    assert inputs.piece_to_square is not None
    assert torch.equal(inputs.piece_to_square[0], inputs.piece_to_square[1])


def test_history_ignores_positions_that_do_not_exist() -> None:
    _, observation = ordinary()
    encoder = created(HistoryEncoder)
    inputs = prepare(observation, TINY, perspective="actor")
    expected = encoder(inputs.history_pieces, inputs.history_valid)
    noise = torch.randint(0, 13, inputs.history_pieces.shape)
    history = torch.where(inputs.history_valid[..., None], inputs.history_pieces, noise)
    torch.testing.assert_close(encoder(history, inputs.history_valid), expected, rtol=0, atol=0)
    # The initial position has no history. That is not the same as an empty board.
    assert not expected[0].any()
    empty = encoder(torch.zeros(1, 8, 64, dtype=torch.int64), torch.ones(1, 8, dtype=torch.bool))
    assert empty.any()


def test_history_keeps_the_age_of_positions() -> None:
    encoder = created(HistoryEncoder)
    history = torch.randint(0, 13, (2, 8, 64))
    valid = torch.zeros(2, 8, dtype=torch.bool)
    valid[:, :4] = True
    # Four positions mean the same, whether there is room for more or not.
    short = encoder(history[:, :4], valid[:, :4])
    torch.testing.assert_close(short, encoder(history, valid))
    swapped = history[:, [0, 2, 1, 3]]
    assert not torch.allclose(short, encoder(swapped, valid[:, :4]))


@pytest.mark.parametrize("geometry_mlp", [True, False])
def test_every_square_has_its_own_vector(geometry_mlp: bool) -> None:
    encoder = created(SquareEncoder, preset("tiny", geometry_mlp=geometry_mlp))
    board = encoder()
    assert board.shape == (64, 32)
    assert len(torch.unique(board, dim=0)) == 64
    board.square().sum().backward()
    assert all(p.grad is not None and p.grad.any() for p in encoder.parameters())


def test_types_of_pieces_are_shared_by_both_players() -> None:
    encoder = created(PieceEncoder)
    mask = torch.tensor([[True, True, False]])
    codes = torch.tensor([[2, 8, 3]])  # An own knight, an opposing one, and padding.
    tokens = encoder(codes, torch.tensor([[5, 5, 0]]), mask, torch.zeros(64, 32))
    expected = encoder.owner.weight[1] - encoder.owner.weight[0]
    torch.testing.assert_close(tokens[0, 1] - tokens[0, 0], expected)
    assert not tokens[0, 2].any()


def test_every_column_of_the_context_matters() -> None:
    encoder = created(GlobalEncoder)
    base = torch.zeros(1, len(CONTEXT_FIELDS), dtype=torch.int32)
    base[0, CONTEXT_FIELDS.index("en_passant_target")] = 64
    expected = encoder(base)
    assert expected.shape == (1, 4, 64)
    assert len(torch.unique(expected[0], dim=0)) == 4
    for column, name in enumerate(CONTEXT_FIELDS):
        changed = base.clone()
        changed[0, column] = 1
        assert not torch.allclose(encoder(changed), expected), name
    for name, limit in {"halfmove_clock": 150, "repetition_count": 5}.items():
        at, above = base.clone(), base.clone()
        at[0, CONTEXT_FIELDS.index(name)] = limit
        above[0, CONTEXT_FIELDS.index(name)] = limit + 50
        torch.testing.assert_close(encoder(at), encoder(above))


def test_the_legality_of_en_passant_is_kept() -> None:
    env = VectorChessEnv(1, history=8)
    context = env.reset(Start(EN_PASSANT)).context
    column = CONTEXT_FIELDS.index("en_passant_legal")
    assert context[0, column] == 1
    encoder = created(GlobalEncoder)
    without = context.copy()
    without[0, column] = 0
    assert not torch.allclose(encoder(torch.tensor(context)), encoder(torch.tensor(without)))


def test_pairs_start_with_explicit_features_or_with_zero() -> None:
    inputs = prepare(with_empty_rows(), TINY, perspective="actor")
    encoder = created(EdgeEncoder)
    edges = encoder(inputs.piece_to_piece, inputs.piece_mask)
    exists = inputs.piece_mask[:, :, None] & inputs.piece_mask[:, None, :]
    assert not edges[~exists].any()
    assert edges[exists].any(dim=-1).all()  # Also a piece with itself.
    tokens = preset("tiny", relations="tokens", explicit_bias=False, geometry_mlp=False)
    nothing = created(EdgeEncoder, tokens)(None, inputs.piece_mask)
    assert nothing.shape == edges.shape
    assert not nothing.any()
