"""What an agent of phase IV-C may see, and that it cannot tell White from Black."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from color_swap import swap_action, swap_fen, swap_start
from model_cases import CASTLING, EN_PASSANT, KNIGHTS, MANY_MOVES, PROMOTION, ordinary
from rinchess_rl import CONTEXT_FIELDS, MODEL_INPUTS, Observation, Start, VectorChessEnv

torch = pytest.importorskip("torch")

from rinchess_rl.learning import Agent, InputPolicy, load_agent, save_agent  # noqa: E402
from rinchess_rl.model import (  # noqa: E402
    ModelInputs,
    build_model,
    load_model,
    prepare,
    preset,
    save_model,
)
from torch import Tensor  # noqa: E402

SIDE = CONTEXT_FIELDS.index("side_to_move")
CONFIG = preset("tiny", blocks=1)
STARTS = [
    Start(),
    Start(moves="e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6"),
    Start(moves=f"{KNIGHTS} {KNIGHTS}"),
    Start(moves=f"e2e4 e7e5 {KNIGHTS} {KNIGHTS} f1c4"),
    Start(CASTLING),
    Start(EN_PASSANT),
    Start(PROMOTION),
    Start(MANY_MOVES),
    Start(swap_fen(EN_PASSANT)),
    Start(moves="f2f3 e7e5 g2g4"),
]
"""Openings, repetitions, special moves, and claims by either player."""


def noisy(seed: int = 0) -> Agent:
    """Return an agent whose biases are not zero either."""
    network = build_model(CONFIG, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    return Agent(network)


def twin_games(plies: int = 120) -> Iterator[tuple[Observation, Observation, list[list[str]]]]:
    """Play random games and, move by move, the same games with exchanged colors."""
    count = 3 * len(STARTS)
    envs = [
        VectorChessEnv(count, draw_policy="explicit", max_plies=90, history=8) for _ in range(2)
    ]
    starts = STARTS * 3
    one, two = envs[0].reset(starts), envs[1].reset([swap_start(start) for start in starts])
    for _ in range(plies):
        names = [envs[0].action_names(slot) for slot in range(count)]
        assert [envs[1].action_names(slot) for slot in range(count)] == [
            [swap_action(name) for name in row] for row in names
        ]
        yield one, two, names
        actions = envs[0].random_actions(5)
        results = [
            env.step(actions, seen.generation) for env, seen in zip(envs, (one, two), strict=True)
        ]
        for name in ("stepped", "reward", "terminated", "truncated", "reason"):
            assert np.array_equal(getattr(results[0], name), getattr(results[1], name)), name
        stepped = results[0].stepped
        assert (results[0].actor[stepped] + results[1].actor[stepped] == 1).all()
        one, two = (result.observation for result in results)


def test_only_the_side_to_move_reveals_an_absolute_color() -> None:
    seen: Counter[str] = Counter()
    for one, two, names in twin_games():
        for name in (*MODEL_INPUTS, "action_count"):
            first, second = getattr(one, name), getattr(two, name)
            if name == "context":
                active = one.action_count > 0
                assert (first[active, SIDE] + second[active, SIDE] == 1).all()
                first, second = np.delete(first, SIDE, axis=1), np.delete(second, SIDE, axis=1)
            assert np.array_equal(first, second), name
        kinds = one.action_kind[one.legal_mask]
        seen["claim"] += int((kinds == 2).sum())
        seen["declared claim"] += int((kinds == 3).sum())
        seen["fifty moves"] += int((one.claim_rule == 2).sum())
        seen["threefold"] += int((one.claim_rule == 1).sum())
        seen["promotion"] += int((one.promotion > 0).sum())
        seen["en passant"] += int(one.context[:, CONTEXT_FIELDS.index("en_passant_legal")].sum())
        seen["castling"] += sum({"e1g1", "e1c1"} <= set(row) for row in names)
        seen["repetition"] += int((one.context[:, 8] > 1).sum())
        sides = one.context[one.action_count > 0, SIDE]
        seen["white"] += int((sides == 0).sum())
        seen["black"] += int((sides == 1).sum())
    assert len(seen) == 10
    assert min(seen.values()) > 0, seen


def test_agents_value_exchanged_colors_identically() -> None:
    agent = noisy()
    compared = 0
    for ply, (one, two, _) in enumerate(twin_games(60)):
        if ply % 6:
            continue
        with torch.no_grad():
            first, second = (agent(agent.prepare(seen, perspective="actor")) for seen in (one, two))
        assert torch.equal(first, second)
        compared += int((one.action_count > 0).sum())
    assert compared > 100


def test_a_visible_side_changes_the_values() -> None:
    # Otherwise the test above would prove nothing.
    agent = Agent(noisy().network, InputPolicy(side_to_move="visible"))
    one, two, _ = next(twin_games())
    with torch.no_grad():
        first, second = (agent(agent.prepare(seen, perspective="actor")) for seen in (one, two))
    assert (first - second).abs().max() > 1e-3


def test_the_policy_hides_one_number_and_leaves_its_argument_alone() -> None:
    inputs = prepare(ordinary()[1], CONFIG, perspective="actor")
    before = inputs.context.clone()
    assert before[:, SIDE].any()
    hidden = InputPolicy().apply(inputs)
    assert torch.equal(inputs.context, before)
    assert not hidden.context[:, SIDE].any()
    for field in fields(ModelInputs):
        one, two = getattr(hidden, field.name), getattr(inputs, field.name)
        if field.name == "context":
            rest = [index for index in range(len(CONTEXT_FIELDS)) if index != SIDE]
            one, two = one[:, rest], two[:, rest]
        assert one is two or torch.equal(one, two), field.name
    assert InputPolicy(side_to_move="visible").apply(inputs) is inputs


def test_every_way_through_an_agent_applies_the_policy() -> None:
    agent = noisy()
    inputs = prepare(ordinary()[1], CONFIG, perspective="actor")
    hidden = InputPolicy().apply(inputs)
    expected = agent.network(hidden)
    assert not torch.equal(agent.network(inputs), expected)
    assert torch.equal(agent(inputs), expected)
    assert torch.equal(agent.evaluate(inputs).q, expected)


def test_a_visible_side_is_phase_iv_b() -> None:
    agent = Agent(noisy().network, InputPolicy(side_to_move="visible"))
    inputs = prepare(ordinary()[1], CONFIG, perspective="actor")
    assert torch.equal(agent(inputs), agent.network(inputs))


def test_an_agent_rejects_the_absolute_perspective() -> None:
    with pytest.raises(ValueError, match="actor"):
        noisy().prepare(ordinary()[1], perspective="absolute")


def test_the_policy_survives_serialization() -> None:
    for side in ("hidden", "visible"):
        policy = InputPolicy(side_to_move=side)
        assert InputPolicy.from_dict(policy.to_dict()) == policy
    assert InputPolicy().to_dict() == {"version": 1, "side_to_move": "hidden"}


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"version": 1},
        {"side_to_move": "hidden"},
        {"version": 2, "side_to_move": "hidden"},
        {"version": 1, "side_to_move": "maybe"},
        {"version": 1, "side_to_move": "hidden", "surprise": 1},
    ],
)
def test_unknown_policies_are_errors(values: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"policy|side_to_move"):
        InputPolicy.from_dict(values)


@pytest.mark.parametrize("side", ["hidden", "visible"])
def test_a_file_keeps_the_policy(tmp_path: Path, side: str) -> None:
    agent = Agent(noisy().network, InputPolicy(side_to_move=side))  # type: ignore[arg-type]
    save_agent(agent, tmp_path / "agent.pt")
    loaded = load_agent(tmp_path / "agent.pt")
    assert loaded.policy == agent.policy
    inputs = prepare(ordinary()[1], CONFIG, perspective="actor")
    assert torch.equal(loaded(inputs), agent(inputs))


def test_files_of_networks_and_agents_are_not_confused(tmp_path: Path) -> None:
    # Reading an agent as a network would lose its policy without a word.
    agent = noisy()
    save_agent(agent, tmp_path / "agent.pt")
    save_model(agent.network, tmp_path / "network.pt")
    with pytest.raises(ValueError, match="save_model"):
        load_model(tmp_path / "agent.pt")
    with pytest.raises(ValueError, match="save_agent"):
        load_agent(tmp_path / "network.pt")


def test_files_of_phase_iv_b_still_load(tmp_path: Path) -> None:
    network = noisy().network
    # The exact content that phase IV-B wrote, spelled out.
    parameters: dict[str, Tensor] = dict(network.state_dict())
    state = {"contract": 1, "config": network.config.to_dict(), "parameters": parameters}
    assert not any("policy" in key or "side" in key for key in network.config.to_dict())
    torch.save(state, tmp_path / "old.pt")
    inputs = prepare(ordinary()[1], CONFIG, perspective="actor")
    assert torch.equal(load_model(tmp_path / "old.pt")(inputs), network(inputs))
    save_model(network, tmp_path / "new.pt")
    assert set(torch.load(tmp_path / "new.pt", weights_only=True)) == set(state)
