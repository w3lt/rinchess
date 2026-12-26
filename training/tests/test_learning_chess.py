"""Real transitions from the environment, and one real update of the preset ``tiny``."""

from dataclasses import fields, replace

import numpy as np
import pytest
from model_cases import CASTLING, EN_PASSANT, KNIGHTS, PROMOTION, change
from rinchess_rl import CONTEXT_FIELDS, END_REASONS, Observation, Start, VectorChessEnv

torch = pytest.importorskip("torch")

from rinchess_rl.learning import (  # noqa: E402
    Agent,
    ChessTransitions,
    InputPolicy,
    Learner,
    LearnerConfig,
    mean_by_color,
    record_step,
    take_rows,
)
from rinchess_rl.model import ModelInputs, build_model, prepare, preset  # noqa: E402

FOOLS_MATE = Start(moves="f2f3 e7e5 g2g4")
SIDE = CONTEXT_FIELDS.index("side_to_move")


def play(starts: list[Start], names: list[str | None], cap: int | None = None) -> ChessTransitions:
    """Play one named action in each slot, or none."""
    env = VectorChessEnv(len(starts), draw_policy="explicit", max_plies=cap, history=8)
    before = env.reset(starts)
    actions = np.array(
        [-1 if n is None else env.action_names(slot).index(n) for slot, n in enumerate(names)]
    )
    result = env.step(actions, before.generation)
    return record_step(before, actions, result, perspective=env.perspective)


def mate_and_cutoff() -> ChessTransitions:
    """Return a mate on the last allowed ply and a cutoff."""
    return play([FOOLS_MATE, Start()], ["d8h4", "e2e4"], cap=1)


def agent(seed: int = 0, blocks: int = 1) -> Agent:
    return Agent(build_model(preset("tiny", blocks=blocks), seed=seed))


def test_rows_are_what_the_environment_reported() -> None:
    found = play(
        [Start(), FOOLS_MATE, Start(moves=f"{KNIGHTS} {KNIGHTS}"), Start()],
        [None, "d8h4", "claim:threefold-repetition", "g1f3"],
        cap=1,
    )
    assert [END_REASONS[code] for code in found.reason] == [
        "checkmate", "threefold-repetition", "max-plies",
    ]  # fmt: skip
    assert found.reward.tolist() == [1.0, 0.0, 0.0]
    assert found.terminated.tolist() == [True, True, False]
    assert found.truncated.tolist() == [False, False, True]
    assert found.before.context[:, SIDE].tolist() == [1, 0, 0]
    assert found.after.context[2, SIDE] == 1
    # Kind, rule, from, to, promotion, as the player who acts sees them: Black's d8h4 is d1h5.
    assert found.codes.tolist() == [[1, 0, 3, 39, 0], [2, 1, 64, 64, 0], [1, 0, 6, 21, 0]]


def test_mate_is_final_and_a_cutoff_is_not() -> None:
    player = agent()
    learner: Learner[ModelInputs] = Learner(player)
    batch = mate_and_cutoff().encode(player)
    assert batch.next_legal is not None
    assert batch.next_legal.sum().item() == 20  # Only the successor of the cutoff.
    # The value after e2e4 for Black, from a position that was never reset.
    position = VectorChessEnv(1, history=8).reset(Start(moves="e2e4"))
    with torch.no_grad():
        best = player(player.prepare(position, perspective="actor"))[0].max().item()
    assert abs(best) > 1e-3
    report = learner.compute_gradients(batch)
    assert report.targets.tolist() == pytest.approx([1.0, -best], abs=1e-6)


def test_successors_belong_to_the_other_player() -> None:
    env = VectorChessEnv(32, draw_policy="explicit", history=8)
    before = env.reset([Start(), Start(CASTLING), Start(EN_PASSANT), Start(PROMOTION)] * 8)
    for _ in range(12):
        actions = env.random_actions(2)
        result = env.step(actions, before.generation)
        found = record_step(before, actions, result, perspective="actor")
        live = ~found.terminated
        assert (found.before.context[live, SIDE] + found.after.context[live, SIDE] == 1).all()
        found.encode(agent())
        before = (
            env.reset(slots=done)
            if len(done := np.flatnonzero(result.done))
            else (result.observation)
        )


def test_contradictory_records_are_errors() -> None:
    good = play([Start(), FOOLS_MATE], ["e2e4", "d8h4"])
    player = agent()
    good.encode(player)
    codes = good.codes.copy()
    codes[0, 3] += 1
    with pytest.raises(ValueError, match="descriptor"):
        replace(good, codes=codes).encode(player)
    with pytest.raises(ValueError, match="descriptor"):
        replace(good, action=good.action + 1).encode(player)
    with pytest.raises(ValueError, match="descriptor"):
        replace(good, action=good.action + 500).encode(player)
    context = good.after.context.copy()
    context[0, SIDE] = 0
    with pytest.raises(ValueError, match="other player"):
        replace(good, after=change(good.after, context=context)).encode(player)
    with pytest.raises(ValueError, match="actor"):
        replace(good, perspective="absolute").encode(player)


def test_nothing_played_is_no_batch() -> None:
    with pytest.raises(ValueError, match="no slot"):
        play([Start()], [None])


def test_rows_lose_only_padding() -> None:
    env = VectorChessEnv(3, history=8)
    seen = env.reset([Start(), Start("8/8/4k3/8/8/3QK3/8/8 b - - 0 1"), Start()])
    few = take_rows(seen, np.array([1]))
    assert few.legal_mask.shape == (1, seen.action_count[1])
    assert few.legal_mask.all()
    for field in fields(Observation):
        whole, part = getattr(seen, field.name)[1], getattr(few, field.name)[0]
        assert np.array_equal(whole[: len(part)] if whole.ndim else whole, part), field.name


def test_batches_reach_the_network_without_the_color() -> None:
    transitions = mate_and_cutoff()
    seen = []
    player = agent()
    hook = player.network.context.register_forward_pre_hook(
        lambda _, arguments: seen.append(arguments[0][:, SIDE].tolist())
    )
    Learner[ModelInputs](player).update(transitions.encode(player))
    hook.remove()
    # Both networks for the successor, then the online one for what is trained. The target
    # network was copied together with the hook.
    assert [len(sides) for sides in seen] == [1, 1, 2]
    assert all(not any(sides) for sides in seen)
    assert transitions.before.context[:, SIDE].any()


def test_the_target_network_keeps_the_policy() -> None:
    for side in ("hidden", "visible"):
        policy = InputPolicy(side_to_move=side)
        learner: Learner[ModelInputs] = Learner(Agent(agent().network, policy))
        assert isinstance(learner.target, Agent)
        assert learner.target.policy == policy


def test_mean_values_are_separated_by_color() -> None:
    value = torch.tensor([0.5, -1.0, 0.25, 0.0])
    side = np.array([0, 1, 0, 1])
    found = mean_by_color(value, side)
    assert (found.white, found.black) == (0.375, -0.5)
    assert (found.white_rows, found.black_rows) == (2, 2)
    only = mean_by_color(value[:1], side[:1])
    assert (only.white, only.black, only.black_rows) == (0.5, None, 0)


def test_the_diagnostic_uses_the_true_color_although_the_agent_does_not() -> None:
    player = agent()
    transitions = mate_and_cutoff()
    report = Learner[ModelInputs](player).compute_gradients(transitions.encode(player))
    found = mean_by_color(report.state_values, transitions.side)
    assert (found.white_rows, found.black_rows) == (1, 1)
    inputs = prepare(transitions.before, player.network.config, perspective="actor")
    expected = player.evaluate(inputs).value
    assert expected is not None
    assert [found.black, found.white] == pytest.approx(expected.tolist(), abs=1e-6)


def test_one_real_update_of_tiny() -> None:
    player = Agent(build_model(preset("tiny"), seed=0))
    learner: Learner[ModelInputs] = Learner(player)
    before = {name: tensor.clone() for name, tensor in player.state_dict().items()}
    report = learner.update(mate_and_cutoff().encode(player))
    assert (report.update, report.learning_rate) == (1, 3e-5)
    assert report.loss > 0
    assert report.gradient_norm > 0
    after = player.state_dict()
    changed = [name for name in before if not torch.equal(before[name], after[name])]
    assert len(changed) == len(list(player.parameters()))
    target = learner.target.state_dict()
    for name, old in before.items():
        expected = 0.995 * old + 0.005 * after[name]
        assert torch.allclose(target[name], expected, rtol=0, atol=1e-7), name


def test_a_small_network_finds_the_mate_that_it_was_shown() -> None:
    """Overfit all answers to one position. Deterministic, and no measure of strength."""
    env = VectorChessEnv(1, draw_policy="explicit", history=8)
    env.reset(FOOLS_MATE)
    names = env.action_names(0)
    player = agent()
    batch = play([FOOLS_MATE] * len(names), list(names)).encode(player)
    rate = LearnerConfig(first_rate=1e-3, last_rate=1e-3)
    learner: Learner[ModelInputs] = Learner(player, rate)
    first = learner.update(batch).loss
    for _ in range(59):
        last = learner.update(batch).loss
    assert last < 0.5 * first
    with torch.no_grad():
        q = player(player.prepare(env.observe(), perspective="actor"))[0]
    assert names[int(q.argmax())] == "d8h4"
    assert q.max() > 0.5
