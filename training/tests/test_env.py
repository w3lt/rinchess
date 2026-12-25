"""The environment as Python sees it."""

import threading
import time
from dataclasses import fields

import numpy as np
import pytest
from rinchess_rl import (
    CONTEXT_FIELDS,
    END_REASONS,
    MODEL_INPUTS,
    NO_ACTION,
    BatchError,
    Observation,
    Start,
    StepResult,
    VectorChessEnv,
)
from rinchess_rl._native import Game

FILES = "abcdefgh"
KNIGHTS = "g1f3 g8f6 f3g1 f6g8"


def square(name: str) -> int:
    return FILES.index(name[0]) + 8 * (int(name[1]) - 1)


def arrays(value: Observation | StepResult) -> dict[str, np.ndarray]:
    names = [field.name for field in fields(value) if field.name != "observation"]
    return {name: getattr(value, name) for name in names}


def assert_same(a: Observation | StepResult, b: Observation | StepResult) -> None:
    for name, array in arrays(a).items():
        np.testing.assert_array_equal(array, arrays(b)[name], err_msg=name)


@pytest.mark.parametrize("history", [1, 4, 8])
def test_contract(history: int) -> None:
    env = VectorChessEnv(5, history=history)  # type: ignore[arg-type]
    observation = env.reset()
    m = 20
    expected = {
        "pieces": ((5, 64), np.uint8),
        "history_pieces": ((5, history, 64), np.uint8),
        "history_valid": ((5, history), np.bool_),
        "context": ((5, 11), np.int32),
        "from_square": ((5, m), np.uint8),
        "to_square": ((5, m), np.uint8),
        "promotion": ((5, m), np.uint8),
        "action_kind": ((5, m), np.uint8),
        "claim_rule": ((5, m), np.uint8),
        "legal_mask": ((5, m), np.bool_),
        "action_count": ((5,), np.int32),
        "generation": ((5,), np.int64),
    }
    found = arrays(observation)
    assert found.keys() == expected.keys()
    for name, (shape, dtype) in expected.items():
        assert found[name].shape == shape, name
        assert found[name].dtype == dtype, name
        assert found[name].flags.c_contiguous, name
    assert len(CONTEXT_FIELDS) == 11
    result = arrays(env.step(np.zeros(5, np.int64), observation.generation))
    assert {name: array.dtype for name, array in result.items()} == {
        "stepped": np.bool_,
        "actor": np.uint8,
        "reward": np.float32,
        "terminated": np.bool_,
        "truncated": np.bool_,
        "reason": np.uint8,
    }


def test_models_see_no_metadata() -> None:
    allowed = set(MODEL_INPUTS)
    observation = VectorChessEnv(1).reset()
    assert observation.model_inputs().keys() == allowed
    assert arrays(observation).keys() - allowed == {"action_count", "generation"}
    # Neither fields nor columns are about where a state comes from or what follows.
    names = allowed | set(CONTEXT_FIELDS)
    words = ["source", "split", "outcome", "result", "eval", "score", "engine", "opening"]
    words += ["ply", "plies", "seed", "node", "reward", "future", "group"]
    assert not [name for name in names for word in words if word in name]


def test_equal_states_look_equal_whatever_their_origin() -> None:
    # The same position and history from another prefix length and episode length.
    env = VectorChessEnv(3, max_plies=50)
    observation = env.reset([Start(moves="e2e4 e7e5"), Start(moves="e2e4"), Start()])
    e7e5 = env.action_names(1).index("e7e5")
    e2e4 = env.action_names(2).index("e2e4")
    observation = env.step(np.array([-1, e7e5, e2e4]), observation.generation).observation
    e7e5 = env.action_names(2).index("e7e5")
    observation = env.step(np.array([-1, -1, e7e5]), observation.generation).observation
    assert [env.diagnostics(slot)["plies"] for slot in range(3)] == [0, 1, 2]
    for name, array in observation.model_inputs().items():
        np.testing.assert_array_equal(array[0], array[1], err_msg=name)
        np.testing.assert_array_equal(array[0], array[2], err_msg=name)


def test_the_actor_changes_after_e2e4() -> None:
    env = VectorChessEnv(1, history=4)
    before = env.reset()
    action = env.action_names(0).index("e2e4")
    assert before.from_square[0, action] == square("e2")
    result = env.step(np.array([action]), before.generation)
    after = result.observation
    assert (result.actor[0], result.reward[0], bool(result.done[0])) == (0, 0.0, False)
    # Black sees the own king on e1 and the white pawn from e4 on e5.
    assert after.context[0, 0] == 1
    assert after.pieces[0, square("e1")] == 6
    assert after.pieces[0, square("e5")] == 7
    assert after.context[0, CONTEXT_FIELDS.index("en_passant_target")] == square("e6")
    # e7e5 has the numbers of e2e4.
    reply = env.action_names(0).index("e7e5")
    assert after.from_square[0, reply] == square("e2")
    assert after.to_square[0, reply] == square("e4")
    assert after.history_valid[0].tolist() == [True, True, False, False]


def test_terminated_and_truncated_differ() -> None:
    env = VectorChessEnv(2, max_plies=1)
    observation = env.reset([Start(moves="f2f3 e7e5 g2g4"), Start()])
    actions = [env.action_names(0).index("d8h4"), env.action_names(1).index("e2e4")]
    result = env.step(np.array(actions), observation.generation)
    assert result.reward.tolist() == [1.0, 0.0]
    assert result.terminated.tolist() == [True, False]
    assert result.truncated.tolist() == [False, True]
    assert [END_REASONS[code] for code in result.reason.tolist()] == ["checkmate", "max-plies"]
    assert result.observation.action_count.tolist() == [0, 20]
    assert result.observation.legal_mask.sum(axis=1).tolist() == [0, 20]
    # Both have to be reset.
    for slot in range(2):
        actions = [NO_ACTION, NO_ACTION]
        actions[slot] = 0
        with pytest.raises(BatchError, match=f"slot {slot}"):
            env.step(np.array(actions), result.observation.generation)


def test_claims_are_actions_only_in_explicit_mode() -> None:
    start = Start(moves=f"{KNIGHTS} {KNIGHTS}")
    with pytest.raises(BatchError, match="terminal"):
        VectorChessEnv(1).reset(start)
    assert VectorChessEnv(1).reset(start, allow_terminal=True).action_count[0] == 0

    env = VectorChessEnv(1, draw_policy="explicit")
    observation = env.reset(start)
    names = env.action_names(0)
    claim = names.index("claim:threefold-repetition")
    assert observation.action_kind[0, claim] == 2
    assert observation.from_square[0, claim] == observation.to_square[0, claim] == 64
    result = env.step(np.array([claim]), observation.generation)
    assert result.terminated[0]
    assert result.reward[0] == 0.0
    # Without the history there is nothing to claim.
    env.reset(Start(fen=Game().fen()))
    assert len(env.action_names(0)) == 20


def test_rejected_batches_change_nothing() -> None:
    env = VectorChessEnv(3)
    before = env.reset()
    generation = before.generation
    with pytest.raises(BatchError, match="slot 2"):
        env.step(np.array([0, 0, 20]), generation)
    with pytest.raises(BatchError, match="generation"):
        env.step(np.array([0, 0, 0]), generation - 1)
    with pytest.raises(BatchError):
        env.step(np.array([0, 0]), generation[:2])
    with pytest.raises(TypeError, match="integers"):
        env.step(np.array([0.0, 0.0, 0.0]), generation)
    with pytest.raises(TypeError, match="int64"):
        env.step(np.array([0, 0, 0]), generation.astype(np.float64))
    with pytest.raises(BatchError, match=r"slot 1.*e2e5"):
        env.reset([Start(), Start(moves="e2e5")], [0, 1])
    with pytest.raises(BatchError, match="twice"):
        env.reset(slots=[0, 0])
    with pytest.raises(BatchError, match="history"):
        VectorChessEnv(1, history=2)  # type: ignore[arg-type]
    with pytest.raises(IndexError):
        env.action_names(3)
    assert_same(env.observe(), before)


def test_an_action_for_the_previous_episode_is_stale() -> None:
    env = VectorChessEnv(1)
    old = env.reset()
    index, name = 5, env.action_names(0)[5]
    new = env.reset(Start(moves="e2e4"))
    assert new.legal_mask[0, index]
    assert env.action_names(0)[index] != name
    with pytest.raises(BatchError, match="generation"):
        env.step(np.array([index]), old.generation)
    assert env.step(np.array([index]), new.generation).stepped[0]


def test_inactive_and_selected_slots() -> None:
    env = VectorChessEnv(4)
    observation = env.observe()
    assert observation.action_count.tolist() == [0, 0, 0, 0]
    assert not observation.pieces.any()
    observation = env.reset(slots=[1, 3])
    assert observation.action_count.tolist() == [0, 20, 0, 20]
    assert env.random_actions(0)[[0, 2]].tolist() == [NO_ACTION, NO_ACTION]
    result = env.step(env.random_actions(0), observation.generation)
    assert result.stepped.tolist() == [False, True, False, True]
    observation = env.deactivate([1])
    assert observation.action_count.tolist() == [0, 0, 0, 20]
    assert env.diagnostics(1) == {"slot": 1, "generation": 3, "status": "inactive"}
    diagnostics = env.diagnostics(3)
    assert diagnostics["status"] == "active"
    assert diagnostics["plies"] == 1
    assert len(diagnostics["moves"].split()) == 1


def test_returned_arrays_never_change() -> None:
    env = VectorChessEnv(16, history=8)
    kept = [env.reset()]
    copies = [{name: array.copy() for name, array in arrays(kept[0]).items()}]
    for step in range(30):
        observation = env.step(env.random_actions(1), env.observe().generation).observation
        kept.append(observation)
        copies.append({name: array.copy() for name, array in arrays(observation).items()})
        if step % 10 == 9:
            env.reset(slots=[step % 16])
    # Writing to one array affects neither the others nor the environment.
    current = env.observe()
    kept[-1].pieces[:] = 99
    assert not (current.pieces == 99).any()
    assert not (env.observe().pieces == 99).any()
    copies[-1]["pieces"][:] = 99
    del env
    for observation, copy in zip(kept, copies, strict=True):
        for name, array in arrays(observation).items():
            np.testing.assert_array_equal(array, copy[name], err_msg=name)


@pytest.mark.parametrize("action", [2**63, 2**64 - 2, 2**64 - 1])
@pytest.mark.parametrize("is_current", [False, True])
def test_actions_beyond_int64_are_rejected(action: int, is_current: bool) -> None:
    # 2**64 - 1 has the bits of NO_ACTION, which would skip the slot and its generation.
    env = VectorChessEnv(3)
    before = env.reset()
    state = [env.diagnostics(slot) for slot in range(3)]
    generations = before.generation.copy()
    if not is_current:
        generations[1] += 1
    with pytest.raises(BatchError, match=r"slot 1:|slots \[1\]"):
        env.step(np.array([0, action, 0], np.uint64), generations)
    assert_same(env.observe(), before)
    assert [env.diagnostics(slot) for slot in range(3)] == state
    assert env.step(np.zeros(3, np.uint64), before.generation).stepped.all()


@pytest.mark.parametrize("code", "bhilqBHILQ")
def test_all_integer_types_are_accepted(code: str) -> None:
    env = VectorChessEnv(2)
    actions = np.array([19, 0], code)
    if actions.dtype.kind == "i":
        actions[1] = NO_ACTION
    result = env.step(actions, env.reset().generation)
    np.testing.assert_array_equal(result.stepped, [True, actions.dtype.kind == "u"])


def test_threads_do_not_change_trajectories() -> None:
    def run(workers: int) -> list[Observation | StepResult]:
        env = VectorChessEnv(64, workers=workers, draw_policy="explicit", max_plies=70)
        observation = env.reset()
        history: list[Observation | StepResult] = [observation]
        for _ in range(100):
            result = env.step(env.random_actions(7), observation.generation)
            observation = result.observation
            history += [result, observation]
            if len(done := np.flatnonzero(result.done)):
                observation = env.reset(slots=done)
        return history

    expected = run(1)
    for workers in (2, 4):
        for a, b in zip(expected, run(workers), strict=True):
            assert_same(a, b)


def test_other_python_threads_run_during_native_work() -> None:
    # With one worker, the native code would otherwise keep the lock all the time.
    env = VectorChessEnv(1024, history=8, workers=1)
    env.reset()
    ticks = []
    stop = threading.Event()

    def tick() -> None:
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0)

    thread = threading.Thread(target=tick)
    thread.start()
    try:
        inside = 0
        for _ in range(50):
            begin = time.perf_counter()
            env.observe()
            end = time.perf_counter()
            # Not at the edges, where the lock changes hands anyway.
            margin = (end - begin) / 4
            inside += any(begin + margin < tick < end - margin for tick in ticks[-2000:])
    finally:
        stop.set()
        thread.join()
    assert inside >= 25


def decode(observation: Observation, slot: int, is_black: bool) -> list[str]:
    """Translate the numbers of all actions to UCI notation."""
    names = []
    flip = 56 if is_black else 0
    for index in range(int(observation.action_count[slot])):
        source = int(observation.from_square[slot, index]) ^ flip
        target = int(observation.to_square[slot, index]) ^ flip
        assert observation.action_kind[slot, index] == 1
        names.append(
            f"{FILES[source % 8]}{source // 8 + 1}{FILES[target % 8]}{target // 8 + 1}"
            + ["", "n", "b", "r", "q"][observation.promotion[slot, index]]
        )
    return names


def test_a_hundred_thousand_transitions_agree_with_scalar_games() -> None:
    slots, transitions = 256, 0
    env = VectorChessEnv(slots, max_plies=120)
    observation = env.reset()
    games = [Game() for _ in range(slots)]
    prefixes: list[list[str]] = [[] for _ in range(slots)]
    ended = {"terminated": 0, "truncated": 0}
    while transitions < 100_000:
        actions = env.random_actions(2024)
        result = env.step(actions, observation.generation)
        for slot, game in enumerate(games):
            names = decode(observation, slot, bool(observation.context[slot, 0]))
            context = f"seed 2024, slot {slot}, moves {' '.join(prefixes[slot])}"
            assert sorted(names) == sorted(game.legal_moves()), context
            name = names[actions[slot]]
            game.play(name)
            prefixes[slot].append(name)
            claimable = any(map(game.can_claim, ("threefold-repetition", "fifty-move-rule")))
            is_over = game.is_over() or claimable
            assert result.terminated[slot] == is_over, context
            assert result.truncated[slot] == (not is_over and len(prefixes[slot]) == 120), context
            assert result.reward[slot] == (1.0 if game.is_checkmate() else 0.0), context
        transitions += slots
        observation = result.observation
        ended["terminated"] += int(result.terminated.sum())
        ended["truncated"] += int(result.truncated.sum())
        if len(done := np.flatnonzero(result.done)):
            observation = env.reset(slots=done)
            for slot in done.tolist():
                games[slot] = Game()
                prefixes[slot] = []
    assert min(ended.values()) > 0
