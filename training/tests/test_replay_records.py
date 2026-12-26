"""Games as records: identity, recording, verification, and rows that equal live play."""

import json
from dataclasses import fields, replace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from replay_cases import (  # noqa: E402
    KNIGHTS,
    PAIR,
    RULES,
    assert_same_observations,
    assert_same_rows,
    cut,
    every_row,
    planned,
    play,
)
from replay_games import Driver, reference_rows, stack  # noqa: E402
from rinchess_rl import END_REASONS, BatchError  # noqa: E402
from rinchess_rl.learning import Agent, ChessTransitions, Learner, record_step  # noqa: E402
from rinchess_rl.learning.transitions import ACTION_FIELDS  # noqa: E402
from rinchess_rl.model import ModelInputs, build_model, preset  # noqa: E402
from rinchess_rl.replay import (  # noqa: E402
    PILOT_RULES,
    Episode,
    EpisodeError,
    GameId,
    GameRules,
    Lineage,
    PlannedGame,
    Recorder,
    ReplayMemory,
    Source,
    TransitionId,
    canonical_pair,
    from_uci,
    rebuild,
    stream,
    to_uci,
    verify,
)

FOOLS_MATE = "f2f3 e7e5 g2g4 d8h4"


def without_repetition(plies: int, start: str = "g1f3 g8f6 b1c3 b8c6") -> str:
    """Return moves of pieces that neither capture nor repeat a position three times."""
    import chess

    board = chess.Board()
    for move in start.split():
        board.push_uci(move)
    seen = {board.epd()}
    generator = np.random.default_rng(1)
    while board.halfmove_clock < plies:
        moves = [
            move
            for move in board.legal_moves
            if not board.is_zeroing(move) and not board.gives_check(move)
        ]
        for index in generator.permutation(len(moves)):
            board.push(moves[index])
            if board.epd() not in seen:
                break
            board.pop()
        else:
            raise AssertionError("no way on")
        seen.add(board.epd())
    return " ".join(move.uci() for move in board.move_stack)


# Identity


def test_identities_are_ordered_by_what_they_name() -> None:
    ids = [
        GameId("run", generation, pair, start, leg)
        for generation in (2, 10)
        for pair in (("a", "b"), ("a", "c"))
        for start in (3, 12)
        for leg in (0, 1)
    ]
    assert sorted(ids[::-1]) == ids
    assert TransitionId(ids[0], 9) < TransitionId(ids[0], 10) < TransitionId(ids[1], 0)
    assert (ids[0].white, ids[0].black) == ("a", "b")
    assert (ids[1].white, ids[1].black) == ("b", "a")
    assert canonical_pair("b", "a") == ("a", "b")
    with pytest.raises(ValueError, match="different"):
        canonical_pair("a", "a")


def test_streams_are_named_by_unambiguous_text() -> None:
    first = [stream(1, "start", 1, "a", "bc", 0).below(1 << 40) for _ in range(2)]
    assert first[0] == first[1]
    others = [
        stream(2, "start", 1, "a", "bc", 0),
        stream(1, "play", 1, "a", "bc", 0),
        stream(1, "start", 1, "ab", "c", 0),
        stream(1, "start", 1, "a", "bc", 1),
        stream(1, "start", 1, "a", "bc", "0"),
    ]
    assert len({first[0], *(one.below(1 << 40) for one in others)}) == 6


def test_the_generator_is_the_documented_one() -> None:
    """SplitMix64 seeded by FNV-1a of the key, and Lemire's method for bounds."""
    mask = (1 << 64) - 1

    def step(state: int) -> tuple[int, int]:
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return state, z ^ (z >> 31)

    name = 0xCBF29CE484222325
    key = json.dumps(["rinchess-replay", 1, "play", 3, "ä", 1], separators=(",", ":"))
    for byte in key.encode():
        name = ((name ^ byte) * 0x100000001B3) & mask
    _, state = step(7 ^ name)
    generator = stream(7, "play", 3, "ä", 1)
    for bound in [1, 2, 3, 1000, 1 << 63, (1 << 63) + 1] * 5:
        assert generator.state == state
        while True:
            state, bits = step(state)
            if (bits * bound) & mask >= ((1 << 64) - bound) % bound:
                break
        assert generator.below(bound) == bits * bound >> 64
    state, bits = step(state)
    assert generator.unit() == (bits >> 11) / 2**53
    with pytest.raises(ValueError, match="empty"):
        generator.below(0)


def test_packed_moves_are_text_again() -> None:
    moves = "e2e4 a7a8q h2h1n a7b8r b2a1b e1g1"
    assert to_uci(from_uci(moves)) == moves
    assert len(from_uci(moves)) == 12
    assert to_uci(from_uci("")) == ""


def test_pilot_rules_are_explicit_and_others_possible() -> None:
    assert GameRules("explicit", 400, "actor", 8) == PILOT_RULES
    assert replace(PILOT_RULES, max_plies=200).environment(2).max_plies == 200
    for changes in ({"max_plies": 0}, {"max_plies": 1 << 16}, {"history": 2}, {"draw_policy": "x"}):
        with pytest.raises(ValueError, match=next(iter(changes))):
            replace(PILOT_RULES, **changes)


def test_contradictory_starts_are_errors() -> None:
    parent = GameId("test", 0, ("anna", "ben"), 0, 0)
    alternative: dict[str, Any] = {
        "requested": Source.ALTERNATIVE,
        "realized": Source.ALTERNATIVE,
        "lineage": Lineage(parent, 0, replacement="d2d4"),
    }
    planned("d2d4", **alternative)
    reverse: dict[str, Any] = {
        "requested": Source.REVERSE,
        "realized": Source.REVERSE,
        "lineage": Lineage(parent, 3, distance=1),
        "bucket": (1, 4),
    }
    planned("d2d4", **reverse)
    wrong: list[dict[str, Any]] = [
        {"pair": ("ben", "anna")},
        {"pair": ("anna", "anna")},
        {"generation": -1},
        {"ordinal": -1},
        {"realized": Source.STANDARD},
        {"fallback": "none"},
        {"lineage": Lineage(parent, 0, replacement="d2d4")},
        alternative | {"lineage": None},
        alternative | {"lineage": Lineage(parent, 0, distance=1)},
        alternative | {"lineage": Lineage(replace(parent, generation=1), 0, replacement="d2d4")},
        alternative | {"lineage": Lineage(replace(parent, run="other"), 0, replacement="d2d4")},
        alternative | {"lineage": Lineage(replace(parent, pair=("a", "b")), 0, replacement="d2d4")},
        {"bucket": (1, 4)},
        reverse | {"bucket": None},
        reverse | {"bucket": (2, 4)},
        reverse | {"bucket": (0, 4), "lineage": Lineage(parent, 4, distance=0)},
        reverse | {"lineage": Lineage(parent, 3, distance=5)},
    ]
    for changes in wrong:
        with pytest.raises(ValueError, match="start"):
            planned("d2d4", **changes)
    with pytest.raises(ValueError, match="start"):
        planned("d2d4", requested=Source.STANDARD, realized=Source.STANDARD)
    with pytest.raises(ValueError, match="leg"):
        PlannedGame(planned(), 2)


# Rows equal live play


PROMOTING = "a2a4 b7b5 a4b5 a7a6 b5a6 b8c6 a6a7 a8b8"
THREEFOLD = "claim:threefold-repetition"
LINES: dict[str, tuple[str, str, int, str]] = {
    "mate": ("", FOOLS_MATE, 40, "checkmate"),
    "mate at the cap": ("f2f3 e7e5", "g2g4 d8h4", 2, "checkmate"),
    "cutoff": ("", "e2e4 e7e5 g1f3", 3, "max-plies"),
    "both castlings": (
        "e2e4 e7e5 g1f3 b8c6 f1c4 d7d6",
        "e1g1 c8g4 h2h3 d8d7 a2a3 e8c8",
        6,
        "max-plies",
    ),
    "en passant": ("e2e4 a7a6 e4e5 d7d5", "e5d6 e7d6", 2, "max-plies"),
    "quiet underpromotion": (PROMOTING, "a7a8n b8a8", 2, "max-plies"),
    "capture underpromotion": (PROMOTING, "a7b8b c6b8", 2, "max-plies"),
    "threefold now": (f"{KNIGHTS} {KNIGHTS}", THREEFOLD, 40, "threefold-repetition"),
    "threefold declared": (
        KNIGHTS,
        "g1f3 g8f6 f3g1 claim:threefold-repetition:f6g8",
        40,
        "threefold-repetition",
    ),
    "claim declined": (f"{KNIGHTS} {KNIGHTS}", "e2e4 e7e5", 2, "max-plies"),
    "fivefold": (f"{KNIGHTS} {KNIGHTS}", f"{KNIGHTS} {KNIGHTS}", 40, "fivefold-repetition"),
}  # fmt: skip


@pytest.mark.parametrize("name", LINES)
def test_rows_of_special_games_equal_the_reference(name: str) -> None:
    moves, script, cap, reason = LINES[name]
    episode = play(planned(moves, rules=replace(RULES, max_plies=cap)), script)
    assert END_REASONS[episode.end.reason] == reason
    assert episode.plies == len(script.split())
    rows = every_row([episode])
    assert_same_rows(rebuild(rows), reference_rows(rows, episode.start.rules), name)


def test_black_promotions_are_seen_by_black() -> None:
    moves = "g2g4 h7h5 a2a3 h5g4 h2h3 g4h3 a3a4 h3h2 a4a5"
    episode = play(planned(moves, rules=replace(RULES, max_plies=1)), "h2g1n")
    assert np.frombuffer(episode.actions, np.uint8).tolist() == [1, 0, 55, 62, 1]
    rows = every_row([episode])
    assert_same_rows(rebuild(rows), reference_rows(rows, episode.start.rules))


@pytest.mark.parametrize("claim", ["claim:fifty-move-rule", "declared"])
def test_fifty_move_claims_need_the_clock_of_the_whole_history(claim: str) -> None:
    plies = 100 if claim != "declared" else 99
    start = planned(without_repetition(plies))
    env = RULES.environment(1)
    env.reset([PlannedGame(start, 0).env_start])
    if claim == "declared":
        claim = next(n for n in env.action_names(0) if n.startswith("claim:fifty-move-rule:"))
    episode = play(start, claim)
    assert END_REASONS[episode.end.reason] == "fifty-move-rule"
    assert (episode.plies, episode.end.reward, episode.end.terminated) == (1, 0.0, True)
    rows = every_row([episode])
    found = rebuild(rows)
    assert_same_rows(found, reference_rows(rows, RULES))
    # The declared move was not played.
    assert np.array_equal(found.before.pieces, found.after.pieces)


def test_repetitions_older_than_the_frames_are_known() -> None:
    line = "b1c3 b8c6 g1f3 g8f6 c3b1 c6b8 f3g1 f6g8"
    start = planned(f"{line} {line}")
    episode = play(start, "claim:threefold-repetition")
    seen = rebuild([(episode, 0)]).before
    assert seen.context[0, 8] == 3
    frames = [frame.tobytes() for frame in seen.history_pieces[0]]
    assert len(set(frames)) == 8  # Nothing in the frames shows a repetition.


def test_seeded_games_equal_the_reference_and_the_live_rows() -> None:
    """Every ply of random games, also of those that begin in other games."""
    for rules in (RULES, replace(RULES, draw_policy="auto", history=4, max_plies=150)):
        games = [
            PlannedGame(planned(moves, ordinal, rules=rules), leg)
            for ordinal, moves in enumerate(["", "e2e4 e7e5 g1f3", KNIGHTS])
            for leg in (0, 1)
        ]
        # What the learner of phase IV-C.1 would have seen while these games were played.
        env = rules.environment(len(games))
        recorder = Recorder(env, rules)
        observation = recorder.begin(dict(enumerate(games)))
        live: dict[tuple[int, int], ChessTransitions] = {}
        ply = 0
        while (actions := env.random_actions(5)).max() >= 0:
            result = recorder.step(actions, observation.generation)
            for slot in np.flatnonzero(result.stepped).tolist():
                alone = replace(result, stepped=np.arange(len(games)) == slot)
                live[slot, ply] = record_step(
                    observation, actions, alone, perspective=env.perspective
                )
            observation = result.observation
            ply += 1
        episodes = [recorder.finish(slot) for slot in range(len(games))]
        rows = every_row(episodes)
        assert len(rows) == len(live) > 200
        order = np.random.default_rng(0).permutation(len(rows))
        shuffled = [rows[index] for index in order]
        found = rebuild(shuffled)
        assert_same_rows(found, stack([live[episodes.index(e), ply] for e, ply in shuffled]))
        few = shuffled[:40]
        assert_same_rows(rebuild(few), reference_rows(few, rules))


def test_batches_of_every_kind_equal_the_reference() -> None:
    mate = play(planned(), FOOLS_MATE)
    game = cut(planned("e2e4"), 30)
    batches = {
        "one row": [(game, 7)],
        "one terminal row": [(mate, 3)],
        "all terminal": [(mate, 3), (mate, 3)],
        "duplicates out of order": [(game, 20), (mate, 0), (game, 3), (game, 20), (mate, 3)],
    }
    for name, rows in batches.items():
        rows = [(replace(e, start=replace(e.start, rules=game.start.rules)), p) for e, p in rows]
        assert_same_rows(rebuild(rows), reference_rows(rows, game.start.rules), name)


def test_prepared_inputs_and_targets_are_those_of_live_play() -> None:
    agent = Agent(build_model(preset("tiny", blocks=1), seed=0)).eval()
    episodes = [play(planned(), FOOLS_MATE), cut(planned("e2e4", 1), 40, seed=3)]
    rows = every_row(episodes)
    batches = [found.encode(agent) for found in (rebuild(rows), reference_rows(rows, RULES))]
    for one, two in zip(*map(vars_of, batches), strict=True):
        assert torch.equal(one, two)
    reports = [Learner[ModelInputs](agent).compute_gradients(batch) for batch in batches]
    assert torch.equal(reports[0].targets, reports[1].targets)
    assert reports[0].targets[3] == 1.0


def vars_of(batch: Any) -> list[Any]:
    """Return all tensors of a batch."""
    inputs = [getattr(batch.inputs, name) for name in batch.inputs.__slots__]
    following = [getattr(batch.next_inputs, name) for name in batch.next_inputs.__slots__]
    values = [batch.legal, batch.action, batch.reward, batch.terminated, batch.truncated]
    return [t for t in [*inputs, *following, *values, batch.next_legal] if t is not None]


# Recording


def begun(cap: int = 40) -> tuple[Recorder, Any, Any]:
    rules = replace(RULES, max_plies=cap)
    env = rules.environment(3)
    recorder = Recorder(env, rules)
    starts = [planned("", 0, rules=rules), planned("f2f3 e7e5 g2g4", 1, rules=rules)]
    seen = recorder.begin({slot: PlannedGame(start, 0) for slot, start in enumerate(starts)})
    return recorder, env, seen


def test_only_slots_that_acted_are_recorded() -> None:
    recorder, env, seen = begun()
    actions = np.array([-1, env.action_names(1).index("d8h4"), -1])
    result = recorder.step(actions, seen.generation)
    # Slot 1 is over, slot 2 was never active.
    recorder.step(np.array([0, -1, -1]), result.observation.generation)
    mate = recorder.finish(1)
    assert (mate.plies, mate.end.reward, END_REASONS[mate.end.reason]) == (1, 1.0, "checkmate")
    with pytest.raises(EpisodeError, match="not over"):
        recorder.finish(0)
    with pytest.raises(EpisodeError, match="no game"):
        recorder.finish(1)


def everything(env: Any) -> list[bytes]:
    """Return the complete state of all slots that can be observed."""
    seen = env.observe()
    return [getattr(seen, field.name).tobytes() for field in fields(seen)]


def test_steps_that_do_not_continue_a_game_are_errors() -> None:
    recorder, env, seen = begun()
    actions = np.array([0, 0, -1])
    first = recorder.step(actions, seen.generation)
    state = everything(env)
    with pytest.raises(EpisodeError, match="slot 0"):
        recorder.step(actions, seen.generation)  # Chosen for an older observation.
    for wrong in (np.array([0, 0]), np.array([[0, 0, -1]])):
        with pytest.raises(EpisodeError, match="each of the 3 slots"):
            recorder.step(wrong, first.observation.generation)
    with pytest.raises(BatchError):
        recorder.step(np.array([0, 999, -1]), first.observation.generation)
    assert everything(env) == state
    # Nothing of the rejected steps was kept.
    recorder.step(actions, first.observation.generation)
    assert [len(game.actions) for game in recorder._open.values()] == [10, 10]


@pytest.mark.parametrize("behind", ["step", "reset", "deactivate"])
def test_changes_behind_the_recorder_end_the_recording_of_a_slot(behind: str) -> None:
    recorder, env, seen = begun()
    if behind == "step":
        env.step(np.array([0, -1, -1]), seen.generation)
    elif behind == "reset":
        env.reset(slots=[0])
    else:
        env.deactivate([0])
        env.reset(slots=[0])
    current = env.observe().generation
    state = everything(env)
    # Neither the generation of the environment nor that of the recorder is accepted.
    with pytest.raises(EpisodeError, match="slot 0"):
        recorder.step(np.array([0, 0, -1]), current)
    with pytest.raises(BatchError):
        recorder.step(np.array([0, 0, -1]), seen.generation)
    assert everything(env) == state
    recorder.step(np.array([-1, 0, -1]), current)  # The other game is not affected.


@pytest.mark.parametrize(
    "change", ["nothing", "observation before", "observation after", "actions after"]
)
def test_the_executed_action_is_recorded_at_a_cutoff(change: str) -> None:
    """After a cutoff, no later action can reveal that another one was recorded.

    An earlier version was told the observation, the actions, and the result of a step, and
    accepted d2d4 after e2e4 had been played.
    """
    rules = replace(RULES, max_plies=1)
    env = rules.environment(1)
    recorder = Recorder(env, rules)
    seen = recorder.begin({0: PlannedGame(planned(rules=rules), 0)})
    names = env.action_names(0)
    played, other = names.index("e2e4"), names.index("d2d4")
    actions = np.array([played])

    def swap() -> None:
        for squares in (seen.from_square, seen.to_square):
            squares[0, [played, other]] = squares[0, [other, played]]

    if change == "observation before":
        swap()
    result = recorder.step(actions, seen.generation)
    if change == "observation after":
        swap()
    if change == "actions after":
        actions[0] = other
    episode = recorder.finish(0)
    assert np.frombuffer(episode.actions, np.uint8).tolist() == [1, 0, 12, 28, 0]
    assert_same_observations(rebuild([(episode, 0)]).after, result.observation)
    memory = ReplayMemory("test", PAIR, rules, seed=0)
    assert memory.commit(1, [episode]).endings == {"max-plies": 1}


def test_declared_claims_are_recorded_with_their_own_move() -> None:
    # All of them end the game in the same position, so comparing positions would not help.
    start = planned(without_repetition(99))
    env = RULES.environment(1)
    recorder = Recorder(env, RULES)
    recorder.begin({0: PlannedGame(start, 0)})
    claims = [i for i, name in enumerate(env.action_names(0)) if name.startswith("claim:")]
    found = set()
    for number, action in enumerate(claims):
        if number:
            recorder.begin({0: PlannedGame(start, 0)})
        seen = env.observe()
        recorder.step(np.array([action]), seen.generation)
        episode = recorder.finish(0)
        assert episode.actions == bytes(getattr(seen, name)[0, action] for name in ACTION_FIELDS)
        found.add(episode.actions)
    assert len(found) == len(claims) > 5


def test_games_are_bound_to_free_slots_and_the_same_rules() -> None:
    recorder, env, _ = begun()
    with pytest.raises(EpisodeError, match="slot 1"):
        recorder.begin({1: PlannedGame(planned("", 2, rules=recorder.rules), 0)})
    with pytest.raises(EpisodeError, match="rules"):
        recorder.begin({2: PlannedGame(planned("", 2, rules=PILOT_RULES), 0)})
    illegal = planned("e2e5", 2, rules=recorder.rules)
    with pytest.raises(BatchError):
        recorder.begin({2: PlannedGame(illegal, 0)})
    recorder.begin({2: PlannedGame(planned("", 2, rules=recorder.rules), 0)})
    with pytest.raises(EpisodeError, match="environment"):
        Recorder(env, PILOT_RULES)
    unbound = Recorder(env, recorder.rules)
    with pytest.raises(EpisodeError, match="no game"):
        unbound.step(np.array([0, -1, -1]), env.observe().generation)


def test_the_last_row_survives_an_immediate_reset() -> None:
    recorder, env, seen = begun(cap=1)
    actions = np.array([0, 0, -1])
    result = recorder.step(actions, seen.generation)
    live = record_step(seen, actions, result, perspective="actor")
    episodes = [recorder.finish(0), recorder.finish(1)]
    env.reset()
    found = rebuild([(episodes[0], 0), (episodes[1], 0)])
    assert_same_rows(found, live)
    assert found.truncated.all()
    assert (found.after.action_count > 0).all()


# Verification


def test_verification_finds_every_kind_of_forgery() -> None:
    good = play(planned("f2f3 e7e5"), "g2g4 d8h4")
    verify([good])
    end = good.end

    def forge(offset: int, value: int) -> bytes:
        return good.actions[:offset] + bytes([value]) + good.actions[offset + 1 :]

    wrong = {
        "nothing was played": replace(good, actions=b""),
        "not over": replace(good, actions=good.actions[:5]),
        "action 1": replace(good, actions=forge(8, 1)),
        "action 0": replace(good, actions=forge(0, 3)),
        "follows": replace(good, actions=good.actions + good.actions[:5]),
        "move 0": replace(good, start=planned("e2e5")),
        "ended": replace(good, end=replace(end, reward=0.0)),
        "ended with": replace(good, end=replace(end, terminated=False, truncated=True)),
        "ended with ": replace(good, end=replace(end, reason=2)),
        "five bytes": replace(good, actions=good.actions + b"\0"),
    }
    for message, episode in wrong.items():
        with pytest.raises(EpisodeError, match=message):
            verify([good, episode])


def test_a_returned_batch_does_not_share_memory_with_the_record() -> None:
    episode = cut(planned("e2e4"), 12)
    rows = every_row([episode])
    first, second = rebuild(rows), rebuild(rows)
    copy = rebuild(rows)
    for array in (first.before.pieces, first.after.context, first.codes, first.action):
        array[:] = 0
    first.reward[:] = 9
    assert_same_rows(second, copy)
    assert_same_rows(rebuild(rows), copy)


def test_slots_do_not_matter_to_a_driver() -> None:
    games = [PlannedGame(planned("", ordinal), leg) for ordinal in range(5) for leg in (0, 1)]

    def play_all(order: list[int], slots: int, reverse: bool = False) -> dict[GameId, bytes]:
        found: list[Episode] = Driver(3).play(
            games[::-1] if reverse else games, RULES, slots=slots, order=order
        )
        return {episode.id: episode.actions for episode in found}

    expected = play_all(list(range(10)), 10)
    assert len(set(expected.values())) == 10  # Also the two legs differ.
    assert play_all([2, 0, 1], 3) == expected
    assert play_all(list(range(10))[::-1], 10, reverse=True) == expected
