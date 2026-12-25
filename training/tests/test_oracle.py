"""Comparison with python-chess, an independent implementation of the rules."""

import chess
import numpy as np
import pytest
from rinchess_rl import CONTEXT_FIELDS, Start, VectorChessEnv, pair_features
from rinchess_rl.env import DrawPolicy, Perspective

STARTS = [
    Start(),
    Start(moves="e2e4 c7c5 e4e5 d7d5"),
    Start(moves="g1f3 g8f6 f3g1 f6g8 g1f3 g8f6"),
    Start(fen="r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    Start(fen="r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"),
    Start(fen="8/8/8/8/k2Pp2Q/8/8/3K4 b - d3 0 1"),
    Start(fen="n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1"),
    Start(fen="4k3/8/8/8/8/8/8/R3K3 w Q - 90 70"),
]
RULES = {1: "threefold-repetition", 2: "fifty-move-rule"}


def board_codes(board: chess.Board, *, flip: bool) -> np.ndarray:
    codes = np.zeros(64, np.uint8)
    for square, piece in board.piece_map().items():
        is_first = piece.color != flip
        codes[square ^ (56 if flip else 0)] = piece.piece_type + (0 if is_first else 6)
    return codes


def expected_actions(board: chess.Board, *, claims: bool) -> set[str]:
    names = {move.uci() for move in board.legal_moves}
    if not claims:
        return names
    if board.is_repetition(3):
        names.add("claim:threefold-repetition")
    if board.halfmove_clock >= 100:
        names.add("claim:fifty-move-rule")
    for move in list(board.legal_moves):
        board.push(move)
        if board.is_repetition(3):
            names.add(f"claim:threefold-repetition:{move.uci()}")
        if board.halfmove_clock >= 100:
            names.add(f"claim:fifty-move-rule:{move.uci()}")
        board.pop()
    return names


def is_dead(board: chess.Board) -> bool:
    return board.is_insufficient_material()


@pytest.mark.parametrize("perspective", ["actor", "absolute"])
@pytest.mark.parametrize("policy", ["auto", "explicit"])
def test_random_games(policy: DrawPolicy, perspective: Perspective) -> None:
    slots = 32
    env = VectorChessEnv(
        slots, draw_policy=policy, perspective=perspective, history=4, max_plies=80
    )
    starts = [STARTS[slot % len(STARTS)] for slot in range(slots)]

    def create(start: Start) -> chess.Board:
        board = chess.Board(start.fen or chess.STARTING_FEN)
        for text in start.moves.split():
            board.push_uci(text)
        return board

    boards = [create(start) for start in starts]
    observation = env.reset(starts)
    for step in range(120):
        actions = env.random_actions(5)
        pairs = pair_features(observation.pieces) if step % 10 == 0 else None
        chosen = []
        for slot, board in enumerate(boards):
            context = f"{starts[slot]} {' '.join(move.uci() for move in board.move_stack)}"
            flip = perspective == "actor" and board.turn == chess.BLACK
            names = env.action_names(slot)
            chosen.append(names[actions[slot]])
            assert set(names) == expected_actions(board, claims=policy == "explicit"), context
            assert len(set(names)) == len(names)
            past = board.copy()
            for frame in range(4):
                if not observation.history_valid[slot, frame]:
                    assert not past.move_stack or frame > len(board.move_stack)
                    break
                codes = board_codes(past, flip=flip)
                np.testing.assert_array_equal(
                    observation.history_pieces[slot, frame], codes, err_msg=context
                )
                if past.move_stack:
                    past.pop()
            values = dict(zip(CONTEXT_FIELDS, observation.context[slot].tolist(), strict=True))
            assert values["side_to_move"] == (board.turn == chess.BLACK)
            own = chess.BLACK if flip else chess.WHITE
            assert values["own_kingside"] == board.has_kingside_castling_rights(own), context
            assert values["own_queenside"] == board.has_queenside_castling_rights(own), context
            assert values["opponent_kingside"] == board.has_kingside_castling_rights(not own)
            assert values["opponent_queenside"] == board.has_queenside_castling_rights(not own)
            assert values["en_passant_legal"] == board.has_legal_en_passant(), context
            if board.has_legal_en_passant():
                assert board.ep_square is not None
                target = board.ep_square ^ (56 if flip else 0)
                assert values["en_passant_target"] == target, context
            assert values["halfmove_clock"] == board.halfmove_clock, context
            count = values["repetition_count"]
            assert board.is_repetition(count), context
            assert not board.is_repetition(count + 1), context
            if pairs is not None:
                assert pairs.attacks is not None
                attacks = np.zeros((64, 64), np.bool_)
                order = np.arange(64) ^ (56 if flip else 0)
                for source in board.piece_map():
                    targets = list(board.attacks(source))
                    attacks[order[source], order[targets]] = True
                np.testing.assert_array_equal(pairs.attacks[slot], attacks, err_msg=context)

        result = env.step(actions, observation.generation)
        observation = result.observation
        for slot, board in enumerate(boards):
            if chosen[slot].startswith("claim"):
                assert result.terminated[slot]
                assert result.reward[slot] == 0
                continue
            board.push_uci(chosen[slot])
            context = f"{starts[slot]} {' '.join(move.uci() for move in board.move_stack)}"
            is_over = (
                board.is_checkmate()
                or board.is_stalemate()
                or board.is_seventyfive_moves()
                or board.is_fivefold_repetition()
                or is_dead(board)
            )
            if policy == "auto":
                is_over = is_over or board.is_repetition(3) or board.halfmove_clock >= 100
            assert result.terminated[slot] == is_over, context
            assert result.reward[slot] == board.is_checkmate(), context
        done = np.flatnonzero(result.done)
        if len(done):
            for slot in done.tolist():
                starts[slot] = STARTS[(slot + step) % len(STARTS)]
                boards[slot] = create(starts[slot])
            observation = env.reset([starts[slot] for slot in done.tolist()], done)
