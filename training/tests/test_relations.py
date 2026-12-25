"""Features of pairs of squares."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from rinchess_rl import (
    GEOMETRY_FIELDS,
    NOT_ALIGNED,
    Ablation,
    Start,
    VectorChessEnv,
    endpoint_relations,
    geometry,
    pair_features,
    ray_relations,
)


def square(name: str) -> int:
    return "abcdefgh".index(name[0]) + 8 * (int(name[1]) - 1)


def pieces(fen: str) -> np.ndarray:
    return VectorChessEnv(1).reset(Start(fen=fen)).pieces


def test_geometry_agrees_with_its_definition() -> None:
    source, target = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    file, rank = target % 8 - source % 8, target // 8 - source // 8
    df, dr = abs(file), abs(rank)
    other = source != target
    expected = {
        "file_delta": file,
        "rank_delta": rank,
        "file_distance": df,
        "rank_distance": dr,
        "same_rank": (dr == 0) & other,
        "same_file": (df == 0) & other,
        "same_diagonal": (df == dr) & other,
        "manhattan": df + dr,
        "chebyshev": np.maximum(df, dr),
        "knight": (np.minimum(df, dr) == 1) & (np.maximum(df, dr) == 2),
        "king": np.maximum(df, dr) == 1,
        "is_self": ~other,
    }
    assert tuple(expected) == GEOMETRY_FIELDS
    np.testing.assert_array_equal(geometry(), np.stack(list(expected.values())))
    assert geometry() is geometry()
    with pytest.raises(ValueError, match="read-only"):
        geometry()[0, 0, 0] = 1


def test_rays_and_endpoints() -> None:
    board = pieces("4r1k1/8/8/8/3P4/8/4N3/4K2R w - - 0 1")
    features = pair_features(board)
    assert features.between is not None
    blocked, not_aligned = ray_relations(features.between)
    ally, opponent = endpoint_relations(board)

    def pair(array: np.ndarray, source: str, target: str) -> int:
        return int(array[0, square(source), square(target)])

    assert pair(features.between, "e8", "e1") == 1
    assert pair(blocked, "e8", "e1") == 1
    assert pair(blocked, "e8", "e2") == 0
    assert pair(not_aligned, "e8", "d1") == 1
    assert pair(blocked, "e8", "d1") == 0
    assert pair(features.between, "e8", "e8") == NOT_ALIGNED
    assert pair(opponent, "e8", "e2") == pair(opponent, "e2", "e8") == 1
    assert pair(ally, "e1", "h1") == pair(ally, "e8", "g8") == 1
    assert pair(ally, "e1", "e1") == pair(ally, "e1", "a1") == pair(opponent, "e8", "a1") == 0


def test_ablations_contain_what_they_say() -> None:
    board = VectorChessEnv(3).reset().pieces
    parts = {
        Ablation.TOKENS: (False, False, False),
        Ablation.GEOMETRY: (True, False, False),
        Ablation.ATTACKS: (False, True, False),
        Ablation.GEOMETRY_ATTACKS: (True, True, False),
        Ablation.FULL: (True, True, True),
    }
    assert set(parts) == set(Ablation)
    for ablation, expected in parts.items():
        features = pair_features(board, ablation)
        found = (features.geometry, features.attacks, features.between)
        assert tuple(part is not None for part in found) == expected
    assert pair_features(board).geometry is geometry()
    assert pair_features(board, "tokens").nbytes() == 0


def test_threads_and_views_do_not_matter() -> None:
    env = VectorChessEnv(100)
    observation = env.reset()
    for _ in range(20):
        observation = env.step(env.random_actions(0), observation.generation).observation
    expected = pair_features(observation.pieces, workers=1)
    for board, workers in [
        (observation.pieces, 4),
        (np.asfortranarray(observation.pieces), 2),
        (np.repeat(observation.pieces, 2, axis=0)[::2], 2),
    ]:
        found = pair_features(board, workers=workers)
        assert found.attacks is not None
        assert found.between is not None
        np.testing.assert_array_equal(found.attacks, expected.attacks)
        np.testing.assert_array_equal(found.between, expected.between)


def count_threads() -> int:
    """Return the number of threads of this process, including native ones."""
    if sys.platform == "linux":
        return len(os.listdir("/proc/self/task"))
    command = ["/bin/ps", "-M", "-p", str(os.getpid())]
    return len(subprocess.run(command, capture_output=True, check=True).stdout.splitlines()) - 1


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="cannot count threads")
def test_few_threads_remain_after_many_worker_counts() -> None:
    board = VectorChessEnv(64).reset().pieces
    before = count_threads()
    for workers in range(1, 31):
        pair_features(board, workers=workers)
    # All pools together would have 465 threads. Those of old pools end on their own.
    deadline = time.monotonic() + 10
    while (added := count_threads() - before) > 4 * 30 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert added <= 4 * 30


def test_worker_counts_can_change_during_calls() -> None:
    env = VectorChessEnv(100)
    observation = env.reset()
    for _ in range(20):
        observation = env.step(env.random_actions(0), observation.generation).observation
    expected = pair_features(observation.pieces, workers=1)
    with ThreadPoolExecutor(6) as executor:
        counts = [1 + index % 9 for index in range(300)]
        for found in executor.map(
            lambda workers: pair_features(observation.pieces, workers=workers), counts
        ):
            np.testing.assert_array_equal(found.attacks, expected.attacks)
            np.testing.assert_array_equal(found.between, expected.between)


def test_invalid_boards_are_rejected() -> None:
    board = np.zeros((2, 64), np.uint8)
    board[1, 5] = 13
    with pytest.raises(ValueError, match="13"):
        pair_features(board)
    with pytest.raises(ValueError, match="64"):
        pair_features(np.zeros((2, 63), np.uint8))
    with pytest.raises(ValueError, match="workers"):
        pair_features(board, workers=0)
