"""The list of pieces, which training and exported agents compute with the same function."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from numpy.typing import NDArray  # noqa: E402
from rinchess_rl import NO_SQUARE, VectorChessEnv  # noqa: E402
from rinchess_rl.model.inputs import count_pieces, pack_pieces  # noqa: E402

DEVICES = [
    "cpu",
    *(["mps"] if torch.backends.mps.is_available() else []),
    *(["cuda"] if torch.cuda.is_available() else []),
]


def reference_pack(
    pieces: NDArray[np.uint8],
) -> tuple[NDArray[np.int64], NDArray[np.bool_], NDArray[np.int64]]:
    """List the pieces with NumPy, as all networks were trained with at first.

    This is the definition. It must not be changed together with ``pack_pieces``.
    """
    occupied = pieces > 0
    counts = occupied.sum(axis=1)
    width = max(1, int(counts.max(initial=0)))
    mask = np.arange(width) < counts[:, None]
    # A stable sort puts the occupied squares first and keeps their order.
    square = np.argsort(~occupied, axis=1, kind="stable")[:, :width].astype(np.int64)
    square[~mask] = 0
    slot = np.full((len(pieces), NO_SQUARE + 1), width, dtype=np.int64)
    board, number = np.nonzero(mask)
    slot[board, square[board, number]] = number
    return square, mask, slot


def require_equal(pieces: NDArray[np.uint8], device: str) -> None:
    index = torch.arange(count_pieces(pieces), device=device)
    found = pack_pieces(torch.from_numpy(pieces.copy()).to(device), index)
    for one, expected in zip(found, reference_pack(pieces), strict=True):
        array = one.cpu().numpy()
        assert (array.dtype, array.shape) == (expected.dtype, expected.shape)
        np.testing.assert_array_equal(array, expected)


@pytest.fixture(scope="module")
def played() -> NDArray[np.uint8]:
    """Boards from random games, from the beginning to positions with few pieces."""
    env = VectorChessEnv(64, history=1, max_plies=400)
    observation, boards = env.reset(), []
    for ply in range(400):
        result = env.step(env.random_actions(ply), observation.generation)
        observation = result.observation
        if result.done.any():
            observation = env.reset(slots=np.flatnonzero(result.done).tolist())
        boards.append(np.array(observation.pieces))
    found = np.concatenate(boards)
    assert set(range(8, 33)) <= set((found > 0).sum(axis=1).tolist())
    return found


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("size", [1, 2, 8, 32, 129, 1000])
def test_boards_of_games(played: NDArray[np.uint8], size: int, device: str) -> None:
    order = np.random.default_rng(size).permutation(len(played))
    for start in range(0, min(len(played), 300 * size) - size + 1, size):
        require_equal(played[order[start : start + size]], device)


@pytest.mark.parametrize("device", DEVICES)
def test_every_number_of_pieces(device: str) -> None:
    random = np.random.default_rng(0)
    for count in range(65):
        boards = np.zeros((10, 64), np.uint8)
        for board in boards:
            board[random.permutation(64)[:count]] = random.integers(1, 13, count)
        require_equal(boards, device)
        require_equal(boards[:1], device)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_numbers_and_empty_boards(device: str) -> None:
    random = np.random.default_rng(1)
    for _ in range(100):
        is_occupied = random.random((16, 64)) < random.random((16, 1))
        boards = (random.integers(1, 13, (16, 64)) * is_occupied).astype(np.uint8)
        boards[random.integers(16)] = 0
        require_equal(boards, device)
    require_equal(np.zeros((3, 64), np.uint8), device)
    require_equal(np.zeros((0, 64), np.uint8), device)
