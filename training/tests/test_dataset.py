"""Datasets as Python sees them."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from rinchess_rl import SOURCES, BatchError, Dataset, DatasetError, Start, VectorChessEnv


def test_a_dataset_provides_verified_starts(dataset_directory: Path) -> None:
    dataset = Dataset(dataset_directory)
    assert len(dataset) == 400
    counts = {
        name: value["starts"] for name, value in dataset.manifest["statistics"]["sources"].items()
    }
    assert counts == {"standard": 60, "synthetic": 100, "random": 80, "classical": 160}
    env = VectorChessEnv(len(dataset))
    observation = env.reset_from(dataset, range(len(dataset)))
    assert (observation.action_count > 0).all()
    for index in range(0, len(dataset), 7):
        fen, moves = dataset.start(index)
        info = dataset.info(index)
        assert info["ply"] == len(moves.split())
        diagnostics = env.diagnostics(index)
        assert diagnostics["moves"] == moves
        assert diagnostics["prefix_plies"] == info["ply"]
        assert diagnostics["plies"] == 0
        # The same start without the dataset.
        single = VectorChessEnv(1).reset(Start(fen, moves))
        for name, array in single.model_inputs().items():
            width = array.shape[1]
            np.testing.assert_array_equal(getattr(observation, name)[index, :width], array[0])


def test_sampling_is_a_reproducible_stream(dataset_directory: Path) -> None:
    dataset = Dataset(dataset_directory)
    whole = dataset.sample(5000, seed=1)
    parts = [dataset.sample(count, seed=1, first=first) for first, count in [(0, 70), (70, 4930)]]
    np.testing.assert_array_equal(np.concatenate(parts), whole)
    assert (dataset.sample(5000, seed=2) != whole).any()
    infos = [dataset.info(int(index)) for index in whole]
    assert {info["split"] for info in infos} == {"train", "control"}
    shares = [np.mean([info["source"] == source for info in infos]) for source in SOURCES]
    # Five standard deviations.
    np.testing.assert_allclose(shares, [0.15, 0.25, 0.20, 0.40], atol=0.035)
    for source in ("synthetic", "random", "classical"):
        for split in ("validation", "test"):
            chosen = dataset.sample(50, seed=0, split=split, weights={source: 1})
            assert set(chosen) <= set(dataset.indices(source, split))
    with pytest.raises(ValueError, match="unknown sources"):
        dataset.sample(1, seed=0, weights={"endgames": 1})  # type: ignore[dict-item]
    with pytest.raises(DatasetError, match="weights"):
        dataset.sample(1, seed=0, weights={"random": -1})


def test_the_future_is_not_accessible(dataset_directory: Path) -> None:
    dataset = Dataset(dataset_directory)
    index = int(dataset.indices("classical", "train")[0])
    _, moves = dataset.start(index)
    info = dataset.info(index)
    text = "".join(path.read_text() for path in dataset_directory.glob("starts-*.jsonl"))
    line = next(line for line in text.splitlines() if info["trajectory"] in line)
    assert '"starts":[{' in line
    longer = line.split('"moves":"')[1].split('"')[0]
    assert longer.startswith(moves)
    assert longer != moves, "this trajectory has a later start"
    env = VectorChessEnv(1)
    env.reset_from(dataset, [index])
    assert env.diagnostics(0)["moves"] == moves


def test_problems_are_errors(dataset_directory: Path, tmp_path: Path) -> None:
    dataset = Dataset(dataset_directory)
    env = VectorChessEnv(2)
    before = env.reset()
    with pytest.raises(BatchError, match="no start 400"):
        env.reset_from(dataset, [0, 400])
    np.testing.assert_array_equal(env.observe().generation, before.generation)
    with pytest.raises(IndexError):
        dataset.start(400)
    damaged = tmp_path / "damaged"
    shutil.copytree(dataset_directory, damaged, ignore=shutil.ignore_patterns("arena"))
    Dataset(damaged)  # The games of the arena are not needed.
    shard = damaged / "starts-0002-random.jsonl"
    shard.write_text(shard.read_text().replace("e2e4", "e2e3", 1))
    with pytest.raises(DatasetError, match="checksum"):
        Dataset(damaged)
    with pytest.raises(DatasetError, match=r"manifest\.json"):
        Dataset(tmp_path)
