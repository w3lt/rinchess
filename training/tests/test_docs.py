"""The examples in the documentation run."""

import re
from pathlib import Path

import pytest

TRAINING = Path(__file__).parent.parent
README = TRAINING / "README.md"
EXAMPLES = [
    example
    for path in (
        README,
        TRAINING / "REPLAY.md",
        TRAINING / "POPULATION.md",
        TRAINING / "CHECKPOINTS.md",
        TRAINING / "EVALUATION.md",
    )
    for example in re.findall(r"^```python\n(.*?)^```$", path.read_text(), re.MULTILINE | re.DOTALL)
]


def test_there_are_examples() -> None:
    assert len(EXAMPLES) >= 4


@pytest.mark.parametrize("example", EXAMPLES)
def test_example(
    example: str, dataset_directory: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if re.search(
        r"import torch|rinchess_rl\.(model|learning|replay|population|checkpoint|evaluation)",
        example,
    ):
        pytest.importorskip("torch")
    # The examples refer to a dataset with the name from the instructions.
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/starts-10k").symlink_to(dataset_directory)
    monkeypatch.chdir(tmp_path)
    exec(compile(example, str(README), "exec"), {"__name__": "example"})
