"""Fixtures and settings for all tests."""

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

# Before anything imports PyTorch: nothing may move to the CPU silently.
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

TRAINING = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def dataset_directory(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate the small dataset with the program from the workspace."""
    output = tmp_path_factory.mktemp("datasets") / "small"
    command = ["cargo", "run", "--quiet", "--release", "--locked", "-p", "rinchess-datagen", "--"]
    command += ["generate", str(TRAINING / "configs/starts-small.toml"), "--output", str(output)]
    subprocess.run(command, cwd=TRAINING.parent, check=True, capture_output=True, timeout=600)
    return output


@pytest.fixture
def one_thread() -> Iterator[None]:
    """Use one thread of PyTorch, for which the CPU repeats every bit."""
    torch = pytest.importorskip("torch")
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)
