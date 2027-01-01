"""The files that the Rust crate is tested with belong to the present code."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
for package in ("onnx", "onnxscript", "onnxruntime"):
    pytest.importorskip(package, reason="needs the packages of the group onnx")

from inference_fixture import ABOUT, DATA, expected, player  # noqa: E402
from rinchess_rl.inference import VALUE_LIMIT, compare, read_about  # noqa: E402
from rinchess_rl.population.weights import fingerprint  # noqa: E402

HOW = "run python tests/inference_fixture.py"


def test_the_agent_is_the_present_one() -> None:
    one, about = player(), read_about(DATA / "tiny.onnx")
    assert about["weights"] == fingerprint(one), HOW
    assert (about["agent"], about["completed"]) == (ABOUT.agent, ABOUT.completed), HOW
    compare(one, (DATA / "tiny.onnx").read_bytes())


def test_the_values_are_the_present_ones() -> None:
    known, present = json.loads((DATA / "tiny.json").read_text()), expected(player())
    assert len(known) == len(present) > 90, HOW
    for old, new in zip(known, present, strict=True):
        for name in ("fen", "moves", "actions"):
            assert old[name] == new[name], HOW
        np.testing.assert_allclose(old["values"], new["values"], rtol=0, atol=VALUE_LIMIT)
