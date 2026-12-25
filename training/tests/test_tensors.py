"""PyTorch operations of the next phase, on every device that exists here."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import device_check  # noqa: E402
from rinchess_rl import NO_SQUARE, Ablation, VectorChessEnv, pair_features  # noqa: E402
from rinchess_rl.tensors import CATEGORIES, model_inputs, pair_channels, share  # noqa: E402

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here"),
    ),
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA here")
    ),
]


def test_tensors_share_the_memory_of_arrays() -> None:
    observation = VectorChessEnv(2).reset()
    tensor = share(observation.pieces)
    assert tensor.dtype == torch.uint8
    tensor[0, 0] = 9
    assert observation.pieces[0, 0] == 9


@pytest.mark.parametrize("device", DEVICES)
def test_inputs_are_indices_and_masks(device: str) -> None:
    observation = VectorChessEnv(4, history=4).reset()
    inputs = model_inputs(observation, device)
    for name, tensor in inputs.items():
        assert tensor.device.type == device, name
        array = getattr(observation, name)
        assert tensor.shape == array.shape
        np.testing.assert_array_equal(tensor.cpu().numpy(), array, err_msg=name)
        if name in CATEGORIES:
            assert tensor.dtype == torch.int64, name
    assert inputs["legal_mask"].dtype == inputs["history_valid"].dtype == torch.bool
    # The largest index still fits into tables of 13 pieces and 65 squares.
    table = torch.nn.Embedding(NO_SQUARE + 1, 4, device=device)
    assert table(inputs["from_square"]).shape == (4, 20, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_channels_of_all_ablations(device: str) -> None:
    env = VectorChessEnv(8)
    observation = env.reset()
    for _ in range(12):
        observation = env.step(env.random_actions(0), observation.generation).observation
    sizes = {"tokens": 0, "geometry": 12, "attacks": 1, "geometry+attacks": 13, "full": 18}
    for ablation in Ablation:
        features = pair_features(observation.pieces, ablation)
        channels, names = pair_channels(features, observation.pieces, device)
        assert channels.shape == (8, sizes[ablation], 64, 64)
        assert len(names) == sizes[ablation]
        assert channels.device.type == device
    by_name = dict(zip(names, channels.cpu().unbind(1), strict=True))
    assert features.between is not None
    # Values that mean nothing do not look like numbers of pieces.
    assert by_name["between"].max() <= 6
    aligned = torch.from_numpy(features.between != 7)
    assert torch.equal(by_name["not_aligned"] == 0, aligned)
    assert torch.equal(by_name["blocked"] == 1, (by_name["between"] > 0) & aligned)


@pytest.mark.parametrize("device", DEVICES)
def test_one_update_agrees_with_the_cpu(device: str) -> None:
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    for seed in range(3):
        loss, gradient = device_check.compare(torch.device(device), seed)
        assert loss <= device_check.LOSS_TOLERANCE
        assert gradient <= device_check.GRADIENT_TOLERANCE


@pytest.mark.parametrize("batch", device_check.LINEAR_BATCHES)
@pytest.mark.parametrize("device", DEVICES)
def test_native_linear_layers_agree_with_the_cpu(device: str, batch: int) -> None:
    errors = device_check.linear_errors(torch.device(device), batch)
    if device_check.is_known_defect(device, batch, errors):
        # On a real Mac this is a failure: training would be wrong without any error.
        pytest.xfail("nn.Linear ignores its bias on this virtual GPU, all else is correct")
    assert errors.is_exact, errors


def test_terminal_rows_must_be_removed() -> None:
    batch = device_check.example_batch()
    mask = torch.from_numpy(batch.after.legal_mask)
    has_action = mask.any(dim=1).numpy()
    np.testing.assert_array_equal(has_action, ~batch.terminated)
    # Truncated states keep their actions, so they can be evaluated.
    assert has_action[batch.truncated].all()
