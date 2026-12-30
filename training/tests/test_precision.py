"""An NVIDIA GPU computes with FP32 or not at all, and every record says which GPU it was."""

import types
from collections.abc import Iterator
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import learner_check  # noqa: E402
import numerics_check  # noqa: E402
from learner_check import relative_error  # noqa: E402
from population_cases import smoke  # noqa: E402
from rinchess_rl import precision  # noqa: E402
from rinchess_rl.checkpoint import environment  # noqa: E402
from rinchess_rl.population import Population  # noqa: E402

CUDA, CPU = torch.device("cuda"), torch.device("cpu")


@pytest.fixture(autouse=True)
def usual_settings() -> Iterator[None]:
    """Put the settings of the whole process back."""
    yield
    precision.use_full_precision()


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend that there is a GPU, as far as its description is concerned."""
    found = types.SimpleNamespace(name="Tesla T4", total_memory=15 << 30, major=7, minor=5)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: found)
    monkeypatch.setattr(precision, "driver_version", lambda: "580.82.07")


def test_everything_is_switched_off() -> None:
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    precision.use_full_precision()
    found = precision.describe_precision(CUDA)
    assert found == {
        "default_dtype": "torch.float32",
        "matmul_precision": "highest",
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "autocast": False,
    }
    precision.require_full_precision(CUDA)


def allow_products() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True


def allow_cudnn() -> None:
    torch.backends.cudnn.allow_tf32 = True


@pytest.mark.parametrize(
    ("change", "name"), [(allow_products, "tf32_matmul"), (allow_cudnn, "tf32_cudnn")]
)
def test_fewer_bits_are_refused_on_a_gpu_only(change: Any, name: str) -> None:
    change()
    with pytest.raises(precision.PrecisionError, match=name):
        precision.require_full_precision(CUDA)
    precision.require_full_precision(CPU)
    precision.require_full_precision(torch.device("mps"))


def test_autocast_is_refused() -> None:
    torch.set_autocast_enabled("cuda", True)  # The context manager needs a GPU.
    try:
        with pytest.raises(precision.PrecisionError, match="autocast"):
            precision.require_full_precision(CUDA)
    finally:
        torch.set_autocast_enabled("cuda", False)


def test_every_generation_looks_at_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []
    monkeypatch.setattr("rinchess_rl.population.runner.require_full_precision", asked.append)
    population = Population(smoke().config, probes=False, workers=1)
    population.run_generation()
    population.run_generation()
    assert asked == [CPU, CPU]


@pytest.mark.usefixtures("gpu")
def test_a_snapshot_says_which_gpu_it_was() -> None:
    options = {"has_probes": False, "is_strict": False}
    usual = environment.describe_environment(CPU, 1, **options)
    found = environment.describe_environment(CUDA, 1, **options)
    environment.check_record(found)
    assert (found["gpu"], found["gpu_driver"], found["tf32_cudnn"]) == (
        "Tesla T4",
        "580.82.07",
        False,
    )
    assert found["gpu_architecture"] == "7.5"
    assert "math" in found["sdp_kernels"]
    # Records of all other devices stay as they were.
    assert not [name for name in usual if name.startswith(("gpu", "tf32", "cu", "sdp"))]


@pytest.mark.usefixtures("gpu")
def test_another_gpu_is_a_note_and_another_cuda_a_problem() -> None:
    saved = environment.describe_environment(CUDA, 1, has_probes=False, is_strict=False)
    other = saved | {"gpu": "NVIDIA L4", "gpu_driver": "590.1"}
    problems, notes = environment.compare_environments(saved, other, is_strict=False)
    assert problems == []
    assert sorted(note.split()[0] for note in notes) == ["gpu", "gpu_driver"]
    other = saved | {"torch": "2.16.0+cu134"}
    problems, _ = environment.compare_environments(saved, other, is_strict=False)
    assert len(problems) == 1


def test_a_gpu_is_only_described_where_it_is_used() -> None:
    assert precision.describe_gpu(CPU) is None
    assert precision.describe_gpu(torch.device("mps")) is None


# The check of what a device really computes


def with_ten_bits(tensor: Any) -> Any:
    """Round FP32 numbers to those that TF32 has."""
    rounded = (tensor.view(torch.int32) + (1 << 12)) & ~((1 << 13) - 1)
    return rounded.view(torch.float32)


def test_products_with_fewer_bits_are_noticed() -> None:
    errors = numerics_check.product_errors(CPU)
    assert max(errors.values()) < numerics_check.PRODUCT_LIMIT / 10
    one, two = numerics_check.example_matrices()
    rounded = (with_ten_bits(one) @ with_ten_bits(two)).double()
    assert relative_error(rounded, one.double() @ two.double()) > 10 * numerics_check.PRODUCT_LIMIT


def test_the_cpu_passes_the_check(capsys: pytest.CaptureFixture[str]) -> None:
    found = numerics_check.check(CPU)
    assert found["is_usable"]
    assert found["clipping"]["norm"] > 10
    assert set(found["rejected"]) == {
        "infinite gradient",
        "infinite value",
        "undefined gradient",
        "undefined value",
    }
    assert "WRONG" not in capsys.readouterr().out


def test_a_learner_that_accepts_everything_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(numerics_check, "_is_rejected", lambda *_: False)
    assert not numerics_check.check(CPU)["is_usable"]


def test_steps_without_clipping_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    usual: Any = learner_check.step_results
    calls: list[Any] = []

    def unclipped(device: Any, injected: Any, **changes: Any) -> Any:
        calls.append(device)
        # Only the first call is about the device.
        return usual(device, injected, **({"gradient_limit": 1e9} if len(calls) == 1 else {}))

    monkeypatch.setattr(numerics_check, "step_results", unclipped)
    assert not numerics_check.check_clipping(CPU)["is_accepted"]
