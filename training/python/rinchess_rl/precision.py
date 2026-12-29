"""With how many bits an accelerator computes, and which one it is.

Everything here is trained with FP32. On an NVIDIA GPU, PyTorch can compute products of FP32
matrices with the 10 bits of TF32, for all of a process and without any sign in the results. So
this package switches that off itself instead of relying on a default, and looks at it again
before each generation. Nothing here changes how the CPU or ``mps`` compute.
"""

import subprocess
from functools import cache
from typing import Any

import torch

FULL = "highest"
"""The name that PyTorch has for products of FP32 matrices with all of their bits."""


class PrecisionError(RuntimeError):
    """Something would compute with fewer bits than FP32 has."""


def use_full_precision() -> None:
    """Switch TF32 off everywhere. Has no effect without an NVIDIA GPU.

    The default for matrix products is off already, and that of cuDNN is on.
    """
    torch.set_float32_matmul_precision(FULL)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def describe_precision(device: torch.device) -> dict[str, Any]:
    """Return the settings that decide with how many bits a device computes, as they are now."""
    return {
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "autocast": torch.is_autocast_enabled(device.type),
    }


def require_full_precision(device: torch.device) -> None:
    """Raise ``PrecisionError`` if an NVIDIA GPU would not compute with FP32.

    Other devices have none of these modes, so nothing is asked of them.
    """
    if device.type != "cuda":
        return
    wanted = {
        "default_dtype": "torch.float32",
        "matmul_precision": FULL,
        "tf32_matmul": False,
        "tf32_cudnn": False,
        "autocast": False,
    }
    found = describe_precision(device)
    if wrong := {name: found[name] for name, value in wanted.items() if found[name] != value}:
        raise PrecisionError(f"{device} would not compute with FP32: {wrong}")


@cache
def driver_version() -> str | None:
    """Return the version of the NVIDIA driver, or ``None`` if nobody knows it."""
    return query_gpu("driver_version")


def query_gpu(name: str) -> str | None:
    """Ask ``nvidia-smi`` one question about the first GPU."""
    command = ["nvidia-smi", "--id=0", f"--query-gpu={name}", "--format=csv,noheader,nounits"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


@cache
def cpu_name() -> str | None:
    """Return the name of the processor on Linux, where Python does not know it."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            names = [one.partition(":")[2].strip() for one in file if one.startswith("model name")]
    except OSError:
        return None
    return names[0] if names else None


def describe_gpu(device: torch.device) -> dict[str, Any] | None:
    """Return which NVIDIA GPU this is and with what it is used, or ``None`` for other devices.

    There is no serial number in it.
    """
    if device.type != "cuda":
        return None
    found = torch.cuda.get_device_properties(device)
    kernels: Any = torch.backends.cuda
    library: Any = torch.backends.cudnn
    return {
        "gpu": found.name,
        "gpu_memory": found.total_memory,
        "gpu_architecture": f"{found.major}.{found.minor}",
        "gpu_driver": driver_version(),
        "cuda": torch.version.cuda,
        "cudnn": library.version(),
        "cpu": cpu_name(),
        "sdp_kernels": ", ".join(
            name
            for name, is_enabled in (
                ("flash", kernels.flash_sdp_enabled()),
                ("memory-efficient", kernels.mem_efficient_sdp_enabled()),
                ("math", kernels.math_sdp_enabled()),
                ("cudnn", kernels.cudnn_sdp_enabled()),
            )
            if is_enabled
        ),
    }
