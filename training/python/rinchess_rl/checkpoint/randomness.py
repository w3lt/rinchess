"""All global random numbers of a process.

- ``reservoir`` and ``draws`` of each agent advance during a run. Their states are in the memory.
- ``tickets``, ``start``, and ``population-play`` are made afresh for each ticket or player from
  the seed, the generation, and stable names. Nothing of them has to be stored.
- ``population-init`` seeds new networks. The CPU generator of PyTorch is put back afterwards.
- The global generators of Python, NumPy, PyTorch, and the device are stored here.

A run does not use the global ones today. They are kept so that an operation that needs them later,
for example dropout, goes on as if nothing had happened. There are no private generators of NumPy
or PyTorch in a run.

Others in the same process may use them, above all an evaluation. So each generation begins with
the numbers of the published boundary, as it would in a new process.
"""

import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from rinchess_rl.checkpoint.arrays import Arrays
from rinchess_rl.strict import NUMBER, StateError, items, record

ACCELERATORS = ("mps", "cuda")


class UnsupportedError(StateError):
    """What was asked for cannot be guaranteed on this machine or with this version."""


@dataclass(frozen=True, slots=True, eq=False)
class RandomState:
    """The states of all global generators at one moment."""

    python: list[Any]
    """What ``random.getstate`` returns, with lists instead of tuples."""
    numpy: dict[str, Any]
    numpy_key: NDArray[np.uint32]
    torch_cpu: NDArray[np.uint8]
    accelerator: str | None
    """The type of the device of the run, or ``None`` for the CPU."""
    torch_accelerator: NDArray[np.uint8]

    def to_parts(self) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
        """Return a document and arrays for ``from_parts``."""
        document = {"python": self.python, "numpy": self.numpy, "accelerator": self.accelerator}
        arrays: dict[str, NDArray[Any]] = {
            "numpy": self.numpy_key,
            "torch": self.torch_cpu,
            "accelerator": self.torch_accelerator,
        }
        return document, arrays

    @classmethod
    def from_parts(cls, document: Any, arrays: Arrays) -> "RandomState":
        """Read the result of ``to_parts``. Raises ``StateError``."""
        label = "the random numbers"
        found = record(document, label, python=list, numpy=dict, accelerator=(str, type(None)))
        python = found["python"]
        if len(python) != 3 or type(python[0]) is not int:
            raise StateError(f"{label} of Python are damaged")
        items(python[1], label, int)
        legacy = record(found["numpy"], label, kind=str, pos=int, has_gauss=int, gauss=NUMBER)
        kinds = {"numpy": "<u4", "torch": "|u1", "accelerator": "|u1"}
        if {name: array.dtype.str for name, array in arrays.items()} != kinds:
            raise StateError(f"{label} have other parts")
        if found["accelerator"] not in (None, *ACCELERATORS):
            raise StateError(f"{label} are those of an unknown device")
        if (found["accelerator"] is None) != (arrays["accelerator"].size == 0):
            raise StateError(f"{label} of the device are missing")
        return cls(
            python,
            legacy,
            arrays["numpy"].astype(np.uint32),
            arrays["torch"].copy(),
            found["accelerator"],
            arrays["accelerator"].copy(),
        )

    def differences(self, other: "RandomState") -> list[str]:
        """Return the names of all generators in another state."""
        return [
            name
            for name, is_same in (
                ("Python", self.python == other.python),
                ("NumPy", self.numpy == other.numpy),
                ("NumPy", np.array_equal(self.numpy_key, other.numpy_key)),
                ("PyTorch", np.array_equal(self.torch_cpu, other.torch_cpu)),
                ("device", self.accelerator == other.accelerator),
                ("device", np.array_equal(self.torch_accelerator, other.torch_accelerator)),
            )
            if not is_same
        ]


def capture_random(device: torch.device) -> RandomState:
    """Return copies of the states of all generators. Uses no random number."""
    version, numbers, gauss = random.getstate()
    legacy: Any = np.random.get_state(legacy=False)  # noqa: NPY002
    if legacy["bit_generator"] != "MT19937":
        raise UnsupportedError(f"NumPy uses the generator {legacy['bit_generator']}")
    return RandomState(
        python=[version, list(numbers), gauss],
        numpy={
            "kind": "MT19937",
            "pos": int(legacy["state"]["pos"]),
            "has_gauss": int(legacy["has_gauss"]),
            "gauss": float(legacy["gauss"]),
        },
        numpy_key=np.array(legacy["state"]["key"], np.uint32),
        torch_cpu=torch.get_rng_state().numpy().copy(),
        accelerator=None if device.type == "cpu" else device.type,
        torch_accelerator=_device_state(device),
    )


def _device_state(device: torch.device) -> NDArray[np.uint8]:
    if device.type == "cpu":
        return np.zeros(0, np.uint8)
    if device.type == "mps":
        return np.array(torch.mps.get_rng_state().cpu().numpy(), np.uint8)
    if device.type == "cuda":
        return np.array(torch.cuda.get_rng_state(device).numpy(), np.uint8)
    raise UnsupportedError(f"the random numbers of {device.type} cannot be stored")


def _put(state: RandomState, device: torch.device) -> None:
    version, numbers, gauss = state.python
    random.setstate((version, tuple(numbers), gauss))
    legacy = state.numpy
    np.random.set_state(  # noqa: NPY002
        (legacy["kind"], state.numpy_key, legacy["pos"], legacy["has_gauss"], legacy["gauss"])
    )
    torch.set_rng_state(torch.from_numpy(state.torch_cpu.copy()))
    if device.type != "cpu":
        numbers_of_device = torch.from_numpy(state.torch_accelerator.copy())
        if device.type == "mps":
            torch.mps.set_rng_state(numbers_of_device)
        else:
            torch.cuda.set_rng_state(numbers_of_device, device)


def restore_random(state: RandomState, device: torch.device) -> None:
    """Put all generators into a state. This has to be the last step of a restoration.

    If that fails, or if a generator does not keep the state, all of them are as before.
    """
    if state.accelerator != (None if device.type == "cpu" else device.type):
        saved = state.accelerator or "cpu"
        raise UnsupportedError(f"the random numbers are those of {saved}, not {device.type}")
    before = capture_random(device)
    try:
        _put(state, device)
        if wrong := capture_random(device).differences(state):
            raise UnsupportedError(f"these generators do not keep their state: {wrong}")
    except BaseException as error:
        _put(before, device)
        if isinstance(error, StateError) or not isinstance(error, Exception):
            raise
        raise StateError(f"the random numbers are damaged: {error}") from None


@contextmanager
def undisturbed(state: RandomState, device: torch.device) -> Iterator[None]:
    """Put all generators into a state after the work of somebody else, also if that fails."""
    try:
        yield
    finally:
        restore_random(state, device)
