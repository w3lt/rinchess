"""Arrays in one file, one after another, with a table of contents elsewhere.

There are only numbers in the file, so reading it cannot run anything. The table is a part of a
JSON document. It has to describe every byte of the file exactly once.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rinchess_rl.strict import StateError, items, record

KINDS = ("|b1", "|i1", "|u1", "<i2", "<u2", "<f2", "<i4", "<u4", "<f4", "<i8", "<f8")
"""All types that can occur. Objects are none of them."""

type Arrays = Mapping[str, NDArray[Any]]


def contents(arrays: Arrays) -> list[dict[str, Any]]:
    """Return the table for some arrays in this order."""
    rows, offset = [], 0
    for name, array in arrays.items():
        kind = array.dtype.newbyteorder("<").str
        if kind not in KINDS:
            raise StateError(f"{name} has the type {array.dtype}, which no file can contain")
        rows.append({"name": name, "kind": kind, "shape": list(array.shape), "offset": offset})
        offset += array.nbytes
    return rows


def chunks(arrays: Arrays) -> Sequence[bytes]:
    """Return the content of the file."""
    return [
        array.astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
        for array in arrays.values()
    ]


def parse(table: Any, data: bytes, label: str) -> dict[str, NDArray[Any]]:
    """Return read-only arrays. Raises ``StateError`` unless the table describes the data."""
    found: dict[str, NDArray[Any]] = {}
    end = 0
    for row in items(table, f"{label}: the table", dict):
        record(row, f"{label}: a row", name=str, kind=str, shape=list, offset=int)
        name, kind, shape = row["name"], row["kind"], row["shape"]
        if name in found or kind not in KINDS:
            raise StateError(f"{label}: {name} occurs twice or has the unknown type {kind}")
        if len(shape) > 8 or any(type(size) is not int or size < 0 for size in shape):
            raise StateError(f"{label}: {name} has an impossible shape")
        count = math.prod(shape)
        size = count * np.dtype(kind).itemsize
        if row["offset"] != end or size > len(data) - end:
            raise StateError(f"{label}: {name} is not where it should be")
        found[name] = np.frombuffer(data, kind, count, end).reshape(shape)
        end += size
    if end != len(data):
        raise StateError(f"{label}: {len(data) - end} bytes belong to nothing")
    return found
