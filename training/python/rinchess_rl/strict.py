"""JSON and records that are read exactly or not at all.

Files of a run may be damaged. So whatever is unknown, missing, repeated, or of another type is
an error here, before anything is built from it.
"""

import json
from collections.abc import Mapping
from types import NoneType
from typing import Any

NUMBER = (int, float)
"""The kinds of a real number in a record."""


class StateError(ValueError):
    """A state is damaged, or does not belong to what it should be restored into."""


def dumps(value: Any) -> bytes:
    """Return the only JSON for some plain data: sorted, compact, ASCII, and finite."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("ascii")


def loads(data: bytes, label: str = "the document") -> Any:
    """Read JSON. Names that occur twice and numbers that are not finite are errors."""

    def pairs(found: list[tuple[str, Any]]) -> dict[str, Any]:
        names = dict(found)
        if len(names) != len(found):
            raise StateError(f"{label} contains a name twice")
        return names

    def constant(text: str) -> Any:
        raise StateError(f"{label} contains the number {text}")

    def real(text: str) -> float:
        value = float(text)
        if value in (float("inf"), float("-inf")):
            raise StateError(f"{label} contains the number {text}")
        return value

    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=constant,
            parse_float=real,
        )
    except StateError:
        raise
    except (ValueError, RecursionError) as error:
        raise StateError(f"{label} is no JSON: {error}") from None


def record(value: Any, label: str, /, **kinds: type | tuple[type, ...]) -> dict[str, Any]:
    """Return a dictionary that has exactly these names with values of these types.

    ``bool`` is no ``int``, and an ``int`` is no ``float``.
    """
    if type(value) is not dict:
        raise StateError(f"{label} is no record")
    if value.keys() != kinds.keys():
        names = sorted(map(str, value.keys() ^ kinds.keys()))
        raise StateError(f"{label} has unknown or missing fields: {names[:6]}")
    for name, kind in kinds.items():
        if type(value[name]) not in (kind if isinstance(kind, tuple) else (kind,)):
            raise StateError(f"{label}: {name} cannot be {value[name]!r}"[:300])
    return value


def items(value: Any, label: str, kind: type | tuple[type, ...]) -> list[Any]:
    """Return a list whose members all have one of these types."""
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if type(value) is not list or any(type(one) not in kinds for one in value):
        raise StateError(f"{label} is no list of the right type")
    return value


def table(value: Any, label: str, kind: type | tuple[type, ...]) -> dict[str, Any]:
    """Return a dictionary with any names, whose values all have one of these types."""
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if type(value) is not dict or any(type(one) not in kinds for one in value.values()):
        raise StateError(f"{label} is no table of the right type")
    return value


def versions(value: Mapping[str, Any], label: str, /, **expected: Any) -> None:
    """Raise ``StateError`` if a version of something differs from that of this program."""
    for name, wanted in expected.items():
        if value.get(name) != wanted or type(value.get(name)) is not type(wanted):
            raise StateError(
                f"{label}: {name} is {value.get(name)!r}, and this version only reads {wanted!r}"
            )


OPTIONAL_INT = (int, NoneType)
OPTIONAL_TEXT = (str, NoneType)
