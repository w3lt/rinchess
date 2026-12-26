"""Copies of a module with one deliberate error."""

import sys
from pathlib import Path
from types import ModuleType


def mutant(module: ModuleType, old: str, new: str) -> ModuleType:
    """Return a copy of a module in which one piece of source code is replaced.

    The piece must occur exactly once, so a changed implementation cannot leave a mutant
    that equals the original.
    """
    assert module.__file__ is not None
    source = Path(module.__file__).read_text()
    assert source.count(old) == 1, f"{old!r} occurs {source.count(old)} times"
    name = f"{module.__name__}_mutant"
    copy = ModuleType(name)
    copy.__file__ = module.__file__
    sys.modules[name] = copy  # Data classes look their module up.
    try:
        exec(compile(source.replace(old, new), f"<{name}>", "exec"), copy.__dict__)
    finally:
        del sys.modules[name]
    return copy
