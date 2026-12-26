"""Marks on networks whose parameters are in an unknown state.

A step of an optimizer changes parameters in place. If it fails or is interrupted, everybody
who holds the network sees a mixture of old and new numbers, which can be finite and look
reasonable. Therefore the learner marks the modules themselves, and what uses or exports them
looks for the mark. A mark is a private attribute: it is in no ``state_dict`` and in no file of
``save_model``, but copies of a marked module are marked too.
"""

from collections.abc import Iterable

from torch import nn

_MARK = "_rinchess_invalid"


class InvalidNetworkError(RuntimeError):
    """The parameters are in an unknown state. The network has to be replaced."""


class Mark:
    """Why modules are invalid. Only who has this object can remove it from them."""

    def __init__(self, reason: str) -> None:
        self.reason = reason


def mark_invalid(modules: Iterable[nn.Module], mark: Mark) -> None:
    """Mark modules, usually all of a network, so that no part of it is used.

    Marks of others stay.
    """
    for module in modules:
        module.__dict__.setdefault(_MARK, mark)


def mark_valid(modules: Iterable[nn.Module], mark: Mark) -> None:
    """Remove this mark, when a step has been completed. Marks of others stay."""
    for module in modules:
        if module.__dict__.get(_MARK) is mark:
            del module.__dict__[_MARK]


def invalid_reason(modules: Iterable[nn.Module]) -> str | None:
    """Return why one of these modules is invalid, if one is. Does not look into them."""
    return next((m.__dict__[_MARK].reason for m in modules if _MARK in m.__dict__), None)


def require_valid(*modules: nn.Module) -> None:
    """Raise ``InvalidNetworkError`` if one of these modules is marked."""
    if (reason := invalid_reason(modules)) is not None:
        raise InvalidNetworkError(f"this network cannot be used any more: {reason}")
