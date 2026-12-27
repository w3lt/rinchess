"""Games in Portable Game Notation, so that people can watch them.

The notation of the moves comes from the rules of the project, like that of the arena.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from rinchess_rl import _native
from rinchess_rl.evaluation.results import CUTOFF, PlayedGame

LINE = 80
"""Lines of moves are shorter than this, as the export format demands."""


@dataclass(frozen=True, slots=True)
class Annotated:
    """A game with everything that follows from its moves."""

    san: tuple[str, ...]
    captures: tuple[bool, ...]
    checks: tuple[bool, ...]
    could_capture: tuple[bool, ...]
    """Whether any legal move would have captured."""
    could_check: tuple[bool, ...]
    """Whether any legal move would have given check."""
    fen: str
    """The last position."""


def annotate(game: PlayedGame) -> Annotated:
    """Play the moves of a game again. Raises ``ValueError`` for an illegal one."""
    rows, fen = _native.describe_moves(list(game.moves))
    columns = tuple(zip(*rows, strict=True)) or ((),) * 5
    san, captures, checks, could_capture, could_check = columns
    return Annotated(san, captures, checks, could_capture, could_check, fen)


def movetext(san: tuple[str, ...], outcome: str) -> str:
    """Return numbered moves and the result in short lines."""
    tokens = []
    for ply, move in enumerate(san):
        tokens += [f"{ply // 2 + 1}."] if ply % 2 == 0 else []
        tokens.append(move)
    lines, line = [], ""
    for token in (*tokens, outcome):
        if line and len(line) + 1 + len(token) >= LINE:
            lines.append(line)
            line = token
        else:
            line = f"{line} {token}".strip()
    return "\n".join([*lines, line])


def write_pgn(game: PlayedGame, annotated: Annotated, tags: Mapping[str, str]) -> str:
    """Return one game, followed by an empty line. Claims do not appear: there are no moves."""
    own = {
        "Result": game.outcome,
        "Termination": "unterminated" if game.outcome == CUTOFF else "normal",
        "TerminationReason": game.reason,
        "PlyCount": str(len(game.moves)),
    }
    lines = []
    for name, value in {**tags, **own}.items():
        text = value.replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'[{name} "{text}"]')
    return "\n".join([*lines, "", movetext(annotated.san, game.outcome), "", ""])
