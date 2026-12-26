"""The same game with exchanged colors and reflected ranks."""

from rinchess_rl import Start


def swap_square(name: str) -> str:
    """Reflect the rank of a square such as ``e4``."""
    return f"{name[0]}{9 - int(name[1])}"


def swap_move(move: str) -> str:
    """Reflect a move in UCI notation."""
    return swap_square(move[:2]) + swap_square(move[2:4]) + move[4:]


def swap_action(name: str) -> str:
    """Reflect the name of an action, such as ``claim:fifty-move-rule:e2e4``."""
    *claim, last = name.split(":")
    if len(claim) == 1:
        return name  # A claim without a move.
    return ":".join([*claim, swap_move(last)])


def swap_fen(fen: str) -> str:
    """Exchange the colors of a position and reflect its ranks."""
    board, side, castling, target, *clocks = fen.split()
    board = "/".join(reversed(board.swapcase().split("/")))
    side = {"w": "b", "b": "w"}[side]
    castling = "".join(sorted(castling.swapcase()))  # Capitals come first, as in KQkq.
    target = target if target == "-" else swap_square(target)
    return " ".join([board, side, castling, target, *clocks])


INITIAL = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def swap_start(start: Start) -> Start:
    """Exchange the colors of a position and of all moves that led on from it."""
    moves = " ".join(swap_move(move) for move in start.moves.split())
    return Start(swap_fen(start.fen or INITIAL), moves)
