"""How moves are chosen, and whether the games are chess."""

import io
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from math import exp, log
from types import ModuleType
from typing import Any

import chess
import chess.pgn
import numpy as np
import pytest

pytest.importorskip("torch")

from evaluation_cases import (
    BLACK_WINS,
    CUT,
    DRAW,
    IDS,
    WHITE_WINS,
    definition,
    league_pair,
    play_line,
    result,
    rules,
    scripted_actors,
)
from mutants import mutant
from numpy.typing import NDArray
from rinchess_rl import Observation
from rinchess_rl.evaluation import (
    EvaluationError,
    Pairing,
    PairResult,
    PlayedGame,
    plan_round,
    play_pairs,
)
from rinchess_rl.evaluation import play as play_module
from rinchess_rl.evaluation.pgn import annotate, write_pgn
from rinchess_rl.evaluation.play import Games
from rinchess_rl.evaluation.results import check_games
from rinchess_rl.strict import StateError, dumps, loads

SPECIAL = "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1 d7d5 e4d5 c8g4 d5c6 d8d6 c6b7 e8d8 b7a8n"
"""Castling, and a promotion to a knight with a capture."""
LONG = "e2e4 a7a6 e4e5 d7d5 e5d6 c8g4 d6c7 b8c6 c7d8r a8d8"
"""En passant, and a promotion to a rook with a capture and check."""
LONG_CASTLE = "e2e4 d7d5 e4d5 d8d5 b1c3 d5d8 d2d4 b8c6 c1e3 c8f5 d1d2 d8d6 e1c1 e8c8"


def play(
    pairings: Any,
    actors: Any,
    protocol: Any = None,
    function: Callable[..., Any] = play_pairs,
    **more: Any,
) -> dict[Pairing, Games]:
    found: dict[Pairing, Games] = {}

    def finished(pairing: Pairing, games: Games) -> None:
        assert pairing not in found
        found[pairing] = games

    function(pairings, actors, protocol or definition(), finished, workers=1, **more)
    return found


class Fixed:
    """Values by the order of the legal actions."""

    def __init__(self, function: Callable[[int], list[float]], padding: float = np.nan) -> None:
        self.function, self.padding = function, padding

    def values(self, observation: Observation) -> NDArray[np.floating[Any]]:
        """Return the same numbers for every position with as many actions."""
        q = np.full(observation.legal_mask.shape, self.padding)
        for row, legal in enumerate(observation.legal_mask):
            q[row, legal] = self.function(int(legal.sum()))
        return q


def test_greedy_games_use_no_random_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """Of equal values the first legal one wins, whatever the padding contains."""

    def fail(*_: object) -> None:
        raise AssertionError("a random number")

    monkeypatch.setattr(Pairing, "draw", fail)
    protocol, pair = definition(rules=rules(12)), league_pair()
    games = {
        padding: play([pair], dict.fromkeys(pair.contestants, player), protocol)[pair]
        for padding in (np.nan, np.inf, 1e30)
        for player in [Fixed(lambda n: [-7.0] * n, padding)]
    }
    one, *others = games.values()
    assert all(other == one for other in others)
    assert one[0].moves == one[1].moves
    assert all(row.probability is None and row.entropy is None for row in one[0].opening)
    assert [row.legal for row in one[0].opening][:2] == [20, 20]


def check_drawn_plies(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> None:
    used = Counter[tuple[int, int]]()
    draw = Pairing.draw

    def counted(self: Pairing, seed: int, leg: int, ply: int) -> Any:
        used[leg, ply] += 1
        return draw(self, seed, leg, ply)

    monkeypatch.setattr(Pairing, "draw", counted)
    protocol, pair = definition(rules=rules(12)), league_pair("sampled", 1)
    # Whoever draws may take any action. Whoever does not takes the first.
    actors = dict.fromkeys(pair.contestants, Fixed(lambda n: [0.0] * n))
    games = play([pair], actors, protocol, module.play_pairs)[pair]
    assert used == {(leg, ply): 1 for leg in (0, 1) for ply in range(6)}
    for game in games:
        assert len(game.opening) == 6
        for row in game.opening:
            assert row.probability == pytest.approx(1 / row.legal)
            assert row.entropy == pytest.approx(log(row.legal))


def test_exactly_six_plies_are_drawn(monkeypatch: pytest.MonkeyPatch) -> None:
    check_drawn_plies(monkeypatch, play_module)


def test_a_seventh_drawn_ply_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    old = "if ply >= definition.sampled_plies:"
    wrong = mutant(play_module, old, "if ply > definition.sampled_plies:")
    with pytest.raises(AssertionError):
        check_drawn_plies(monkeypatch, wrong)


def check_temperature(module: ModuleType) -> None:
    """Expect a softmax with T = 0.1 and no uniform share, also for Delta."""

    def values(count: int) -> list[float]:
        return [-3.0 - 0.02 * n for n in range(count)]

    protocol = definition(rules=rules(6))
    plan = [one for one in plan_round(10, IDS, protocol) if one.mode == "sampled"]
    plan = [one for one in plan if one.first.agent == "beta1" and one.number == 1]
    actors = {one: Fixed(values) for pairing in plan for one in pairing.contestants}
    found = play(plan, actors, protocol, module.play_pairs)
    assert {one.second.agent for one in found} >= {"delta1", "delta2", "gamma1"}
    for games in found.values():
        for game in games:
            for row in game.opening:
                chances = [exp(-0.2 * n) for n in range(row.legal)]
                chances = [one / sum(chances) for one in chances]
                assert row.probability is not None
                assert row.entropy is not None
                assert min(abs(row.probability - one) for one in chances) < 1e-12
                assert row.entropy == pytest.approx(-sum(one * log(one) for one in chances))


def test_everybody_has_the_same_temperature() -> None:
    check_temperature(play_module)


def test_the_temperature_of_delta_is_noticed() -> None:
    """A mutant that uses a temperature of the training."""
    old = "[definition.exploration]\n"
    training = "[type(definition.exploration)(0.05, 0.3)]\n"
    with pytest.raises(AssertionError):
        check_temperature(mutant(play_module, old, training))


def test_equal_values_give_equal_choices() -> None:
    """The same matchup draws the same in every round, and each pair and leg differently."""
    protocol = definition(rules=rules(6))
    player = Fixed(lambda n: [0.0] * n)
    games = {}
    for completed in (10, 20):
        plan = [league_pair("sampled", n, completed) for n in range(1, 5)]
        actors = dict.fromkeys(plan[0].contestants, player)
        found = play(plan, actors, protocol)
        games[completed] = [game.moves for one in plan for game in found[one]]
    assert games[10] == games[20]
    assert len(set(games[10])) == 8


def test_extreme_values_and_single_moves() -> None:
    """A gap that no float can express as a weight still gives a distribution."""
    huge = Fixed(lambda n: [-1e300, 1e300, *[-1e300] * (n - 2)] if n > 1 else [-1e300])
    pair = league_pair("sampled", 2)
    games = play([pair], dict.fromkeys(pair.contestants, huge), definition(rules=rules(40)))[pair]
    assert all(row.probability == 1 and row.entropy == 0 for one in games for row in one.opening)
    # After 1. e4 f6 2. Qh5+ there is exactly one legal move.
    forced = play_line("e2e4 f7f6 d1h5 g7g6 h5g6 h7g6", "sampled", rules=rules(6))
    assert [row.legal for row in forced[0].opening][3] == 1
    assert forced[0].opening[3].entropy == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_a_legal_value_that_is_no_number_ends_the_work(bad: float, mode: str) -> None:
    pair = league_pair(mode, 1)
    players = {
        pair.first: Fixed(lambda n: [0.0] * n),
        pair.second: Fixed(lambda n: [*[0.0] * (n - 1), bad]),
    }
    with pytest.raises(EvaluationError, match=r"alpha1\+beta1.*not finite"):
        play([pair], players)


def test_order_and_slots_change_no_game() -> None:
    protocol = definition(rules=rules(30))
    plan = plan_round(100, IDS, protocol)[::7]
    base = play(plan, scripted_actors(plan), protocol)
    assert len(base) == len(plan)
    for order, slots, batch in ((plan[::-1], 240, 128), (plan, 2, 1), (plan, 14, 5)):
        other = replace(protocol, slots=slots, inference_batch=batch)
        assert play(order, scripted_actors(plan), other) == base


def test_the_whole_schedule_of_a_major_round() -> None:
    """All 600 games of C = 100 with 40 contestants, played again and written as PGN."""
    protocol = definition(rules=rules(60))
    plan = plan_round(100, IDS, protocol)
    actors = scripted_actors(plan)
    assert len(plan) == 300
    assert len(actors) == 40
    found = play(plan, actors, protocol)
    assert found.keys() == set(plan)
    checked = [replace(result(one, "*", "*"), games=games) for one, games in found.items()]
    check_games(checked, protocol)
    assert all(player.rows for player in actors.values())
    for games in list(found.values())[::10]:
        for game in games:
            assert_pgn(game)


def assert_pgn(game: PlayedGame) -> chess.Board:
    """Read a game with another implementation of chess, and compare everything."""
    annotated = annotate(game)
    text = write_pgn(game, annotated, {"Event": 'a "b" \\ c', "White": "A", "Black": "B"})
    assert all(len(line) <= 80 for line in text.split("\n\n", 1)[1].splitlines())
    read = chess.pgn.read_game(io.StringIO(text))
    assert read is not None
    assert not read.errors
    assert read.headers["Event"] == 'a "b" \\ c'
    assert read.headers["Result"] == game.outcome
    assert "FEN" not in read.headers
    moves = [move.uci() for move in read.mainline_moves()]
    assert moves == list(game.moves)
    board = chess.Board()
    for ply, text in enumerate(moves):
        legal = list(board.legal_moves)
        move = chess.Move.from_uci(text)
        assert annotated.captures[ply] == board.is_capture(move)
        assert annotated.checks[ply] == board.gives_check(move)
        assert annotated.could_capture[ply] == any(map(board.is_capture, legal))
        assert annotated.could_check[ply] == any(map(board.gives_check, legal))
        assert annotated.san[ply] == board.san(move)
        board.push(move)
    assert annotated.fen.split()[:4] == board.fen(en_passant="legal").split()[:4] or (
        annotated.fen.split()[:4] == board.fen(en_passant="fen").split()[:4]
    )
    assert (game.reason == "checkmate") == board.is_checkmate()
    if board.is_checkmate():
        assert game.outcome == ("0-1" if board.turn else "1-0")
    return board


@pytest.mark.parametrize("mode", ["greedy", "sampled"])
@pytest.mark.parametrize(
    ("line", "cap", "outcome", "reason"),
    [
        (WHITE_WINS, 400, "1-0", "checkmate"),
        (BLACK_WINS, 400, "0-1", "checkmate"),
        (BLACK_WINS, 4, "0-1", "checkmate"),  # The mate is the last ply that is allowed.
        (WHITE_WINS, 7, "1-0", "checkmate"),
        (DRAW, 400, "1/2-1/2", "threefold-repetition"),
        (DRAW, 8, "1/2-1/2", "threefold-repetition"),
        (CUT, 10, "*", "max-plies"),
        (SPECIAL, 15, "*", "max-plies"),
        (LONG, 10, "*", "max-plies"),
        (LONG_CASTLE, 14, "*", "max-plies"),
    ],
)
def test_real_games(line: str, cap: int, outcome: str, reason: str, mode: str) -> None:
    for leg, game in enumerate(play_line(line, mode, rules=rules(cap))):
        assert (game.leg, " ".join(game.moves)) == (leg, line)
        assert (game.outcome, game.reason) == (outcome, reason)
        assert len(game.opening) == min(6, len(game.moves))
        assert_pgn(game)


def test_special_moves_have_their_notation() -> None:
    first = annotate(play_line(SPECIAL, rules=rules(15))[0]).san
    assert "O-O" in first
    assert first[-1] == "bxa8=N"
    second = annotate(play_line(LONG, rules=rules(10))[0])
    assert second.san[4] == "exd6"
    assert second.captures[4]
    assert second.san[8] == "cxd8=R+"
    assert second.checks[8]
    third = annotate(play_line(LONG_CASTLE, rules=rules(14))[0]).san
    assert third[-2:] == ("O-O-O", "O-O-O")


def test_results_that_were_changed_are_noticed() -> None:
    pair, protocol = league_pair(), definition(rules=rules(10))
    good = result(pair, "1-0", "*")
    check_games([good], protocol)
    first, second = good.games
    for wrong in (
        replace(first, outcome="0-1"),
        replace(first, outcome="*", reason="max-plies"),
        replace(first, moves=first.moves[:-1]),
        replace(first, moves=(*first.moves, "a7a6")),
        replace(first, moves=("e2e5", *first.moves[1:])),
        replace(first, moves=("zz", *first.moves[1:])),
        replace(first, opening=first.opening[:-1]),
    ):
        with pytest.raises(StateError):
            check_games([replace(good, games=(wrong, second))], protocol)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["games"].pop(),
        lambda d: d["games"].reverse(),
        lambda d: d["games"].append(d["games"][0]),
        lambda d: d["games"].__setitem__(1, d["games"][0]),
        lambda d: d["sides"].reverse(),
        lambda d: d["sides"][0].update(completed=0),
        lambda d: d["games"][0].update(outcome="0-1"),
        lambda d: d["games"][0].update(moves="e2e4"),
        lambda d: d.update(version=2),
        lambda d: d.update(more=1),
    ],
)
def test_incomplete_and_exchanged_documents_are_refused(change: Callable[[Any], Any]) -> None:
    document = result(league_pair(), "1-0", "1/2-1/2").to_document()
    assert PairResult.from_document(loads(dumps(document), "x")).to_document() == document
    change(document)
    with pytest.raises(StateError):
        PairResult.from_document(document)


def test_no_pair_begins_after_the_time_is_over() -> None:
    """Pairs that were begun are finished, and nothing is lost."""
    protocol = definition(rules=rules(20), slots=8)
    plan, answers = plan_round(10, IDS, protocol)[:20], iter([True] * 5 + [False] * 99)
    found = play(plan, scripted_actors(plan), protocol, may_begin=lambda: next(answers))
    assert list(plan[:5]) == sorted(found, key=plan.index)
    assert play(plan, {}, protocol, may_begin=lambda: False) == {}
