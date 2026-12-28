"""Counting games, compared with a second way of counting, and reports about them."""

import csv
import io
import json
import random
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import chess.pgn
import pytest

pytest.importorskip("torch")

from evaluation_cases import IDS, definition, league_pair, result, results, rules
from mutants import mutant
from rinchess_rl.evaluation import Contestant, Pairing, PairResult, plan_exhibition, plan_round
from rinchess_rl.evaluation import score as score_module
from rinchess_rl.evaluation.report import ReportSource, Round, build_report
from rinchess_rl.evaluation.score import flat_signals, history, league

OUTCOMES = ("1-0", "0-1", "1/2-1/2", "*")
PROTOCOL = definition(rules=rules(10))


def invented(completed: int, seed: int = 0) -> dict[Pairing, PairResult | None]:
    numbers = random.Random(seed)
    plan = plan_round(completed, IDS, PROTOCOL)
    return results(plan, {one: tuple(numbers.choices(OUTCOMES, k=2)) for one in plan})  # type: ignore[misc]


def oracle(
    entries: Mapping[Pairing, PairResult | None], agent: str, modes: tuple[str, ...]
) -> dict[str, Any]:
    """Count the games of one agent from what a PGN would say: names, colors, and results."""
    points = {"1-0": (1.0, 0.0), "0-1": (0.0, 1.0), "1/2-1/2": (0.5, 0.5)}
    raw: list[float] = []
    paired: list[Any] = []
    excluded, cutoffs = 0, 0
    for pairing, found in entries.items():
        if found is None or pairing.mode not in modes:
            continue
        own = []
        for leg, game in enumerate(found.games):
            seats = [pairing.first.agent, pairing.second.agent]
            white, black = seats if leg == 0 else seats[::-1]
            if agent not in (white, black):
                break
            color = 0 if white == agent else 1
            own.append(points[game.outcome][color] if game.outcome in points else None)
        if not own:
            continue
        cutoffs += own.count(None)
        raw += [one for one in own if one is not None]
        if None in own:
            excluded += 1
        else:
            paired += own
    return {
        "wins": raw.count(1.0),
        "draws": raw.count(0.5),
        "losses": raw.count(0.0),
        "cutoffs": cutoffs,
        "points": sum(raw),
        "finished_score": sum(raw) / len(raw) if raw else None,
        "excluded_pairs": excluded,
        "complete_pairs": len(paired) // 2,
        "score": sum(paired) / len(paired) if paired else None,
    }


VIEWS = {"greedy": ("greedy",), "sampled": ("sampled",), "combined": ("greedy", "sampled")}


def check_tables(module: ModuleType) -> None:
    for seed in range(5):
        entries = invented(10, seed)
        found = module.league(entries, IDS)
        for view, modes in VIEWS.items():
            table = {row["agent"]: row for row in found[view]["table"]}
            assert table.keys() == set(IDS)
            scores = {}
            for name in IDS:
                expected = oracle(entries, name, modes)
                assert {key: table[name][key] for key in expected} == expected
                scores[name] = expected["score"]
                assert table[name]["scheduled_games"] == 14 * (5 if len(modes) == 2 else 0) + (
                    0 if len(modes) == 2 else 14 if view == "greedy" else 56
                )
                colors = [table[name][color] for color in ("white", "black")]
                for key in ("wins", "draws", "losses", "cutoffs"):
                    assert sum(one[key] for one in colors) == table[name][key]
            for name, own in scores.items():
                better = sum(
                    one is not None and own is not None and one > own for one in scores.values()
                )
                assert table[name]["rank"] == (None if own is None else 1 + better)
            matrix = found[view]["matrix"]
            for one in IDS:
                for two in IDS:
                    if one == two:
                        assert matrix[one][two] is None
                        continue
                    left, right = matrix[one][two], matrix[two][one]
                    assert (left["wins"], left["draws"]) == (right["losses"], right["draws"])
                    assert left["excluded_pairs"] == right["excluded_pairs"]
                    if left["score"] is not None:
                        assert left["score"] + right["score"] == pytest.approx(1)


def check_one_cutoff(module: ModuleType) -> None:
    """Count a win and a cutoff as one win, one cutoff, and no pair."""
    pair = league_pair()
    for outcomes in (("1-0", "*"), ("*", "0-1")):  # Alpha wins with White, or with Black.
        found = module.league({pair: result(pair, *outcomes)}, ["alpha1", "beta1"])
        rows = {row["agent"]: row for row in found["greedy"]["table"]}
        one, two = rows["alpha1"], rows["beta1"]
        assert (one["wins"], one["cutoffs"], one["complete_pairs"]) == (1, 1, 0)
        assert (one["score"], two["score"], one["rank"]) == (None, None, None)
        assert (one["finished_score"], two["finished_score"]) == (1.0, 0.0)
        assert one["coverage"] == 0
        assert found["sampled"]["table"][0]["coverage"] is None


def test_tables_agree_with_a_second_count() -> None:
    check_tables(score_module)


def test_a_pair_with_one_cutoff_has_no_score() -> None:
    check_one_cutoff(score_module)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("if one is None or two is None:", "if one is None and two is None:"),
        ("(seat == leg) else 0", "(seat == 0) else 0"),
        ("1 + sum(one is not None and one > own", "1 + sum(one is not None and one >= own"),
    ],
)
def test_wrong_counts_are_noticed(old: str, new: str) -> None:
    wrong = mutant(score_module, old, new)
    with pytest.raises(AssertionError):
        check_tables(wrong)


def test_a_cutoff_that_only_costs_one_game_is_noticed() -> None:
    old = "if one is None or two is None:"
    with pytest.raises(AssertionError):
        check_one_cutoff(mutant(score_module, old, "if one is None and two is None:"))


def test_exchanged_colors_and_equal_scores() -> None:
    pair = league_pair()
    split = league({pair: result(pair, "1-0", "1-0")}, ["alpha1", "beta1"])["greedy"]["table"]
    draws = league({pair: result(pair, "1/2-1/2", "1/2-1/2")}, ["alpha1", "beta1"])["greedy"]
    for table in (split, draws["table"]):
        assert [(row["rank"], row["agent"], row["score"]) for row in table] == [
            (1, "alpha1", 0.5),
            (1, "beta1", 0.5),
        ]
    everything = results(plan_round(10, IDS, PROTOCOL), {}, other="*")
    table = league(everything, IDS)["combined"]["table"]
    assert [(row["rank"], row["agent"], row["score"]) for row in table] == [
        (None, name, None) for name in IDS
    ]


def test_history_stays_out_of_the_league() -> None:
    entries = invented(100)
    with pytest.raises(ValueError, match="earlier selves"):
        league(entries, IDS)
    rows = history(entries)
    assert [(row["agent"], row["anchor"]) for row in rows] == [
        (name, anchor) for name in IDS for anchor in (0, 25, 50, 75)
    ]
    for row in rows:
        assert row["is_initial"] == (row["anchor"] == 0)
        own = [one for one in entries if one.kind == "history" and one.first.agent == row["agent"]]
        own = [one for one in own if one.second.completed == row["anchor"]]
        wins = sum(
            entries[one].games[leg].outcome == won  # type: ignore[union-attr]
            for one in own
            for leg, won in enumerate(("1-0", "0-1"))
        )
        assert row["combined"]["wins"] == wins
        assert row["combined"]["scheduled_games"] == 10


def rounds(*scores: tuple[int, int]) -> dict[int, list[dict[str, Any]]]:
    """Return major rounds in which alpha1 won and lost so many of its ten games against G0."""
    found = {}
    for index, (wins, losses) in enumerate(scores, 1):
        completed = 100 * index
        plan = [
            Pairing(
                "history",
                completed,
                Contestant("alpha1", completed),
                Contestant("alpha1", 0),
                "greedy" if n == 0 else "sampled",
                n,
            )
            for n in range(5)
        ]
        points = [1] * wins + [-1] * losses + [0] * (10 - wins - losses)
        outcomes = {}
        for n, one in enumerate(plan):
            names = [{1: "1-0", -1: "0-1", 0: "1/2-1/2"}[points[2 * n]]]
            names.append({1: "0-1", -1: "1-0", 0: "1/2-1/2"}[points[2 * n + 1]])
            outcomes[one] = (names[0], names[1])
        found[completed] = history(results(plan, outcomes))
    return found


def test_flat_scores_are_only_a_hint() -> None:
    def signal(found: Any, latest: tuple[int, ...] = (100, 200, 300)) -> tuple[Any, Any]:
        one = flat_signals(found, latest, ["alpha1"])[0]
        return one["state"], one["level"]

    assert signal(rounds((5, 5), (6, 5 - 1), (5, 5))) == ("changing", None)
    assert signal(rounds((5, 5), (5, 4), (5, 5))) == ("flat", None)  # 0.5, 0.55, and 0.5.
    assert signal(rounds((10, 0), (9, 0), (10, 0))) == ("flat", "saturated at the top")
    assert signal(rounds((0, 10), (0, 10), (0, 9))) == ("flat", "saturated at the bottom")
    assert signal(rounds((5, 5), (5, 5)), (100, 200)) == ("insufficient evidence", None)
    # A missing round is not replaced by an older one.
    four = rounds((5, 5), (5, 5), (5, 5), (5, 5))
    del four[300]
    assert signal(four, (200, 300, 400)) == ("insufficient evidence", None)
    cut = rounds((5, 5), (5, 5), (5, 5))
    cut[200][0]["combined"]["coverage"] = 0.8
    assert signal(cut) == ("insufficient evidence", None)


def source(completed: int, **changes: Any) -> ReportSource:
    values: dict[str, Any] = {
        "is_official": True,
        "run": "run",
        "branch": "b1",
        "label": "test",
        "configuration": "c",
        "snapshot": "s",
        "agents": IDS,
        "definition": PROTOCOL,
        "round": Round(completed, invented(completed)),
    }
    return ReportSource(**(values | changes))


def test_reports_contain_every_game_once() -> None:
    entries = invented(100)
    missing = next(iter(entries))
    entries[missing] = None
    files = build_report(source(100, round=Round(100, entries)))
    assert files == build_report(source(100, round=Round(100, entries)))
    document = json.loads(files["report.json"], parse_constant=lambda _: 1 / 0)
    assert document["coverage"] == {
        "scheduled_pairs": 300,
        "played_pairs": 299,
        "missing": [missing.name],
    }
    rows = list(csv.DictReader(io.StringIO(files["games.csv"].decode())))
    assert len(rows) == len({row["game"] for row in rows}) == 598
    games = {}
    pages = [name for name in files if name.startswith("pgn/")]
    assert len(pages) == 28 + 32
    for name in pages:
        stream = io.StringIO(files[name].decode())
        while (one := chess.pgn.read_game(stream)) is not None:
            assert not one.errors
            games[one.headers["GameId"]] = one
    assert games.keys() == {row["game"] for row in rows}
    for row in rows:
        headers = games[row["game"]].headers
        assert headers["WhiteAgent"] == f"{row['white']}@G{row['white_completed']}"
        assert headers["BlackAgent"] == f"{row['black']}@G{row['black_completed']}"
        assert (headers["Result"], headers["TerminationReason"]) == (row["result"], row["reason"])
        moves = " ".join(move.uci() for move in games[row["game"]].mainline_moves())
        assert moves == row["moves"]
    text = files["report.md"].decode()
    assert "INCOMPLETE: 1 pairs" in text
    assert "Gamma 2 @ G100" in text
    assert "G0 (untrained)" in text
    assert "insufficient evidence" in text
    assert all(f"({name})" in files["index.md"].decode() for name in pages)


def test_an_old_league_has_its_own_number() -> None:
    last = Round(20, invented(20))
    text = build_report(source(25, last_league=last))["report.md"].decode()
    assert "## League at G20" in text
    assert "There was no league at G25" in text
    assert "## League at G25" not in text
    alone = build_report(source(25))["report.md"].decode()
    assert "This branch has no league until now." in alone


def test_the_descriptions_have_denominators() -> None:
    """Counted by hand for one pair: a mate with one capture and check, and a repetition."""
    pair = league_pair()
    found = build_report(
        source(10, agents=("alpha1", "beta1"), round=Round(10, {pair: result(pair, "1-0", "*")}))
    )
    games = json.loads(found["report.json"])["games"]
    one = games["league"]["greedy"]
    assert one["games"] == 2
    assert one["mates"] == {"games": 1, "share_of_games": 0.5}
    assert one["captures"]["played"] == 1
    assert one["checks"]["played"] == 1
    assert one["plies"] == {"shortest": 7, "median": 8.5, "mean": 8.5, "longest": 10}
    assert one["white_score_of_finished_games"] == 1.0
    assert games["league"]["sampled"]["mates"]["share_of_games"] is None
    assert games["by_agent"]["alpha1"]["plies"] + games["by_agent"]["beta1"]["plies"] == 17


def test_exhibitions_say_what_they_are() -> None:
    plan = plan_exhibition(5, ["alpha1", "beta1"], PROTOCOL)
    files = build_report(
        source(5, is_official=False, agents=("alpha1", "beta1"), round=Round(5, results(plan, {})))
    )
    assert "belongs to no round" in files["report.md"].decode()
    document = json.loads(files["report.json"])
    assert document["is_official"] is False
    assert document["flat_signals"] is None
