"""Which games there are, compared with an oracle that was written from the table of the brief."""

import inspect as source_of
from collections import Counter

import pytest

pytest.importorskip("torch")

from evaluation_cases import IDS, definition
from mutants import mutant
from rinchess_rl.evaluation import (
    Cadence,
    Contestant,
    EvaluationDefinition,
    Pairing,
    RunEvaluation,
    plan_exhibition,
    plan_round,
    smoke_evaluation,
)
from rinchess_rl.evaluation import definition as definition_module
from rinchess_rl.evaluation import schedule as schedule_module
from rinchess_rl.replay import GameRules
from rinchess_rl.strict import StateError, dumps, loads

PUBLISHED = {
    0: (0, 0, []),
    10: (280, 0, []),
    25: (0, 80, [0]),
    50: (280, 80, [25]),
    75: (0, 80, [50]),
    100: (280, 320, [0, 25, 50, 75]),
    200: (280, 320, [0, 125, 150, 175]),
}


def oracle(completed: int) -> tuple[bool, list[int]]:
    """Say what the brief demands, without any code of the implementation."""
    if completed == 0:
        return False, []
    if completed % 100 == 0:
        return True, [0, completed - 75, completed - 50, completed - 25]
    return completed % 10 == 0, [completed - 25] if completed % 25 == 0 else []


def test_all_boundaries_of_a_run() -> None:
    protocol, games = definition(), Counter[str]()
    pairs = {(one, two) for n, one in enumerate(IDS) for two in IDS[n + 1 :]}
    assert len(IDS) == 8
    assert len(pairs) == 28
    for completed in range(1001):
        plan = plan_round(completed, IDS, protocol)
        has_league, anchors = oracle(completed)
        league = [one for one in plan if one.kind == "league"]
        old = [one for one in plan if one.kind == "history"]
        assert len(league) + len(old) == len(plan) == len({one.name for one in plan})
        expected = {(*pair, n) for pair in pairs for n in range(5)} if has_league else set()
        assert {(one.first.agent, one.second.agent, one.number) for one in league} == expected
        assert {(one.first, one.second.agent, one.second.completed, one.number) for one in old} == {
            (Contestant(name, completed), name, anchor, n)
            for name in IDS
            for anchor in anchors
            for n in range(5)
        }
        for one in plan:
            assert one.first != one.second
            assert one.mode == ("greedy" if one.number == 0 else "sampled")
            assert Pairing.from_name(one.name) == one
        if has_league:
            seats = Counter(
                (side(leg).agent, side.__name__)
                for one in league
                for leg in (0, 1)
                for side in (one.white, one.black)
            )
            assert set(seats.values()) == {35}
            assert len(seats) == 16
        if completed in PUBLISHED:
            assert PUBLISHED[completed] == (2 * len(league), 2 * len(old), anchors)
        if completed <= 100:
            games.update({"league": 2 * len(league), "history": 2 * len(old)})
    assert games == {"league": 2800, "history": 560}


def test_exports_and_what_is_kept_for_later() -> None:
    cadence = Cadence()
    exported = [n for n in range(1001) if cadence.is_exported(n)]
    assert exported == sorted({*range(0, 1001, 10), *range(0, 1001, 25)})
    assert len(exported) == 121
    assert sum(n <= 100 for n in exported) == 13
    for completed in range(1001):
        kept = set(cadence.kept(completed))
        assert 0 in kept
        assert len(kept) <= 5
        assert kept <= set(exported)
        # Everything that a child needs later was exported before it began, or comes after it.
        for later in range(completed + 1, completed + 201):
            assert {n for n in oracle(later)[1] if n <= completed} <= kept
        assert set(oracle(completed)[1]) <= kept


def test_the_plan_only_depends_on_its_arguments() -> None:
    protocol = definition()
    assert plan_round(100, IDS[::-1], protocol) == plan_round(100, IDS, protocol)
    text = source_of.getsource(schedule_module)
    assert "import time" not in text
    assert "random" not in text.replace("random numbers", "")
    with pytest.raises(ValueError, match="impossible round"):
        plan_round(10, [*IDS, "alpha1"], protocol)
    # The initial agents and the first anchor are different things, although both are G0 at 25.
    assert {one.second.completed for one in plan_round(25, IDS, protocol)} == {0}


def test_exhibitions_are_no_rounds() -> None:
    plan = plan_exhibition(5, ["gamma2", "alpha1"], definition())
    assert [one.name for one in plan][:2] == [
        "C5/exhibition/alpha1+gamma2/greedy/0",
        "C5/exhibition/alpha1+gamma2/sampled/1",
    ]
    with pytest.raises(ValueError, match="at least two"):
        plan_exhibition(5, ["alpha1"], definition())


@pytest.mark.parametrize(
    "name",
    [
        "C10/league/beta1+alpha1/greedy/0",
        "C10/league/alpha1+alpha1/greedy/0",
        "C10/league/alpha1+C0/greedy/0",
        "C10/history/alpha1+C10/greedy/0",
        "C10/history/alpha1+beta1/greedy/0",
        "C010/league/alpha1+beta1/greedy/0",
        "C10/league/alpha1+beta1/greedy/0 ",
        "",
    ],
)
def test_other_names_are_refused(name: str) -> None:
    with pytest.raises(StateError):
        Pairing.from_name(name)


def test_random_numbers_of_matchups() -> None:
    """They differ between everything that can differ in a round, and not between rounds."""
    plan = [one for one in plan_round(100, IDS, definition()) if one.mode == "sampled"]
    first = {
        (one.name, leg, ply): one.draw(1, leg, ply).unit()
        for one in plan
        for leg in (0, 1)
        for ply in range(6)
    }
    assert len(set(first.values())) == len(first) == 240 * 2 * 6
    later = {one.name: one for one in plan_round(200, IDS, definition())}
    for one in plan:
        if one.kind == "league" or one.second.completed == 0:
            other = later[one.name.replace("C100/", "C200/")]
            assert other.draw(1, 0, 3).unit() == first[one.name, 0, 3]
            assert other.draw(2, 0, 3).unit() != first[one.name, 0, 3]


def test_definitions_survive_files_and_nothing_else() -> None:
    for one in (definition(), smoke_evaluation()):
        assert EvaluationDefinition.from_record(loads(dumps(one.to_record()), "x")) == one
    run = RunEvaluation(definition())
    assert run.limit == 1000
    assert RunEvaluation.from_record(run.to_record()) == run
    assert definition(seed=2).name != definition().name != definition(device="mps").name
    record = definition().to_record()
    for changes in (
        {"version": 2},
        {"greedy_rule": "another"},
        {"temperature": 0.0},
        {"sampled": -1},
        {"more": 1},
        {"cadence": {"league": 10, "history": 25, "major": 60}},
    ):
        with pytest.raises(StateError):
            EvaluationDefinition.from_record(record | changes)
    with pytest.raises(StateError, match="another name"):
        RunEvaluation.from_record(run.to_record() | {"name": definition(seed=9).name})
    explicit = GameRules(draw_policy="explicit", max_plies=400, perspective="actor", history=8)
    with pytest.raises(ValueError, match="automatic claims"):
        definition(rules=explicit)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("for n in (3, 2, 1)))", "for n in (3, 1, 1)))"),  # C - 25 twice, and no C - 50.
        ("return (0, *(completed", "return (*(), *(completed"),  # Without the initial agents.
        ("sorted({0, *(one for", "sorted({*(one for"),  # G0 is lost for a child.
        ("completed > 0 and completed % self.league", "completed % self.league"),
        ("if completed % self.major:", "if True:"),
    ],
)
def test_wrong_cadences_are_noticed(old: str, new: str, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = mutant(definition_module, old, new).Cadence()
    monkeypatch.setattr("test_evaluation_schedule.Cadence", lambda: wrong)
    protocol = definition()
    object.__setattr__(protocol, "cadence", wrong)
    monkeypatch.setattr("test_evaluation_schedule.definition", lambda: protocol)

    def check() -> None:
        test_all_boundaries_of_a_run()
        test_exports_and_what_is_kept_for_later()

    with pytest.raises(AssertionError):
        check()


def test_a_random_key_with_the_present_round_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    old = "key = (self.kind, self.first.agent"
    wrong = mutant(schedule_module, old, "key = (self.completed, self.kind, self.first.agent")
    monkeypatch.setattr("test_evaluation_schedule.plan_round", wrong.plan_round)
    with pytest.raises(AssertionError):
        test_random_numbers_of_matchups()
