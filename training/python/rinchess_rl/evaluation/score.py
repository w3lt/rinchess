"""Counting games as the arena does.

Every finished game is in the raw numbers. A *score* only uses pairs in which both games were
finished: a game that was cut off has no result, and its partner alone would favor one color. So
such a pair is excluded as a whole. A score without any game is ``None`` and never 0.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rinchess_rl.evaluation.results import CUTOFF, PairResult
from rinchess_rl.evaluation.schedule import MODES, Mode, Pairing

type Entries = Mapping[Pairing, PairResult | None]
"""All planned pairs, with ``None`` for those without a result."""

FLAT_SPAN = 0.05
SATURATED = 0.95
SIGNAL_ROUNDS = 3


@dataclass(slots=True)
class Record:
    """Wins, draws, and losses of one player."""

    wins: int = 0
    draws: int = 0
    losses: int = 0

    def add(self, half_points: int) -> None:
        """Count a finished game."""
        self.wins += half_points == 2
        self.draws += half_points == 1
        self.losses += half_points == 0

    @property
    def games(self) -> int:
        """The number of games."""
        return self.wins + self.draws + self.losses

    @property
    def points(self) -> float:
        """One for a win and a half for a draw."""
        return self.wins + self.draws / 2

    @property
    def score(self) -> float | None:
        """Points for each game, or ``None`` without any."""
        return self.points / self.games if self.games else None


@dataclass(slots=True)
class Tally:
    """What one player reached against some others."""

    pairs: int = 0
    complete: int = 0
    """Pairs in which both games were finished."""
    excluded: int = 0
    """Pairs that were played, but not finished in at least one game."""
    cutoffs: int = 0
    finished: Record = field(default_factory=Record)
    """All finished games."""
    paired: Record = field(default_factory=Record)
    """The games of complete pairs, which alone make the score."""
    colors: tuple[Record, Record] = field(default_factory=lambda: (Record(), Record()))
    """All finished games with White and with Black."""
    color_cutoffs: list[int] = field(default_factory=lambda: [0, 0])

    def add(self, result: PairResult | None, seat: int) -> None:
        """Count one planned pair for its first (0) or its second (1) contestant."""
        self.pairs += 1
        if result is None:
            return
        found = [half_points(result, seat, leg) for leg in (0, 1)]
        for leg, points in enumerate(found):
            color = 0 if seat == leg else 1
            if points is None:
                self.cutoffs += 1
                self.color_cutoffs[color] += 1
            else:
                self.finished.add(points)
                self.colors[color].add(points)
        one, two = found
        if one is None or two is None:
            self.excluded += 1
        else:
            self.complete += 1
            self.paired.add(one)
            self.paired.add(two)

    @property
    def score(self) -> float | None:
        """Points for each game of the complete pairs."""
        return self.paired.score

    def to_dict(self) -> dict[str, Any]:
        """Return all numbers for a report."""
        played = self.finished.games + self.cutoffs
        return {
            "scheduled_games": 2 * self.pairs,
            "completed_games": played,
            "wins": self.finished.wins,
            "draws": self.finished.draws,
            "losses": self.finished.losses,
            "cutoffs": self.cutoffs,
            "points": self.finished.points,
            "finished_score": self.finished.score,
            "scheduled_pairs": self.pairs,
            "complete_pairs": self.complete,
            "excluded_pairs": self.excluded,
            "missing_pairs": self.pairs - self.complete - self.excluded,
            "score": self.score,
            "coverage": self.complete / self.pairs if self.pairs else None,
            **{
                name: {
                    "wins": one.wins,
                    "draws": one.draws,
                    "losses": one.losses,
                    "cutoffs": cutoffs,
                    "finished_score": one.score,
                }
                for name, one, cutoffs in zip(
                    ("white", "black"), self.colors, self.color_cutoffs, strict=True
                )
            },
        }


def half_points(result: PairResult, seat: int, leg: int) -> int | None:
    """Return 2 for a win of a contestant, 1 for a draw, 0 for a loss, and ``None`` for neither."""
    outcome = result.games[leg].outcome
    if outcome == CUTOFF:
        return None
    if outcome == "1/2-1/2":
        return 1
    return 2 if (outcome == "1-0") == (seat == leg) else 0


def tally(rows: Iterable[tuple[PairResult | None, int]]) -> Tally:
    """Count some planned pairs, each with the seat of the player whose numbers these are."""
    found = Tally()
    for result, seat in rows:
        found.add(result, seat)
    return found


def by_mode(rows: Iterable[tuple[Pairing, PairResult | None, int]]) -> dict[str, Tally]:
    """Count the greedy pairs, those with random openings, and all of them."""
    kept = list(rows)
    parts: dict[str, tuple[Mode, ...]] = {**{mode: (mode,) for mode in MODES}, "combined": MODES}
    return {
        name: tally((result, seat) for pairing, result, seat in kept if pairing.mode in modes)
        for name, modes in parts.items()
    }


def league(entries: Entries, agents: Sequence[str]) -> dict[str, Any]:
    """Return a table and a matrix for each policy. Other kinds of games are an error."""
    if any(pairing.kind == "history" for pairing in entries):
        raise ValueError("games against earlier selves do not belong into a league")
    seats = [(pairing, result, seat) for pairing, result in entries.items() for seat in (0, 1)]
    totals = {
        name: by_mode(one for one in seats if one[0].contestants[one[2]].agent == name)
        for name in agents
    }
    meetings = {
        (name, other): by_mode(
            one
            for one in seats
            if [one[0].contestants[n].agent for n in (one[2], 1 - one[2])] == [name, other]
        )
        for name in agents
        for other in agents
        if name != other
    }
    return {
        mode: {
            "table": ranked({name: totals[name][mode] for name in agents}),
            "matrix": {
                name: {
                    other: None if other == name else meetings[name, other][mode].to_dict()
                    for other in agents
                }
                for name in agents
            },
        }
        for mode in (*MODES, "combined")
    }


def ranked(tallies: Mapping[str, Tally]) -> list[dict[str, Any]]:
    """Return rows from the best score on. Equal scores share a rank, and no score has none.

    The names only decide the order in which equal ones are shown.
    """
    scores = {name: one.score for name, one in tallies.items()}
    order = sorted(tallies, key=lambda name: (scores[name] is None, -(scores[name] or 0.0), name))
    return [
        {
            "rank": None
            if (own := scores[name]) is None
            else 1 + sum(one is not None and one > own for one in scores.values()),
            "agent": name,
            **tallies[name].to_dict(),
        }
        for name in order
    ]


def history(entries: Entries) -> list[dict[str, Any]]:
    """Return the score of each agent against each of its earlier selves, never added up."""
    groups: dict[tuple[str, int], list[tuple[Pairing, PairResult | None, int]]] = {}
    for pairing, result in entries.items():
        if pairing.kind == "history":
            key = (pairing.first.agent, pairing.second.completed)
            groups.setdefault(key, []).append((pairing, result, 0))
    return [
        {
            "agent": agent,
            "anchor": anchor,
            "is_initial": anchor == 0,
            **{mode: one.to_dict() for mode, one in by_mode(groups[agent, anchor]).items()},
        }
        for agent, anchor in sorted(groups)
    ]


def flat_signals(
    rounds: Mapping[int, Sequence[Mapping[str, Any]]],
    latest: Sequence[int],
    agents: Sequence[str],
) -> list[dict[str, Any]]:
    """Say for each agent whether its scores against its initial self stay the same.

    ``rounds`` contains ``history`` of major rounds, and ``latest`` says which of them there
    should be by now. One that is missing is not replaced by an older one. This is a hint for
    people. It never stops a run, and three equal scores of ten games cannot show that nothing
    changes.
    """
    found = []
    for agent in agents:
        own = {
            count: next(
                (r for r in rounds.get(count, ()) if (r["agent"], r["anchor"]) == (agent, 0)), None
            )
            for count in latest
        }
        series = [
            {
                "completed": count,
                **{mode: row[mode]["score"] if row else None for mode in (*MODES, "combined")},
                "is_complete": row is not None and row["combined"]["coverage"] == 1,
            }
            for count, row in own.items()
        ]
        scores = [score for one in series if isinstance(score := one["combined"], float)]
        span, level = None, None
        is_complete = all(one["is_complete"] for one in series)
        if len(scores) < SIGNAL_ROUNDS or not is_complete:
            state = "insufficient evidence"
        else:
            span = max(scores) - min(scores)
            # Scores are multiples of 1/20, which floats do not represent exactly.
            state = "flat" if span <= FLAT_SPAN + 1e-9 else "changing"
            if min(scores) >= SATURATED - 1e-9:
                level = "saturated at the top"
            elif max(scores) <= 1 - SATURATED + 1e-9:
                level = "saturated at the bottom"
        found.append(
            {"agent": agent, "state": state, "level": level, "span": span, "series": series}
        )
    return found
