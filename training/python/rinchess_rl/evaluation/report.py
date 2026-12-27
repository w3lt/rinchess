"""One round of an evaluation for people: tables, all games, and what they looked like.

Everything is a function of the published results, so files that were lost are made again and
equal. Nothing is estimated beyond the games: no rating, no progress, and no reason for either.
"""

import csv
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median
from typing import Any

import numpy as np

from rinchess_rl.evaluation.definition import EvaluationDefinition
from rinchess_rl.evaluation.pgn import Annotated, annotate, write_pgn
from rinchess_rl.evaluation.results import CUTOFF, PairResult, PlayedGame
from rinchess_rl.evaluation.schedule import MODES, Contestant, Pairing
from rinchess_rl.evaluation.score import SIGNAL_ROUNDS, Entries, flat_signals, history, league

REPORT_FORMAT = "rinchess-evaluation-report"
REPORT_VERSION = 1
VIEWS = (*MODES, "combined")
TITLES = {
    "greedy": "Greedy from the first ply",
    "sampled": "Random openings, then greedy",
    "combined": "Combined",
}

READING = (
    "Scores are relative to these opponents. In a league they add up to a half, so a rank says "
    "nothing about progress in general.",
    "A matchup has few pairs, and one of them has no random number at all. Repeated openings are "
    "no independent games, and the drawn numbers of a matchup are the same in every round.",
    "Neither a change of ranks nor a loss against an earlier self shows progress, forgetting, or "
    "an effect of a variant.",
)


@dataclass(frozen=True, slots=True)
class Round:
    """The planned pairs of one boundary, with the results that exist."""

    completed: int
    entries: Entries
    dates: Mapping[Pairing, str] = field(default_factory=dict)
    """When each result was published, such as ``2027-01-31``."""

    def part(self, kind: str) -> dict[Pairing, PairResult | None]:
        """Return the pairs of one kind."""
        return {pairing: one for pairing, one in self.entries.items() if pairing.kind == kind}


@dataclass(frozen=True, slots=True, kw_only=True)
class ReportSource:
    """Everything that a report is made from."""

    is_official: bool
    run: str
    branch: str
    label: str
    configuration: str
    snapshot: str
    agents: tuple[str, ...]
    definition: EvaluationDefinition
    round: Round
    last_league: Round | None = None
    """The latest league before this round, if this one has none."""
    earlier: Mapping[int, Round] = field(default_factory=dict)
    """Earlier rounds with games against the same earlier selves."""
    costs: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def build_report(source: ReportSource) -> dict[str, bytes]:
    """Return all files of a report by their names. The same source gives the same bytes."""
    games = _all_games(source)
    document = _document(source, games)
    files = {
        "report.json": _json(document),
        "report.md": _markdown(source, document).encode(),
        "games.csv": _csv(source, games).encode(),
    }
    matchups: dict[str, list[_Game]] = defaultdict(list)
    for game in games:
        matchups[_matchup_name(game.pairing)].append(game)
    lines = [
        f"# Games of {_place(source)}",
        "",
        "| Matchup | File | Games | 1-0 | 0-1 | Draws | Cut off |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, group in matchups.items():
        text = "".join(write_pgn(one.game, one.annotated, _tags(source, one)) for one in group)
        files[f"pgn/{name}.pgn"] = text.encode()
        one, two = group[0].pairing.contestants
        counts = Counter(game.game.outcome for game in group)
        numbers = [len(group), *(counts[o] for o in ("1-0", "0-1", "1/2-1/2", CUTOFF))]
        lines.append(
            f"| {one.title} against {two.title} | [{name}.pgn](pgn/{name}.pgn) | "
            f"{' | '.join(map(str, numbers))} |"
        )
    files["index.md"] = "\n".join([*lines, ""]).encode()
    return files


@dataclass(frozen=True, slots=True)
class _Game:
    pairing: Pairing
    result: PairResult
    game: PlayedGame
    annotated: Annotated
    date: str

    @property
    def id(self) -> str:
        return f"{self.pairing.name}/{self.game.leg}"

    def opening(self, plies: int) -> str:
        return " ".join(self.game.moves[:plies])


def _all_games(source: ReportSource) -> list[_Game]:
    return [
        _Game(pairing, result, game, annotate(game), source.round.dates.get(pairing, "????-??-??"))
        for pairing, result in source.round.entries.items()
        if result is not None
        for game in result.games
    ]


def _place(source: ReportSource) -> str:
    what = "" if source.is_official else " (exhibition)"
    return f"{source.run} at G{source.round.completed}{what}"


def report_names(pairings: Iterable[Pairing]) -> set[str]:
    """Return the names of all files of a report, if these pairs of the round have results."""
    matchups = {f"pgn/{_matchup_name(one)}.pgn" for one in pairings}
    return {"report.json", "report.md", "games.csv", "index.md", *matchups}


def _matchup_name(pairing: Pairing) -> str:
    one, two = pairing.contestants
    other = f"G{two.completed}" if pairing.kind == "history" else two.agent
    return f"{pairing.kind}-{one.agent}-{other}"


# Data


def _document(source: ReportSource, games: Sequence[_Game]) -> dict[str, Any]:
    entries = source.round.entries
    planned, played = len(entries), sum(one is not None for one in entries.values())
    kind = "league" if source.is_official else "exhibition"
    now, last = source.round.part(kind), source.last_league
    table: dict[str, Any] | None = None
    if now:
        table = {"completed": source.round.completed, "policies": league(now, source.agents)}
    elif last is not None:
        found = league(last.part("league"), source.agents)
        table = {"completed": last.completed, "policies": found}
    own = history(entries)
    rounds = {count: history(one.entries) for count, one in sorted(source.earlier.items())}
    if own:
        rounds[source.round.completed] = own
    sides = {
        str(contestant): side
        for one in entries.values()
        if one is not None
        for contestant, side in zip(one.pairing.contestants, one.sides, strict=True)
    }
    signals = None
    cadence = source.definition.cadence
    if source.is_official and cadence.is_major(source.round.completed):
        latest = range(cadence.major, source.round.completed + 1, cadence.major)[-SIGNAL_ROUNDS:]
        signals = flat_signals(rounds, latest, source.agents)
    return {
        "format": REPORT_FORMAT,
        "version": REPORT_VERSION,
        "is_official": source.is_official,
        "run": source.run,
        "branch": source.branch,
        "label": source.label,
        "completed": source.round.completed,
        "snapshot": source.snapshot,
        "configuration": source.configuration,
        "definition": {"name": source.definition.name, **source.definition.to_record()},
        "contestants": {
            name: {
                "title": Contestant(one.agent, one.completed).title,
                "variant": one.variant,
                "updates": one.updates,
                "run": one.run,
                "export": one.export,
                "weights_sha256": one.weights_sha256,
            }
            for name, one in sorted(sides.items())
        },
        "coverage": {
            "scheduled_pairs": planned,
            "played_pairs": played,
            "missing": [pairing.name for pairing, one in entries.items() if one is None],
        },
        "league": table,
        "history": own,
        "anchors_over_time": _over_time(rounds, own),
        "flat_signals": signals,
        "games": _describe(source, games),
        "costs": dict(source.costs),
        "notes": list(source.notes),
        "how_to_read": list(READING),
    }


def _over_time(
    rounds: Mapping[int, Sequence[Mapping[str, Any]]], own: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return all scores against the anchors of this round, each with a fixed opponent."""
    found = []
    for row in own:
        key = (row["agent"], row["anchor"])
        series = [
            {
                "completed": count,
                **{view: one[view]["score"] for view in VIEWS},
                "coverage": one["combined"]["coverage"],
            }
            for count, rows in rounds.items()
            for one in rows
            if (one["agent"], one["anchor"]) == key
        ]
        found.append({"agent": key[0], "anchor": key[1], "rounds": series})
    return found


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def _rates(games: Sequence[tuple[_Game, Sequence[int]]]) -> dict[str, Any]:
    """Count checks and captures among some plies of games, and how often they were possible."""
    found: dict[str, Any] = {}
    for name, done, possible in (
        ("captures", "captures", "could_capture"),
        ("checks", "checks", "could_check"),
    ):
        count = sum(getattr(one.annotated, done)[ply] for one, plies in games for ply in plies)
        total = sum(getattr(one.annotated, possible)[ply] for one, plies in games for ply in plies)
        found[name] = {"played": count, "opportunities": total, "share": _share(count, total)}
    return found


def _describe_games(source: ReportSource, games: Sequence[_Game]) -> dict[str, Any]:
    plies = source.definition.sampled_plies
    lengths = [len(one.game.moves) for one in games]
    openings = Counter(one.opening(plies) for one in games)
    lines: dict[str, list[str]] = defaultdict(list)
    for one in games:
        lines[one.game.fingerprint].append(one.id)
    drawn = [row for one in games for row in one.game.opening if row.entropy is not None]
    counts = Counter(one.game.outcome for one in games)
    finished = len(games) - counts[CUTOFF]
    mates = sum(one.game.reason == "checkmate" for one in games)
    return {
        "games": len(games),
        "outcomes": {name: counts[name] for name in ("1-0", "0-1", "1/2-1/2", CUTOFF)},
        "white_score_of_finished_games": _share(
            2 * counts["1-0"] + counts["1/2-1/2"], 2 * finished
        ),
        "reasons": dict(sorted(Counter(one.game.reason for one in games).items())),
        "mates": {"games": mates, "share_of_games": _share(mates, len(games))},
        "plies": {
            "shortest": min(lengths, default=None),
            "median": median(lengths) if lengths else None,
            "mean": _share(sum(lengths), len(lengths)),
            "longest": max(lengths, default=None),
        },
        "openings": {
            "plies": plies,
            "different": len(openings),
            "share_of_games": _share(len(openings), len(games)),
            "most_common": [
                {"moves": moves, "games": count} for moves, count in openings.most_common(3)
            ],
        },
        "different_games": len(lines),
        "repeated_games": [ids for ids in lines.values() if len(ids) > 1],
        "drawn_plies": {
            "count": len(drawn),
            "mean_legal_moves": _share(sum(one.legal for one in drawn), len(drawn)),
            "mean_probability": _mean([one.probability for one in drawn]),
            "mean_entropy": _mean([one.entropy for one in drawn]),
            "mean_entropy_share_of_uniform": _mean(
                [
                    None
                    if one.entropy is None or one.legal < 2
                    else one.entropy / np.log(one.legal)
                    for one in drawn
                ]
            ),
        },
        **_rates([(one, range(len(one.game.moves))) for one in games]),
    }


def _mean(values: Sequence[float | None]) -> float | None:
    found = [float(one) for one in values if one is not None]
    return sum(found) / len(found) if found else None


def _describe(source: ReportSource, games: Sequence[_Game]) -> dict[str, Any]:
    """Describe the games of each part and policy, and the choices of each present agent."""
    parts = {}
    for kind in ("league", "history", "exhibition"):
        group = [one for one in games if one.pairing.kind == kind]
        if group:
            parts[kind] = {
                mode: _describe_games(source, [one for one in group if one.pairing.mode == mode])
                for mode in MODES
            }
    own: dict[str, list[tuple[_Game, Sequence[int]]]] = {name: [] for name in source.agents}
    for one in games:
        if one.pairing.kind != "history":
            for color, side in enumerate(
                (one.pairing.white(one.game.leg), one.pairing.black(one.game.leg))
            ):
                own[side.agent].append((one, range(color, len(one.game.moves), 2)))
    return {
        **parts,
        "by_agent": {
            name: {"plies": sum(len(plies) for _, plies in rows), **_rates(rows)}
            for name, rows in own.items()
            if rows
        },
    }


def _json(value: Any) -> bytes:
    text = json.dumps(value, indent=1, sort_keys=False, allow_nan=False, ensure_ascii=True)
    return text.encode() + b"\n"


def _csv(source: ReportSource, games: Sequence[_Game]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    names = ["game", "kind", "policy", "fixture", "leg", "white", "white_completed", "black"]
    names += ["black_completed", "result", "reason", "plies", "captures", "checks"]
    writer.writerow([*names, "opening", "fingerprint", "moves"])
    for one in games:
        pairing, game = one.pairing, one.game
        white, black = pairing.white(game.leg), pairing.black(game.leg)
        writer.writerow(
            [
                one.id,
                pairing.kind,
                pairing.mode,
                pairing.number,
                game.leg,
                white.agent,
                white.completed,
                black.agent,
                black.completed,
                game.outcome,
                game.reason,
                len(game.moves),
                sum(one.annotated.captures),
                sum(one.annotated.checks),
                one.opening(source.definition.sampled_plies),
                game.fingerprint,
                " ".join(game.moves),
            ]
        )
    return output.getvalue()


def _tags(source: ReportSource, one: _Game) -> dict[str, str]:
    pairing, leg = one.pairing, one.game.leg
    white, black = pairing.white(leg), pairing.black(leg)
    kind = "evaluation" if source.is_official else "exhibition"
    return {
        "Event": f"RinChess {kind} of {source.run}, {pairing.kind} at G{pairing.completed}",
        "Site": "?",
        "Date": one.date.replace("-", "."),
        "Round": f"{pairing.completed}.{pairing.number + 1}.{leg + 1}",
        "White": white.title,
        "Black": black.title,
        "Result": one.game.outcome,
        "WhiteType": "program",
        "BlackType": "program",
        "WhiteAgent": str(white),
        "BlackAgent": str(black),
        "CompletedGenerations": str(pairing.completed),
        "Fixture": pairing.name,
        "Leg": str(leg),
        "OpeningMode": pairing.mode,
        "Evaluation": source.definition.name,
        "GameId": one.id,
    }


# Text


def _number(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]], left: int = 1) -> list[str]:
    marks = ["---" if n < left else "---:" for n in range(len(headers))]
    return [
        f"| {' | '.join(headers)} |",
        f"|{'|'.join(marks)}|",
        *(f"| {' | '.join(map(str, row))} |" for row in rows),
        "",
    ]


def _wdl(one: Mapping[str, Any]) -> str:
    text = f"{one['wins']}/{one['draws']}/{one['losses']}"
    return f"{text} +{one['cutoffs']}" if one["cutoffs"] else text


def _title(agent: str, completed: int) -> str:
    return Contestant(agent, completed).title


def _league_text(found: Mapping[str, Any], agents: Sequence[str]) -> list[str]:
    completed, lines = found["completed"], []
    for view in VIEWS:
        policy = found["policies"][view]
        lines += [f"### {TITLES[view]}", ""]
        rows = [
            [
                one["rank"] or "n/a",
                _title(one["agent"], completed),
                _number(one["score"]),
                f"{one['completed_games']}/{one['scheduled_games']}",
                f"{one['wins']}/{one['draws']}/{one['losses']}",
                one["cutoffs"],
                f"{one['complete_pairs']}/{one['scheduled_pairs']}",
                one["excluded_pairs"],
                f"{one['points']:g}",
                _number(one["finished_score"]),
                _wdl(one["white"]),
                _wdl(one["black"]),
                "n/a" if one["coverage"] is None else f"{one['coverage']:.0%}",
            ]
            for one in policy["table"]
        ]
        headers = ["Rank", "Agent", "Score", "Games", "W/D/L", "Cut off", "Pairs", "Excluded"]
        headers += ["Points", "Finished only", "White", "Black", "Coverage"]
        lines += _table(headers, rows, left=2)
        lines += ["Score of the row against the column:", ""]
        cells = [
            [
                name,
                *(
                    ""
                    if (one := policy["matrix"][name][other]) is None
                    else _number(one["score"], 2)
                    for other in agents
                ),
            ]
            for name in agents
        ]
        lines += _table(["", *agents], cells)
    return lines


def _history_text(rows: Sequence[Mapping[str, Any]], completed: int) -> list[str]:
    cells = [
        [
            _title(one["agent"], completed),
            f"G{one['anchor']}{' (untrained)' if one['is_initial'] else ''}",
            _number(one["greedy"]["score"]),
            _number(one["sampled"]["score"]),
            _number(one["combined"]["score"]),
            _wdl(one["combined"]),
            f"{one['combined']['complete_pairs']}/{one['combined']['scheduled_pairs']}",
            _wdl(one["combined"]["white"]),
            _wdl(one["combined"]["black"]),
        ]
        for one in rows
    ]
    headers = ["Agent", "Earlier self", "Greedy", "Random openings", "Combined", "W/D/L", "Pairs"]
    return _table([*headers, "White", "Black"], cells, left=2)


def _series(rounds: Sequence[Mapping[str, Any]], view: str) -> str:
    return ", ".join(f"G{one['completed']}: {_number(one[view], 2)}" for one in rounds)


def _markdown(source: ReportSource, document: Mapping[str, Any]) -> str:
    completed, coverage = source.round.completed, document["coverage"]
    definition = source.definition
    lines = [f"# Evaluation of {_place(source)}", ""]
    if not source.is_official:
        lines += ["**An exhibition. It belongs to no round, no standings, and no training.**", ""]
    lines += [
        f"- Run `{source.run}` ({source.label}), branch `{source.branch}`, "
        f"snapshot `{source.snapshot}`",
        f"- Protocol `{definition.name}`: {definition.greedy} greedy and {definition.sampled} "
        f"sampled pairs of games for each matchup, {definition.sampled_plies} drawn plies with "
        f"T = {definition.temperature:g}, at most {definition.rules.max_plies} plies, "
        f"on `{definition.device}`",
        f"- Played: {coverage['played_pairs']} of {coverage['scheduled_pairs']} pairs of games",
        "- All games: [index.md](index.md), [games.csv](games.csv). All numbers: "
        "[report.json](report.json)",
        "",
    ]
    if coverage["missing"]:
        lines += [f"**INCOMPLETE: {len(coverage['missing'])} pairs have no known result.**", ""]
    lines += [f"**Note:** {text}\n" for text in source.notes]
    lines += [
        "A score only uses pairs in which both games were finished. W/D/L contains every finished "
        "game, and `+n` the games that were cut off, which nobody has won.",
        "",
    ]
    table = document["league"]
    if table is not None:
        title = "League" if source.is_official else "Exhibition"
        is_old = table["completed"] != completed
        lines += [f"## {title} at G{table['completed']}", ""]
        if is_old:
            lines += [
                f"There was no league at G{completed}. This is the table of G{table['completed']}.",
                "",
            ]
        lines += _league_text(table, source.agents)
    elif source.is_official:
        lines += ["## League", "", "This branch has no league until now.", ""]
    if document["history"]:
        lines += [f"## Against earlier selves at G{completed}", ""]
        lines += ["Scores of the present agent. They are never added up over opponents.", ""]
        lines += _history_text(document["history"], completed)
        rows = [
            [one["agent"], f"G{one['anchor']}", *(_series(one["rounds"], view) for view in VIEWS)]
            for one in document["anchors_over_time"]
            if len(one["rounds"]) > 1
        ]
        if rows:
            lines += ["The same earlier self in several rounds:", ""]
            lines += _table(["Agent", "Earlier self", *(TITLES[v] for v in VIEWS)], rows, left=5)
    if document["flat_signals"] is not None:
        lines += ["## Scores against G0: a hint, no decision", ""]
        rows = [
            [
                one["agent"],
                " and ".join(filter(None, (one["state"], one["level"]))),
                _number(one["span"], 2),
                *(_series(one["series"], view) for view in VIEWS),
            ]
            for one in document["flat_signals"]
        ]
        lines += _table(["Agent", "Signal", "Span", *(TITLES[v] for v in VIEWS)], rows, left=6)
        lines += [
            "Flat means that three scores lie within 0.05. That cannot show that nothing changes, "
            "and nothing stops because of it.",
            "",
        ]
    lines += _games_text(document["games"])
    if source.costs:
        lines += ["## Costs", ""]
        lines += [f"- {name}: {value}" for name, value in source.costs.items()] + [""]
    lines += ["## How to read this", "", *(f"- {text}" for text in READING), ""]
    return "\n".join(lines)


def _games_text(found: Mapping[str, Any]) -> list[str]:
    lines, rows = ["## The games", ""], []
    for kind in ("league", "history", "exhibition"):
        for mode, one in found.get(kind, {}).items():
            if not one["games"]:
                continue
            drawn = one["drawn_plies"]
            rows.append(
                [
                    kind,
                    mode,
                    one["games"],
                    f"{one['plies']['shortest']}/{one['plies']['median']:g}/"
                    f"{one['plies']['longest']}",
                    f"{one['mates']['share_of_games']:.0%}",
                    one["outcomes"][CUTOFF],
                    _number(one["white_score_of_finished_games"]),
                    f"{one['openings']['different']}/{one['games']}",
                    f"{one['different_games']}/{one['games']}",
                    *(
                        f"{one[name]['played']}/{one[name]['opportunities']}"
                        for name in ("captures", "checks")
                    ),
                    _number(drawn["mean_entropy_share_of_uniform"], 2),
                ]
            )
    headers = ["Part", "Policy", "Games", "Plies min/median/max", "Mates", "Cut off"]
    headers += ["White's score", "Different openings", "Different games", "Captures", "Checks"]
    lines += _table([*headers, "Entropy of drawn plies"], rows, left=2)
    lines += [
        "Captures and checks are counted among the plies at which at least one legal move would "
        "have been one. The entropy is a share of that of a uniform choice.",
        "",
    ]
    if found["by_agent"]:
        cells = [
            [
                name,
                one["plies"],
                *(
                    f"{one[kind]['played']}/{one[kind]['opportunities']}"
                    f" ({_number(one[kind]['share'], 2)})"
                    for kind in ("captures", "checks")
                ),
            ]
            for name, one in found["by_agent"].items()
        ]
        lines += ["Choices of each agent against the others:", ""]
        lines += _table(["Agent", "Plies", "Captures", "Checks"], cells)
    return lines
