"""Put reports of different devices next to each other, such as an Apple M5 and an NVIDIA L4.

    python benchmarks/device_compare.py m5.json l4.json a100.json --markdown updates.md
    python benchmarks/device_compare.py --describe-states m5-states.json

The first report is the reference. Reports of ``update_bench.py`` are about **isolated updates**,
and those of ``generation_bench.py`` about **whole generations** with games and writing. These are
different questions, so one comparison never has both.

``update_bench.py --compare`` judges two revisions on one machine and refuses everything else. This
program is for the opposite: the machines may differ, and the work and the code may not. It refuses
reports about other work, from other learners, with fewer bits, or whose checks failed, and lists
every other difference. **It does not say what is faster.** The rounds of a report show how much
one session varies. Nothing here knows how much other machines of the same model do.

A learner starts with random numbers that processors round differently in the last bit, so its
hash can differ although nothing else does. Then sketches are compared, see ``state_sketch``. A
report that is older than sketches needs ``--states``, with a file that ``--describe-states`` wrote
on the machine of that report. It belongs to the report if the hashes are equal.
"""

import argparse
import json
import statistics
import subprocess
from collections.abc import Callable, Mapping, Sequence
from itertools import chain
from pathlib import Path
from typing import Any

import generation_bench
import numpy as np
import update_bench
from bench import table
from update_fixtures import NETWORKS, sketch_difference, start_state, state_digest, state_sketch

FORMAT, VERSION = "rinchess-device-comparison", 1
STATES = "rinchess-start-states"
STATE_LIMIT = 2e-6
"""The largest difference of two learners that is called rounding, relative to each part.

One unit in the last place of every number is 1.1e-7. A change of 0.1% of the smallest embedding
of the network is 3e-6. Both are in the tests."""
REPOSITORY = Path(__file__).parent.parent.parent
UPDATE_CODE = (
    "training/python/rinchess_rl/learning",
    "training/python/rinchess_rl/model",
    "training/python/rinchess_rl/tensors.py",
    "training/benchmarks/update_variants.py",
)
"""What computes an isolated update."""
GENERATION_CODE = (
    "training/python/rinchess_rl/learning",
    "training/python/rinchess_rl/model",
    "training/python/rinchess_rl/population",
    "training/python/rinchess_rl/replay",
    "training/python/rinchess_rl/env.py",
    "training/python/rinchess_rl/tensors.py",
    "training/benchmarks/generation_bench.py",
    "crates",
)
"""What computes a generation."""
NOT_HARDWARE = ("revision", "is_dirty")

type Differ = Callable[[str, str, Sequence[str]], list[str] | None]
"""Returns the files that differ between two revisions, or ``None`` if nobody knows."""


class IncomparableError(ValueError):
    """Reports are not about the same work, or a result is not valid."""


def value(report: Mapping[str, Any], path: str) -> Any:
    """Return what a report has at a path such as ``host.torch``, or ``None``."""
    found: Any = report
    for part in path.split("."):
        found = found.get(part) if isinstance(found, Mapping) else None
    return found


def name_of(report: Mapping[str, Any]) -> str:
    """Return how a report is called: its label, its GPU, or its processor with the device."""
    host = report.get("host") or {}
    usual = host.get("gpu") or f"{host.get('processor')} ({host.get('device')})"
    return str(report.get("label") or usual)


def changed_files(one: str, two: str, places: Sequence[str]) -> list[str] | None:
    """Ask git which files differ between two revisions."""
    command = ["git", "-C", str(REPOSITORY), "diff", "--name-only", one, two, "--", *places]
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.splitlines()


# Whether a report is valid


def problems_of_host(report: Mapping[str, Any]) -> list[str]:
    """Return why no number of a report can be used."""
    host = report.get("host")
    if not isinstance(host, Mapping):
        return ["it has no description of its machine"]
    wrong = []
    if host.get("has_bias_defect") is not False:
        wrong.append("its device has the known defect of nn.Linear")
    if host.get("is_release_build") is not True:
        wrong.append("it was made with a debug build")
    if host.get("device") == "cuda":
        expected = {
            "default_dtype": "torch.float32",
            "matmul_precision": "highest",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "autocast": False,
        }
        found = {name: host.get(name) for name in expected}
        if found != expected:
            wrong.append(f"it does not show that the GPU computed with FP32: {found}")
    return wrong


def problems_of_updates(report: Mapping[str, Any]) -> list[str]:
    """Return why the complete updates of a report cannot be used."""
    wrong = []
    if report.get("is_complete") is not True:
        wrong.append("the benchmark did not end")
    check = value(report, "checks.baseline.status")
    if check != "passed":
        wrong.append(f"the check of its updates against 64 bits: {check or 'not run'}")
    suite, variant = "suites.updates", "suites.updates.variants.baseline"
    for path in (suite, variant):
        if (status := value(report, f"{path}.status")) != "measured":
            wrong.append(f"{path.rpartition('.')[2]} of its updates: {status or 'not run'}")
    if not wrong:
        starts = value(report, f"{variant}.start_digests")
        if starts != [value(report, "fixture.state_digest")]:
            wrong.append("its updates did not start from its fixture")
    return wrong


def problems_of_generation(report: Mapping[str, Any]) -> list[str]:
    """Return why a generation cannot be used."""
    if report.get("status") != "measured":
        return [f"the benchmark failed: {report.get('reason')}"]
    if value(report, "checks.stored_run") != "verified":
        return ["its stored run was not verified"]
    return []


# Whether the work is the same


UPDATE_WORK = (
    "mode",
    "network",
    "fixture.seed",
    "fixture.batches",
    "fixture.rows",
    "fixture.digest",
)
GENERATION_WORK = (
    "mode",
    "work.configuration",
    "work.seed",
    "work.replay_ratio",
    "work.games",
    "work.plies",
    "work.updates_per_agent",
    "work.games_digest",
)


def compare_states(
    reference: Mapping[str, Any],
    other: Mapping[str, Any],
    place: str,
    states: Mapping[str, Mapping[str, list[float]]],
) -> str:
    """Return how equal two initial states are. Raises ``IncomparableError`` if they are not."""
    hashes = [value(one, f"{place}.state_digest") for one in (reference, other)]
    if None in hashes:
        raise IncomparableError("a report does not say from which learner it started")
    if hashes[0] == hashes[1]:
        return "equal in every bit"
    sketches = []
    for report, digest in zip((reference, other), hashes, strict=True):
        sketch = value(report, f"{place}.state_sketch") or states.get(digest)
        if sketch is None:
            raise IncomparableError(
                f"the learners of {name_of(reference)} and {name_of(other)} have different hashes, "
                f"and that of {name_of(report)} has no sketch, so nobody can say whether only "
                "rounding differs. Run --describe-states on the machine of that report, and use "
                "the file with --states"
            )
        sketches.append(sketch)
    difference = sketch_difference(*sketches)
    if not difference <= STATE_LIMIT:
        raise IncomparableError(
            f"the learners of {name_of(reference)} and {name_of(other)} differ by {difference:.1e} "
            f"of their size, which is more than rounding ({STATE_LIMIT:.0e})"
        )
    return f"equal within rounding: {difference:.1e} of their size"


def compare_code(
    reference: Mapping[str, Any], other: Mapping[str, Any], places: Sequence[str], differ: Differ
) -> list[str]:
    """Return what is not known about the code. Raises ``IncomparableError`` if it differs."""
    notes = [
        f"{name_of(one)} was measured with uncommitted changes, so its code is unknown"
        for one in (reference, other)
        if value(one, "host.is_dirty") is not False
    ]
    one, two = (value(report, "host.revision") for report in (reference, other))
    if one == two and one is not None:
        return notes
    files = differ(str(one), str(two), places) if one and two else None
    if files is None:
        return [*notes, f"nobody knows whether the measured code of {one} and {two} is the same"]
    if files:
        raise IncomparableError(
            f"the measured code differs between {one} and {two}: {', '.join(files[:5])}. Measure "
            "both devices with one revision"
        )
    return [*notes, f"the revisions {one} and {two} differ, but not in the measured code"]


def release(version: Any) -> str:
    """Return a version of PyTorch without the name of its build."""
    return str(version).partition("+")[0]


# The numbers


def middle(numbers: Sequence[float]) -> dict[str, float]:
    """Return the median and the quartiles."""
    low, median, high = statistics.quantiles(numbers, n=4, method="inclusive")
    return {"low": low, "median": median, "high": high}


def numbers_of_updates(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return the times of the code of the learner."""
    suite = report["suites"]["updates"]
    variant = suite["variants"]["baseline"]
    alone = list(chain.from_iterable(variant["latency_ms"]))
    in_a_row = middle([1e3 / one for one in variant["throughput_per_s"]])
    return {
        "in_a_row_ms": in_a_row,
        "alone_ms": {
            "median": statistics.median(alone),
            "p95": float(np.quantile(alone, 0.95)),
            "count": len(alone),
        },
        "updates_per_second": 1e3 / in_a_row["median"],
        "rounds": len(variant["throughput_per_s"]),
        "noise_within_the_report": suite["noise"],
    }


def numbers_of_generation(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return the times of the fixed generation, and what is projected from them."""
    fixed = report["fixed_generation"]
    return {
        "seconds": fixed["seconds"],
        "update": fixed["update"],
        "plies_per_second": fixed["plies_per_second"],
        "games_per_second": fixed["games_per_second"],
        "same_games_all_updates_minutes": report["same_games_all_updates"]["minutes"],
        "typical_generation_minutes": report["typical_generation"]["minutes"],
        "device_peak_allocated": fixed["device_peak_allocated"],
        "process_peak_resident": report["process_peak_resident"],
    }


def ratio(one: Mapping[str, float], two: Mapping[str, float]) -> dict[str, float]:
    """Divide medians, and the quartiles that are farthest from and closest to each other."""
    return {
        "median": two["median"] / one["median"],
        "low": two["low"] / one["high"],
        "high": two["high"] / one["low"],
    }


def ratios(kind: str, one: Mapping[str, Any], two: Mapping[str, Any]) -> dict[str, Any]:
    """Return times relative to those of the reference."""
    if kind == update_bench.FORMAT:
        return {
            "in_a_row": ratio(one["in_a_row_ms"], two["in_a_row_ms"]),
            "alone": two["alone_ms"]["median"] / one["alone_ms"]["median"],
        }
    found = {
        part: two["seconds"][part] / one["seconds"][part]
        for part in ("all", "collection", "replay", "learning")
    }
    found["update_median"] = two["update"]["median_ms"] / one["update"]["median_ms"]
    for name in ("same_games_all_updates_minutes", "typical_generation_minutes"):
        found[name.removesuffix("_minutes")] = two[name] / one[name]
    return found


LIMITS = {
    update_bench.FORMAT: (
        "These are isolated updates without games, replay, or writing. They do not say how long a "
        "generation takes.",
        "The ranges are those of the rounds of one session on one machine. They say nothing about "
        "other machines of the same model or other sessions.",
    ),
    generation_bench.FORMAT: (
        "Every report is one generation, so there is no spread, and a small difference means "
        "nothing.",
        "A generation also depends on the processor and the disk next to the GPU, which differ "
        "between runtimes with the same GPU.",
        "The games are those of agents that choose uniformly. Later games have other lengths.",
    ),
}


def compare(
    reports: Sequence[Mapping[str, Any]],
    states: Mapping[str, Mapping[str, list[float]]] | None = None,
    differ: Differ = changed_files,
) -> dict[str, Any]:
    """Compare reports with the first one. Raises ``IncomparableError``."""
    if len(reports) < 2:
        raise IncomparableError("a comparison needs at least two reports")
    kinds = {report.get("format") for report in reports}
    kind = str(reports[0].get("format"))
    if len(kinds) > 1:
        raise IncomparableError(
            "isolated updates and whole generations are different measurements: compare the "
            f"reports of each program apart, not {sorted(map(str, kinds))} together"
        )
    versions = {
        update_bench.FORMAT: update_bench.VERSION,
        generation_bench.FORMAT: generation_bench.VERSION,
    }
    if kind not in versions:
        raise IncomparableError(f"{kind!r} is no report of a benchmark that this program knows")
    is_update = kind == update_bench.FORMAT
    invalid = []
    for report in reports:
        if report.get("version") != versions[kind]:
            invalid.append(f"{name_of(report)}: its version is {report.get('version')}")
            continue
        check = problems_of_updates if is_update else problems_of_generation
        problems = check(report)
        # A failed report can lack everything else.
        problems = problems or problems_of_host(report)
        invalid += [f"{name_of(report)}: {one}" for one in problems]
    if invalid:
        raise IncomparableError(f"these results are not valid: {'; '.join(invalid)}")

    first = reports[0]
    paths = UPDATE_WORK if is_update else GENERATION_WORK
    place, code = ("fixture", UPDATE_CODE) if is_update else ("work", GENERATION_CODE)
    notes, equality = [], {}
    for number, other in enumerate(reports[1:], start=1):
        wrong = [
            f"{path}: {value(first, path)!r} and {value(other, path)!r}"
            for path in paths
            if value(first, path) is None or value(first, path) != value(other, path)
        ]
        kinds_of_torch = [release(value(one, "host.torch")) for one in (first, other)]
        if kinds_of_torch[0] != kinds_of_torch[1]:
            wrong.append(f"host.torch: {kinds_of_torch[0]} and {kinds_of_torch[1]}")
        if is_update:
            counts = [_counts(one) for one in (first, other)]
            if counts[0] != counts[1]:
                wrong.append(f"numbers of measured updates: {counts[0]} and {counts[1]}")
        else:
            # Reports from before there was a choice do not say it.
            learners = [one.get("learners", 1) for one in (first, other)]
            if learners[0] != learners[1]:
                wrong.append(f"agents that learn at the same time: {learners[0]} and {learners[1]}")
        if wrong:
            raise IncomparableError(
                f"{name_of(first)} and {name_of(other)} did other work: {'; '.join(wrong)}"
            )
        equality[str(number)] = compare_states(first, other, place, states or {})
        notes += compare_code(first, other, code, differ)

    collect = numbers_of_updates if is_update else numbers_of_generation
    numbers = [collect(one) for one in reports]
    hosts = [dict(one["host"]) for one in reports]
    fields = dict.fromkeys(chain.from_iterable(hosts))
    return {
        "format": FORMAT,
        "version": VERSION,
        "kind": kind,
        "names": [name_of(one) for one in reports],
        "work": {path: value(first, path) for path in paths},
        "initial_states": equality,
        "revisions": [value(one, "host.revision") for one in reports],
        "different": {
            name: [host.get(name) for host in hosts]
            for name in fields
            if name not in NOT_HARDWARE
            and any(host.get(name) != hosts[0].get(name) for host in hosts)
        },
        "numbers": numbers,
        "ratios": [ratios(kind, numbers[0], one) for one in numbers],
        "notes": list(dict.fromkeys(notes)),
        "limits": list(LIMITS[kind]),
        "unsuitable": {
            str(number): reasons
            for number, one in enumerate(reports)
            if (reasons := value(one, "suitability.reasons"))
        },
        "verdict": None,
    }


def _counts(report: Mapping[str, Any]) -> list[int]:
    variant = report["suites"]["updates"]["variants"]["baseline"]
    return [len(times) for times in variant["latency_ms"]]


# Showing it


def markdown(found: Mapping[str, Any]) -> str:
    """Return a comparison for people."""
    names, numbers, relative = found["names"], found["numbers"], found["ratios"]
    work = found["work"]
    if found["kind"] == update_bench.FORMAT:
        lines = [
            f"# Isolated updates, network `{work['network']}`",
            "",
            "| machine | in a row, ms | quartiles | relative | range | alone, ms | 95% below, ms |"
            " noise |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, one, two in zip(names, numbers, relative, strict=True):
            row, share, alone = one["in_a_row_ms"], two["in_a_row"], one["alone_ms"]
            lines.append(
                f"| {name} | {row['median']:,.1f} | {row['low']:,.1f} to {row['high']:,.1f} "
                f"| {share['median']:.3f} | {share['low']:.3f} to {share['high']:.3f} "
                f"| {alone['median']:,.1f} | {alone['p95']:,.1f} "
                f"| {one['noise_within_the_report']:.1%} |"
            )
    else:
        lines = [
            "# Whole generations with fixed work",
            "",
            f"{work['work.games']} games with {work['work.plies']:,} plies and "
            f"{work['work.updates_per_agent']} updates of each agent, `{work['mode']}`",
            "",
            "| machine | all, s | relative | games, s | replay, s | learning, s | update, ms |"
            " 95% below, ms | plies/s | usual generation, min |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, one, two in zip(names, numbers, relative, strict=True):
            seconds, update = one["seconds"], one["update"]
            lines.append(
                f"| {name} | {seconds['all']:,.0f} | {two['all']:.3f} "
                f"| {seconds['collection']:,.0f} | {seconds['replay']:,.0f} "
                f"| {seconds['learning']:,.0f} "
                f"| {update['median_ms']:.1f} | {update['p95_ms']:.1f} "
                f"| {one['plies_per_second']:,.0f} | {one['typical_generation_minutes']:.2f} |"
            )
        lines += ["", "The usual generation is a projection, see `generation_bench.py`."]
    lines += [
        "",
        "Smaller than 1 took less time than the first machine. There is no verdict on purpose:",
        "",
        *(f"- {one}" for one in found["limits"]),
        "",
        "## What differs",
        "",
        f"| | {' | '.join(names)} |",
        f"|---|{'---|' * len(names)}",
        *(
            f"| {field.replace('_', ' ')} | {' | '.join(_text(one) for one in values)} |"
            for field, values in found["different"].items()
        ),
        "",
        "## What was verified",
        "",
        "- the same work, by its hash",
        *(
            f"- the learners of {names[0]} and {names[int(number)]} at the start: {text}"
            for number, text in found["initial_states"].items()
        ),
        "- all of them passed their own checks and computed with FP32",
    ]
    if found["notes"]:
        lines += ["", "## Notes", "", *(f"- {one}" for one in found["notes"])]
    if found["unsuitable"]:
        lines += ["", "**Not suitable for decisions:**", ""]
        lines += [f"- {names[int(n)]}: {'; '.join(one)}" for n, one in found["unsuitable"].items()]
    return "\n".join([*lines, ""])


def _text(found: Any) -> str:
    return "-" if found is None else str(found).replace("|", "/")


def describe_states(path: Path) -> None:
    """Write the sketches of the learners that ``update_bench.py`` starts from here."""
    found, rows = {}, []
    for network in NETWORKS:
        state = start_state(network)
        found[state_digest(state)] = state_sketch(state)
        rows.append([network, state_digest(state)[:16]])
    path.write_text(json.dumps({"format": STATES, "version": 1, "states": found}) + "\n")
    table("Learners at the start on this machine", ["network", "hash"], rows)


def read_states(paths: Sequence[Path]) -> dict[str, Any]:
    """Read files of ``describe_states``."""
    states: dict[str, Any] = {}
    for path in paths:
        found = json.loads(path.read_text())
        if (found.get("format"), found.get("version")) != (STATES, 1):
            raise IncomparableError(f"{path} was not written by --describe-states")
        states |= found["states"]
    return states


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("reports", type=Path, nargs="*", help="the reference, then all others")
    parser.add_argument("--states", type=Path, nargs="+", default=[], help="for older reports")
    parser.add_argument("--describe-states", type=Path, metavar="FILE", help="only write this file")
    parser.add_argument("--json", type=Path, help="also write the comparison to this file")
    parser.add_argument("--markdown", type=Path, help="also write it for people to this file")
    options = parser.parse_args()
    if options.describe_states:
        if options.reports:
            parser.error("--describe-states needs no reports")
        describe_states(options.describe_states)
        return
    if len(options.reports) < 2:
        parser.error("a comparison needs at least two reports")
    try:
        reports = [json.loads(path.read_text()) for path in options.reports]
        found = compare(reports, read_states(options.states))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    text = markdown(found)
    print(text)
    update_bench.write(found, options.json)
    if options.markdown:
        options.markdown.write_text(text)


if __name__ == "__main__":
    main()
