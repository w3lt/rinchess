"""Compare two reports of ``update_bench.py`` from one machine, usually of two revisions."""

import statistics
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from bench import table
from bench_report import IncomparableError, value

type Verdict = Literal["faster", "slower", "inconclusive"]


CONDITIONS = (
    "format",
    "version",
    "mode",
    "network",
    "host.processor",
    "host.system",
    "host.python",
    "host.device",
    "host.torch",
    "host.threads",
    "host.is_release_build",
    "host.gpu",
    "host.gpu_driver",
    "host.cpu",
)
"""What must be equal in two reports. The last three only exist with an NVIDIA GPU."""


SAME_WORK = (
    "fixture.seed",
    "fixture.batches",
    "fixture.rows",
    "fixture.digest",
    "fixture.state_digest",
)
"""What must be equal too, unless there is a reason that the reader of the result can judge."""


def compare(
    base: Mapping[str, Any], new: Mapping[str, Any], justification: str | None = None
) -> dict[str, Any]:
    """Compare the code of the learner in two reports, usually of two revisions.

    Raises ``IncomparableError`` if they differ in anything but the revision and the label.
    ``device_compare.py`` puts reports of different devices next to each other.
    """

    def different(paths: Sequence[str]) -> list[str]:
        return [path for path in paths if value(base, path) != value(new, path)]

    justified = different(SAME_WORK)
    if wrong := different(CONDITIONS) + ([] if justification else justified):
        texts = [f"{path}: {value(base, path)!r} and {value(new, path)!r}" for path in wrong]
        raise IncomparableError(f"these reports cannot be compared: {'; '.join(texts)}")
    own = []
    for report in (base, new):
        suite = report["suites"]["updates"]
        if suite["status"] != "measured":
            raise IncomparableError(f"complete updates are {suite['status']} in a report")
        own.append(suite["variants"]["baseline"])

    together = [[1e3 / one for one in variant["throughput_per_s"]] for variant in own]
    alone = [[statistics.median(times) for times in variant["latency_ms"]] for variant in own]
    before, after = (statistics.median(times) for times in together)
    noise = max(report["suites"]["updates"]["noise"] for report in (base, new))
    reasons = sorted({one for report in (base, new) for one in report["suitability"]["reasons"]})
    # These are no pairs of rounds, so the quartiles of both must not overlap either.
    quartiles = [statistics.quantiles(times, n=4, method="inclusive") for times in together]
    verdict: Verdict = "inconclusive"
    if after / before < 1 - noise and quartiles[1][2] < quartiles[0][0]:
        verdict = "faster"
    elif after / before > 1 + noise and quartiles[1][0] > quartiles[0][2]:
        verdict = "slower"
    return {
        "revisions": [value(report, "host.revision") for report in (base, new)],
        "labels": [report["label"] for report in (base, new)],
        "are_dirty": [value(report, "host.is_dirty") for report in (base, new)],
        "ms_in_a_row": [before, after],
        "saved_ms": before - after,
        "throughput_ratio": after / before,
        "latency_ratio": statistics.median(alone[1]) / statistics.median(alone[0]),
        "noise": noise,
        "justification": justification if justified else None,
        "justified": justified,
        "reasons": reasons,
        "verdict": None if reasons else verdict,
    }


def show_comparison(found: Mapping[str, Any]) -> None:
    """Print the result of ``compare``."""
    before, after = found["ms_in_a_row"]
    names = ("before", "after")
    about = zip(names, found["labels"], found["revisions"], found["are_dirty"], strict=True)
    table(
        "Reports",
        ["report", "label", "revision", "uncommitted changes"],
        [
            [name, label or "-", str(revision), "yes" if dirty else "no"]
            for name, label, revision, dirty in about
        ],
    )
    cells = [
        f"{before:,.1f}",
        f"{after:,.1f}",
        f"{found['throughput_ratio']:.3f}",
        f"{found['latency_ratio']:.3f}",
        f"{found['noise']:.1%}",
        found["verdict"] or "none",
    ]
    header = ["before, ms", "after, ms", "ratio in a row", "ratio alone", "noise", "verdict"]
    table("Complete updates by the code of the learner", header, [cells])
    print(
        "\nThe noise is that within a report. Compare two reports of the same revision as well: "
        "a change must be larger than that difference too."
    )
    if any(found["are_dirty"]):
        print("\nWith uncommitted changes, a revision does not say which code was measured.")
    if found["justified"]:
        print(f"\nOther work ({', '.join(found['justified'])}): {found['justification']}")
    if found["reasons"]:
        print(f"\nNot suitable for decisions: {'; '.join(found['reasons'])}.")
