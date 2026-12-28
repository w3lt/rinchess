r"""Go on with a run that an earlier revision has written, and compare it with that revision.

This is no test of the suite, because it needs the earlier source. From ``training/``:

    git worktree add --detach /tmp/rinchess-old 82f8a5d
    cp python/rinchess_rl/_native*.so /tmp/rinchess-old/training/python/rinchess_rl/
    uv run --locked python tests/legacy_compat.py /tmp/rinchess-old/training

The copied extension is right only as long as no Rust source differs between the revisions, which
is checked. If one does, build or copy the extension of the old revision instead and add
``--own-extension``. All processes use the strict profile on the CPU.

1. The old source creates runs of four agents and completes two generations.
2. The old source completes the third one in a copy, which is the control.
3. This source resumes the original, completes the third one, and must equal the control in every
   file of the snapshot apart from times, revisions, and names of files.
4. The old source resumes what this source wrote, and both complete a fourth one.
5. The old source must refuse what it does not know because of its version: a run of eight
   instances, or, if it knows those, a run with an evaluation. Then 1 to 4 are also done with eight.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent.parent

WORK = """
import json, sys
from pathlib import Path
from rinchess_rl.checkpoint import ManagedRun, use_strict_profile
from rinchess_rl.model import preset
from rinchess_rl.population import smoke_config
from fractions import Fraction
from rinchess_rl.replay import GameRules, ReplayConfig, Source, StartConfig
use_strict_profile()
action, place, count, kind = sys.argv[1:]
import random, numpy, torch
random.seed(1); numpy.random.seed(2); torch.manual_seed(3)
if action == "create":
    more = {}
    if kind in ("eight", "evaluated"):
        from rinchess_rl.population import smoke8_config
        config = smoke8_config()
        if kind == "evaluated":
            from rinchess_rl.evaluation import RunEvaluation, smoke_evaluation
            more["evaluation"] = RunEvaluation(smoke_evaluation())
    elif kind == "smoke":
        config = smoke_config()
    else:
        config = smoke_config(
            model=preset("tiny", blocks=1),
            rules=GameRules(draw_policy="auto", max_plies=12, perspective="actor", history=8),
            replay=ReplayConfig(
                recent_capacity=700, historical_capacity=60, recent_probability=0.6, alpha=0.5
            ),
            starts=StartConfig(), warmup=600, replay_ratio=Fraction(1, 70),
        )
    run = ManagedRun.create(
        Path(place), config, workers=1, is_strict=True, reserve=0, **more
    )
else:
    run = ManagedRun.resume(Path(place), workers=1, reserve=0)
with run:
    for _ in range(int(count)):
        run.run_generation()
    print(json.dumps({"updates": run.boundary.updates, "carry": run.boundary.carry}))
"""
"""``quotas`` has the real starts of four agents, full tiers, and a carry."""


def work(source: Path, action: str, place: Path, count: int, kind: str = "") -> tuple[int, str]:
    """Run a process with the package of one revision."""
    environment = {**os.environ, "PYTHONPATH": str(source / "python")}
    command = [sys.executable, "-c", WORK, action, str(place), str(count), kind]
    done = subprocess.run(command, capture_output=True, text=True, env=environment, check=False)
    return done.returncode, done.stdout + done.stderr


def require(found: tuple[int, str]) -> str:
    """Return the output, or end the program if a process has failed."""
    if found[0]:
        raise SystemExit(f"WRONG: {found[1]}")
    return found[1].strip()


def content(place: Path) -> dict[str, Any]:
    """Return the last snapshot by files, without times, revisions, and memory of the process."""
    head = json.loads((place / "HEAD").read_bytes())["id"]
    commit = json.loads((place / "commits" / f"{head}.json").read_bytes())
    found: dict[str, Any] = {"commit": [commit[n] for n in ("completed", "run", "version")]}
    for path in sorted((place / "snapshots" / commit["snapshot"]["id"]).iterdir()):
        data = path.read_bytes()
        if path.name == "boundary.json":
            document = json.loads(data)
            for name in ("revision", "is_dirty"):
                del document["environment"][name]
            report = json.loads(document["boundary"]["report"]["document"])
            for name in ("seconds", "plies_per_second_of_collection", "memory"):
                del report[name]
            for agent in report["agents"].values():
                agent.pop("seconds", None)  # Only a tournament has them.
            document["boundary"]["report"]["document"] = report
            found[path.name] = document
        elif not path.name.startswith("manifest"):
            found[path.name] = data
    found["run.json"] = {
        name: value
        for name, value in json.loads((place / "run.json").read_bytes()).items()
        if name != "branch"
    }
    return found


def compare(one: Path, two: Path, label: str) -> None:
    """End the program unless both runs have equal files."""
    first, second = content(one), content(two)
    wrong = [n for n in first.keys() | second.keys() if first.get(n) != second.get(n)]
    if wrong:
        raise SystemExit(f"WRONG: {label}: {wrong}")
    size = sum(len(one) for one in first.values() if isinstance(one, bytes))
    print(f"{label}: {len(first)} parts with {size:,} bytes are equal")


def check(old: Path, place: Path, kind: str) -> None:
    """Compare both revisions for one configuration."""
    place.mkdir()
    a, control = place / "a", place / "control"
    require(work(old, "create", a, 2, kind))
    fresh = place / "fresh"
    require(work(HERE, "create", fresh, 2, kind))
    compare(fresh, a, f"{kind}: two generations of a new run")
    shutil.rmtree(fresh)
    shutil.copytree(a, control)
    counts = require(work(old, "resume", control, 1))
    if require(work(HERE, "resume", a, 1)) != counts:
        raise SystemExit("WRONG: other updates")
    compare(a, control, f"{kind}: an old run with a third generation, {counts}")
    require(work(old, "resume", a, 1))
    require(work(HERE, "resume", control, 1))
    compare(a, control, f"{kind}: a fourth one, each by the other revision")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("old", type=Path, help="the directory training/ of the earlier revision")
    parser.add_argument("--own-extension", action="store_true", help="the old one has its own")
    options = parser.parse_args()
    old = options.old.resolve()
    revision = ["git", "-C", str(old), "rev-parse", "HEAD"]
    name = subprocess.run(revision, capture_output=True, text=True, check=True).stdout.strip()
    command = ["git", "-C", str(HERE.parent), "diff", "--quiet", name, "--", "crates", "Cargo.lock"]
    if not options.own_extension and subprocess.run(command, check=False).returncode:
        raise SystemExit("the Rust sources differ, so the old revision needs its own extension")
    print(f"the earlier revision is {name}")
    with tempfile.TemporaryDirectory(prefix="rinchess-compat-") as directory:
        place = Path(directory)
        knows_eight = (
            "smoke8_config" in (old / "python/rinchess_rl/population/config.py").read_text()
        )
        kinds = ["smoke", "quotas", *(["eight"] if knows_eight else [])]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda kind: check(old, place / kind, kind), kinds))
        unknown = "evaluated" if knows_eight else "eight"
        expected = (
            "['evaluation']" if knows_eight else "version is 2, and this version only reads 1"
        )
        require(work(HERE, "create", place / "unknown", 0, unknown))
        code, text = work(old, "resume", place / "unknown", 0)
        message = text.strip().splitlines()[-1]
        if not code or "StateError" not in message or expected not in message:
            raise SystemExit(f"WRONG: the old revision did not refuse it: {text}")
        print(f"the old revision refuses a run that is {unknown}: {message}")


if __name__ == "__main__":
    main()
