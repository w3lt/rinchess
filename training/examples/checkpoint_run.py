r"""Train in portions that survive the end of the process. Nothing starts without being asked.

    python examples/checkpoint_run.py create results/runs/first --config pilot8 --evaluate \
        --device mps --generations 5 --minutes 240
    python examples/checkpoint_run.py resume results/runs/first --device mps \
        --generations 5 --minutes 240
    python examples/checkpoint_run.py inspect results/runs/first
    python examples/checkpoint_run.py verify results/runs/first
    python examples/checkpoint_run.py recover results/runs/first results/runs/second \
        --snapshot s00000004-0123456789ab --reason "the last one is damaged"
    python examples/checkpoint_run.py fork results/runs/first results/runs/warmer \
        --run warmer --reason "less noise for delta1" --schedule delta1=free

``pilot8`` has eight instances and ``pilot`` the four agents ``alpha``, ``beta``, ``gamma``, and
``delta``. All other commands read from the directory which of them a run is, and nothing turns one
into the other.

``--generations`` counts **additional** completed generations, and 0 only opens the run.
``--minutes`` is looked at between two generations, with the time for writing: another one begins
only if one as long as the last one would still fit. So a generation is never cut off, but one
that takes longer than the last can exceed the time.

``--evaluate`` belongs to ``create``. Such a run plays the games that ``EVALUATION.md`` defines
after some of its generations, and is complete after ``--limit`` of them. Games that are pending are
played first, also with ``--generations 0``. If the time is over, no other pair of games begins.

``--learners`` lets so many agents learn at the same time, each in a process of its own. It is no
property of the run, so every ``resume`` can choose another number. ``--strict`` needs 1.

Ctrl-C is safe at any moment. The generation that was running is lost, and ``resume`` plays it
again. ``CHECKPOINTS.md`` explains everything else.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import numpy as np
import torch
from model_check import ignores_bias
from population_run import (
    CONFIGURATIONS,
    configuration,
    count,
    describe,
    is_tracked_place,
    positive,
)
from rinchess_rl.checkpoint import (
    BusyError,
    ControlError,
    ManagedRun,
    PublicationError,
    StateError,
    Survey,
    fork,
    inspect,
    recover,
    survey,
    use_strict_profile,
    verify,
)
from rinchess_rl.evaluation import RunEvaluation, pilot_evaluation, smoke_evaluation


def additional(text: str) -> int:
    """Read a number of generations, which can be 0."""
    if not text.isdecimal():
        raise argparse.ArgumentTypeError(f"must be an integer from 0 on, not {text!r}")
    return int(text)


def change(text: str) -> tuple[str, str]:
    """Read an agent and the variant whose schedule it gets."""
    agent, separator, variant = text.partition("=")
    if not (agent and separator and variant):
        raise argparse.ArgumentTypeError(f"must be like delta=free, not {text!r}")
    return agent, variant


def usable_device(name: str) -> torch.device:
    """Return a device on which training is possible, or end the program."""
    device = torch.device(name)
    if device.type not in [one.type for one in device_check.available_devices()]:
        raise SystemExit(f"there is no device {name}")
    if ignores_bias(device):
        raise SystemExit(f"{device} ignores the bias of nn.Linear; do not train there")
    return device


def require_ignored(directory: Path) -> None:
    """End the program if git would offer to commit the run."""
    if is_tracked_place(directory):
        raise SystemExit(f"{directory} is a tracked place; use results/, which is ignored")


def train(run: ManagedRun, options: argparse.Namespace) -> None:
    """Complete generations until their number or the time is used up."""
    first = run.completed
    for note in run.notes:
        print(f"  note: {note}")
    print(f"run {run.config.run}, configuration {run.config.identity()[:16]}")
    print(f"completed before: {first}, next generation: {first}")
    try:
        generations = options.generations
        if run.evaluation is not None:
            generations = min(generations, max(run.evaluation.limit - first, 0))
        if generations:
            estimate = run.require_space(generations)
            print(f"needs at most {estimate / 2**20:,.0f} MiB more on the disk")
        elif run.evaluation is not None:
            run.require_space(0)
        begin, last = time.monotonic(), 0.0
        is_settled = evaluate(run, options, begin)
        for _ in range(generations):
            if not is_settled:
                break
            used = time.monotonic() - begin
            if used + last > options.minutes * 60:
                print(f"{used / 60:.1f} min are over, and another generation would not fit")
                break
            done = run.run_generation()
            last = time.monotonic() - begin - used
            print(describe(done.report.to_dict()))
            print(f"  published as {done.published.commit.id}", flush=True)
            for warning in done.published.warnings:
                print(f"  WARNING: {warning}")
            is_settled = evaluate(run, options, begin)
        if run.is_complete:
            print(f"the run is complete: all {run.completed} generations and their games")
    finally:
        run.close()
        head = inspect(options.directory)  # What is on the disk, whatever happened.
        print(
            f"completed: {first} before, {head['completed']} now, "
            f"{head['completed'] - first} more; next generation: {head['next_generation']}\n"
            f"durable head: {head['head']['id']}"
        )
        if pending := len(head["control"]["pending"]):
            print(
                f"pending: {pending} pairs of games of G{head['completed']}, played first next time"
            )


def evaluate(run: ManagedRun, options: argparse.Namespace, begin: float) -> bool:
    """Play what is pending while there is time, and return whether nothing is left."""
    if run.evaluation is None:
        return True
    pending = len(run.control.pending)
    done = run.evaluate(lambda: time.monotonic() - begin < options.minutes * 60)
    if pending:
        seconds = ", ".join(f"{name} {one:.1f}" for name, one in done.seconds.items())
        print(f"evaluation at G{run.completed}: {done.played} of {pending} pairs of games played")
        print(f"  seconds: {seconds}")
    for place in done.reports:
        print(f"  report: {place / 'report.md'}")
    for warning in done.warnings:
        print(f"  WARNING: {warning}")
    if done.pending:
        print(f"the time is over: {done.pending} pairs of games of G{run.completed} are pending")
    sys.stdout.flush()
    return not done.pending


def protocol(options: argparse.Namespace) -> RunEvaluation | None:
    """Return the evaluation that was asked for."""
    if not options.evaluate:
        if options.limit is not None or options.evaluation_seed is not None:
            raise SystemExit("--limit and --evaluation-seed need --evaluate")
        return None
    makers = {"pilot8": pilot_evaluation, "smoke8": smoke_evaluation}
    if options.config not in makers:
        raise SystemExit(f"--evaluate needs one of {list(makers)}")
    seed = 1 if options.evaluation_seed is None else options.evaluation_seed
    definition = makers[options.config](seed=seed, device=torch.device(options.device).type)
    return RunEvaluation(definition, 1_000 if options.limit is None else options.limit)


def set_profile(options: argparse.Namespace) -> None:
    """Use one thread for everything if every bit has to be repeated."""
    if options.strict:
        use_strict_profile()
        options.workers = 1


def create(options: argparse.Namespace) -> None:
    """Begin a new run."""
    require_ignored(options.directory)
    evaluation = protocol(options)
    config, device = configuration(options), usable_device(options.device)
    set_profile(options)
    # No part of a run uses these today. If one ever does, it begins with the same numbers.
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)  # noqa: NPY002
    torch.manual_seed(config.seed)
    run = ManagedRun.create(
        options.directory,
        config,
        device,
        workers=options.workers,
        is_strict=options.strict,
        learners=options.learners,
        evaluation=evaluation,
    )
    train(run, options)


def resume(options: argparse.Namespace) -> None:
    """Go on with a run."""
    device = usable_device(options.device)
    set_profile(options)
    run = ManagedRun.resume(
        options.directory, device, workers=options.workers, learners=options.learners
    )
    train(run, options)


def show(options: argparse.Namespace) -> None:
    """Describe a run without reading its payloads."""
    print(json.dumps(inspect(options.directory), indent=2))


def check(options: argparse.Namespace) -> None:
    """Check a run completely."""
    found = verify(options.directory)
    print(
        f"{found.commits} commits, {len(found.snapshots)} snapshots, and {len(found.exports)} "
        f"exports are intact; the current state was restored on the CPU, and its {found.games} "
        "games were played again"
    )
    if found.evaluated:
        print(f"all games of {found.evaluated} evaluated pairs were played again too")
    for name in found.reports_to_make:
        print(
            f"  the report {name} is missing or damaged; resume with --generations 0 makes it again"
        )


def go_back(options: argparse.Namespace) -> None:
    """Begin another branch of the same run."""
    require_ignored(options.target)
    done = recover(options.directory, options.target, options.snapshot, options.reason)
    report(options.target, done.warnings)


def split(options: argparse.Namespace) -> None:
    """Begin another run with the state of this one."""
    require_ignored(options.target)
    schedules = dict(options.schedule)
    if len(schedules) != len(options.schedule):
        raise SystemExit("an agent can only get one schedule")
    done = fork(
        options.directory,
        options.target,
        options.run,
        options.reason,
        selector=options.snapshot,
        schedules=schedules,
        limit=options.limit,
    )
    report(options.target, done.warnings)


def report(directory: Path, warnings: tuple[str, ...]) -> None:
    """Say what a new directory contains."""
    found = inspect(directory)
    print(
        f"{found['kind']} of run {found['run']} in {directory}, completed: {found['completed']}, "
        f"next generation: {found['next_generation']}, durable head: {found['head']['id']}"
    )
    for warning in warnings:
        print(f"  WARNING: {warning}")


def candidates(found: Survey) -> str:
    """List what somebody could choose for ``recover``."""
    lines = []
    for one in found.candidates:
        commit = one.commit
        text = one.problem or "all checksums are right"
        name = commit.snapshot.id if one.evidence == "published" else commit.id
        lines.append(f"  {commit.completed:5} completed, {one.evidence:9} {name}: {text}")
    return "\n".join(["snapshots that recover could use, by their names:", *lines])


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, dest="command")

    def command(name: str, function: Any) -> argparse.ArgumentParser:
        found = commands.add_parser(name, help=function.__doc__, description=function.__doc__)
        found.add_argument("directory", type=Path, help="the directory of the run")
        found.set_defaults(function=function)
        return found

    for name, function in (("create", create), ("resume", resume)):
        one = command(name, function)
        one.add_argument("--generations", type=additional, required=True, help="at most so many")
        one.add_argument("--minutes", type=positive, required=True, help="begin none after this")
        one.add_argument("--device", default="cpu")
        one.add_argument("--workers", type=int, help="threads that play chess")
        one.add_argument(
            "--learners",
            type=count,
            default=1,
            help="agents that learn at the same time; usually 1",
        )
        one.add_argument("--strict", action="store_true", help="repeat every bit; only on the CPU")
        if name == "create":
            one.add_argument("--config", choices=CONFIGURATIONS, required=True)
            one.add_argument("--seed", type=int, default=0)
            one.add_argument("--all-free", action="store_true", help="the control")
            one.add_argument("--explicit-claims", action="store_true", help="claims are actions")
            one.add_argument("--evaluate", action="store_true", help="play evaluation games")
            one.add_argument("--evaluation-seed", type=int, help="of random openings; usually 1")
            one.add_argument("--limit", type=count, help="complete after so many; usually 1000")
    command("inspect", show)
    command("verify", check)
    for name, function in (("recover", go_back), ("fork", split)):
        one = command(name, function)
        one.add_argument("target", type=Path, help="a new directory")
        one.add_argument("--reason", required=True)
        if name == "recover":
            one.add_argument("--snapshot", required=True, help="which one; see inspect")
        else:
            one.add_argument("--snapshot", help="which one instead of the current one")
            one.add_argument("--run", required=True, help="the name of the new run")
            one.add_argument("--limit", type=count, help="complete after so many generations")
            one.add_argument(
                "--schedule",
                type=change,
                action="append",
                default=[],
                help="AGENT=VARIANT, an exploration for all future games",
            )

    options = parser.parse_args()
    options.directory = options.directory.resolve()
    if "target" in options:
        options.target = options.target.resolve()
    try:
        options.function(options)
    except KeyboardInterrupt:
        print("interrupted; everything that was published is safe", file=sys.stderr)
        raise SystemExit(130) from None
    except (BusyError, ControlError, PublicationError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from None
    except StateError as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        if options.command != "create":
            try:
                found = survey(options.directory)
            except (StateError, BusyError):
                raise SystemExit(1) from None
            if found.problem is not None:
                print(candidates(found), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
