r"""Look at the games of a run without changing it. Nothing here trains or plays for standings.

    python examples/evaluation_run.py report results/runs/first --output results/reports/g100 \
        --completed 100
    python examples/evaluation_run.py exhibition results/runs/first --output results/shows/early \
        --device mps --agents alpha1 gamma2 delta1

``report`` makes the files of a round again from its published results and plays nothing.

``exhibition`` lets the present agents play each other, at any boundary. That is for people who want
to watch before the first league. It belongs to no round, its files say so, and the run stays as it
is in every bit. The official rounds come from ``checkpoint_run.py``.
"""

import argparse
from pathlib import Path

from checkpoint_run import require_ignored, usable_device
from population_run import count
from rinchess_rl.checkpoint import BusyError, RunStore, StateError, exhibit, report_files
from rinchess_rl.checkpoint.evaluations import write_files
from rinchess_rl.checkpoint.session import check_identity, evaluation_of


def report(options: argparse.Namespace) -> dict[str, bytes]:
    """Make the files of an official round again."""
    with RunStore.read(options.directory) as store:
        config, evaluation = check_identity(store.identity), evaluation_of(store.identity)
        if evaluation is None:
            raise StateError("this run was created without an evaluation")
        completed = options.completed
        if completed is None:
            cadence, last = evaluation.definition.cadence, store.head.completed
            completed = next((n for n in range(last, 0, -1) if cadence.has_round(n)), 0)
        return report_files(store, config, evaluation, completed)


def exhibition(options: argparse.Namespace) -> dict[str, bytes]:
    """Play some games of the present agents for people."""
    return exhibit(
        options.directory,
        usable_device(options.device),
        agents=options.agents,
        seed=options.seed,
        sampled=options.sampled,
        workers=options.workers,
    )


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True, dest="command")
    for name, function in (("report", report), ("exhibition", exhibition)):
        one = commands.add_parser(name, help=function.__doc__, description=function.__doc__)
        one.add_argument("directory", type=Path, help="the directory of the run")
        one.add_argument("--output", type=Path, required=True, help="a new directory")
        one.set_defaults(function=function)
        if name == "report":
            one.add_argument("--completed", type=count, help="which round; usually the last one")
        else:
            one.add_argument("--agents", nargs="+", help="at least two; usually all")
            one.add_argument("--device", default="cpu")
            one.add_argument("--workers", type=int, help="threads that play chess")
            one.add_argument("--seed", type=int, help="of the random openings")
            one.add_argument("--sampled", type=int, help="pairs of games with random openings")
    options = parser.parse_args()
    place, output = options.directory.resolve(), options.output.resolve()
    options.directory = place
    require_ignored(output)
    if output.exists() or place in (output, *output.parents):
        raise SystemExit(f"{output} must be new and outside of the run")
    try:
        files = options.function(options)
        write_files(output, files)
    except (StateError, BusyError, ValueError) as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from None
    print(f"{len(files)} files in {output}; begin with {output / 'report.md'}")


if __name__ == "__main__":
    main()
