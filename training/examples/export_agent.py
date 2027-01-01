r"""Turn agents of a run into files that the engine ``rinchess-agent`` plays.

    uv run --locked --group onnx python examples/export_agent.py results/runs/first \
        --completed 50 --agents alpha1 beta1

Without ``--agents``, all are exported. The files are ``results/agents/first/alpha1-G50.onnx`` and
so on.

``--completed`` is the number of completed generations. A run exports its agents at multiples of
10, and with an evaluation also at 0 and at multiples of 25. There are no agents of other numbers.

Each file is compared with PyTorch before it is written. The first agent of a design takes much
longer than the others, because its network is exported. The result is kept in ``--templates``,
which can be deleted. The run is only read.
"""

import argparse
from pathlib import Path

from checkpoint_run import additional, require_ignored
from rinchess_rl.checkpoint import BusyError

RESULTS = Path("results")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("directory", type=Path, help="the directory of the run")
    parser.add_argument("--completed", type=additional, required=True, help="which generation")
    parser.add_argument("--agents", nargs="+", help="usually all")
    parser.add_argument("--output", type=Path, help="usually results/agents/ and the run")
    parser.add_argument(
        "--templates", type=Path, default=RESULTS / "templates", help="where designs are kept"
    )
    options = parser.parse_args()
    try:
        from rinchess_rl.inference import ExportError, TemplateCache, export_agents
    except ModuleNotFoundError as error:
        raise SystemExit(f"{error.name} is missing: use uv run --locked --group onnx") from None
    directory = options.directory.resolve()
    output = options.output or RESULTS / "agents" / directory.name
    for place in (output, options.templates):
        require_ignored(place.resolve())
    cache = TemplateCache(options.templates)
    try:
        paths = export_agents(directory, options.completed, options.agents, output, cache)
    except (BusyError, ValueError, ExportError) as error:  # ``StateError`` is a ``ValueError``.
        raise SystemExit(f"{type(error).__name__}: {error}") from None
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
