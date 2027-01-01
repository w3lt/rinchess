"""Agents of a run, by the number of completed generations."""

from collections.abc import Sequence
from pathlib import Path

from rinchess_rl.checkpoint.contestants import load_contestants
from rinchess_rl.checkpoint.identity import check_identity
from rinchess_rl.checkpoint.store import RunStore
from rinchess_rl.evaluation.schedule import Contestant
from rinchess_rl.inference.files import About, read_about, write_agent
from rinchess_rl.inference.template import TemplateCache
from rinchess_rl.strict import StateError


def export_agents(
    directory: Path,
    completed: int,
    agents: Sequence[str] | None,
    output: Path,
    cache: TemplateCache,
) -> list[Path]:
    """Write ``<agent>-G<completed>.onnx`` for some agents of a run, all by default.

    The run is only read. Raises ``StateError`` if it has no such agents, and ``ExportError`` if
    a file would not play like its agent. A file that contains another agent is never replaced.
    """
    with RunStore.read(directory) as store:
        config, exported = check_identity(store.identity), store.exported()
        names = tuple(config.variants if agents is None else dict.fromkeys(agents))
        if unknown := [name for name in names if name not in config.variants]:
            raise StateError(f"there are no agents {unknown}, only {list(config.variants)}")
        rules = config.rules
        if (rules.draw_policy, rules.perspective) != ("auto", "actor"):
            raise StateError(
                "agents of this run claim draws as actions or see the board from White's side, "
                "and UCI cannot express that"
            )
        if completed not in exported:
            known = ", ".join(f"G{one}" for one in sorted(exported)) or "none"
            raise StateError(f"no agents were exported at G{completed}; there are: {known}")
        found = load_contestants(store, config, completed)
    paths = {name: output / f"{name}-G{completed}.onnx" for name in names}
    abouts = {}
    for name in names:
        one, side = found[Contestant(name, completed)]
        abouts[name] = About(name, one.variant.name, side.run, completed, one.updates)
        _require_replaceable(paths[name], abouts[name], side.weights_sha256)
    output.mkdir(parents=True, exist_ok=True)
    for name in names:
        one, _ = found[Contestant(name, completed)]
        write_agent(one.agent, abouts[name], paths[name], cache)
    return list(paths.values())


def _require_replaceable(path: Path, about: About, weights: str) -> None:
    """Raise ``StateError`` if a file is in the way that is not an earlier one of this agent."""
    if not path.exists():
        return
    try:
        found = read_about(path)
    except ValueError as error:
        raise StateError(f"{path} is in the way: {error}") from None
    if (found["run"], found["weights"]) != (about.run, weights):
        raise StateError(f"{path} contains another agent, of the run {found['run']}")
