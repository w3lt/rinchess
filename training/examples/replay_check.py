"""Play two small generations, and check the way from a game to an update of a network.

1. Four agents play 240 games from planned starts, which includes some scripted mates. Then the
   planner derives starts from them, and 240 more games are played. Small memories force rows
   out of the recent tier and into the historical one.
2. A batch from both tiers with a mate and a cutoff is compared with the slow reference, which
   plays every game again in an environment.
3. The preset ``tiny`` performs one update on the CPU. On every other device, loss, targets, and
   gradients of the same batch are compared with the CPU.

Everything is made from a seed, so neither a dataset nor a network is needed. The moves are
random, and nothing here measures how well anybody plays.
"""

import argparse
import dataclasses
import json
import platform
import time
from collections import Counter
from pathlib import Path
from typing import Any

import learner_check  # Also forbids moving operations to the CPU silently.
import numpy as np
import torch
from device_check import available_devices
from model_check import ignores_bias
from numpy.typing import NDArray
from replay_games import Driver, reference_rows
from rinchess_rl import END_REASONS
from rinchess_rl.learning import Agent, ChessTransitions, Learner
from rinchess_rl.machine import is_virtual_mac
from rinchess_rl.model import ModelInputs, build_model, preset
from rinchess_rl.replay import (
    PILOT_RULES,
    Draws,
    Planner,
    ReplayConfig,
    ReplayMemory,
    Source,
    describe_draws,
    describe_games,
    describe_starts,
    pair_games,
)

AGENTS = ("agent-0", "agent-1", "agent-2", "agent-3")
SCRIPTS = ("f2f3 e7e5 g2g4 d8h4", "e2e4 f7f6 d2d3 g7g5 d1h5", "e2e4 e7e5 d1h5 b8c6 f1c4 g8f6 h5f7")
"""Three short mates. The first standard starts of each pair play them."""
BATCH = 64


def play_generation(
    memory: ReplayMemory, planner: Planner, generation: int, driver: Driver
) -> dict[str, Any]:
    """Freeze, plan, play, and commit. Return what happened."""
    view = memory.freeze(generation)
    starts = [one for pair in memory.pairs for one in planner.plan(pair, generation, view)]
    planned = describe_starts(starts, view)
    view.release()
    games = pair_games(starts)
    if generation == 0:
        numbers: Counter[Any] = Counter()
        scripts = {}
        for game in games:
            if game.start.realized == Source.STANDARD and numbers[game.id.pair] < len(SCRIPTS):
                scripts[game.id] = SCRIPTS[numbers[game.id.pair]].split()
                numbers[game.id.pair] += 1
        driver.scripts = scripts
    episodes = driver.play(games, memory.rules, slots=128)
    if {one.id for one in episodes} != {game.id for game in games}:
        raise SystemExit("the games that were played are not those that were planned")
    played = describe_games(episodes)
    report = memory.commit(generation, episodes)
    if report.insertions != 2 * played.plies:
        raise SystemExit("a transition was lost or counted twice")
    print(
        f"generation {generation}: {len(games)} games, {played.plies} plies, "
        f"{report.insertions} insertions"
    )
    print(f"  requested {counts(planned.requested)}")
    print(f"  realized  {counts(planned.realized)}")
    print(f"  fallbacks {counts(planned.fallbacks) or 'none'}")
    print(
        f"  possible parents {sum(planned.parents.values())}, mates {sum(planned.mates.values())}"
    )
    print(f"  endings   {counts(played.endings)}")
    return {"starts": plain(planned), "games": plain(played), "insertions": report.insertions}


def counts(values: Any) -> str:
    """Format some counts."""
    return ", ".join(f"{name} {count}" for name, count in sorted(values.items()))


def plain(value: Any) -> Any:
    """Return a data class as plain data for JSON."""
    return dataclasses.asdict(value)


def mixed_draw(memory: ReplayMemory, agent: str) -> tuple[Draws, ChessTransitions]:
    """Draw until a batch has rows from both tiers, a mate, and a cutoff."""
    for _ in range(1000):
        draws = memory.draw(agent, BATCH)
        rows = memory.materialize(draws)
        reasons = {END_REASONS.get(reason) for reason in rows.reason.tolist()}
        if {"checkmate", "max-plies"} <= reasons and 0 < draws.is_recent.sum() < BATCH:
            return draws, rows
        draws.release()
    raise SystemExit("no batch had rows from both tiers, a mate, and a cutoff")


def same(one: ChessTransitions, two: ChessTransitions) -> bool:
    """Whether everything in two batches is equal."""

    def arrays(rows: ChessTransitions) -> list[NDArray[Any]]:
        parts: list[Any] = [rows, rows.before, rows.after]
        values = [getattr(part, one.name) for part in parts for one in dataclasses.fields(part)]
        return [value for value in values if isinstance(value, np.ndarray)]

    return all(
        a.dtype == b.dtype and np.array_equal(a, b)
        for a, b in zip(arrays(one), arrays(two), strict=True)
    )


def check_update(rows: ChessTransitions) -> dict[str, Any]:
    """Perform one update of ``tiny`` on the CPU."""
    agent = Agent(build_model(preset("tiny"), seed=0))
    learner: Learner[ModelInputs] = Learner(agent)
    report = learner.update(rows.encode(agent))
    mates, cutoffs = rows.reward == 1, rows.truncated
    targets = report.targets.numpy()
    if not (targets[mates] == 1).all() or not (targets[cutoffs] != 0).all():
        raise SystemExit("a mate must be worth 1, and a cutoff the value of its successor")
    print(
        f"update of tiny on the CPU: loss {report.loss:.4f}, {mates.sum()} mates with target +1, "
        f"{cutoffs.sum()} cutoffs with targets {np.round(targets[cutoffs], 3).tolist()}"
    )
    return {"loss": report.loss, "mates": int(mates.sum()), "cutoffs": int(cutoffs.sum())}


def check_device(device: torch.device, rows: ChessTransitions) -> dict[str, Any]:
    """Compare loss, predictions, targets, and gradients of a replayed batch with the CPU."""
    found = learner_check.compare_gradients(device, transitions=rows)
    print(f"{device}: gradients: {found}{'' if found.is_accepted else ': WRONG'}")
    has_defect = ignores_bias(device)
    if has_defect:
        print(f"{device}: DEFECT: nn.Linear ignores its bias, see device_check.py")
        separate = learner_check.compare_gradients(device, is_separate=True, transitions=rows)
        verdict = "nothing else is wrong" if separate.is_accepted else "MORE IS WRONG"
        print(f"{device}: gradients, bias added separately: {separate}: {verdict}")
    return {
        "is_usable": found.is_accepted and not has_defect,
        "share_of_tolerance": found.worst,
        "is_virtual": device.type == "mps" and is_virtual_mac(),
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    parser.add_argument("--cpu", action="store_true", help="do not check any other device")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write a summary to this file")
    options = parser.parse_args()
    devices = available_devices()
    kinds = [device.type for device in devices]
    host = f"{platform.platform()}{', virtual' if is_virtual_mac() else ''}"
    print(f"PyTorch {torch.__version__}, {host}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")
    if options.cpu and options.require not in (None, "cpu"):
        parser.error("--cpu checks no other device")

    if options.cpu:
        devices = [device for device in devices if device.type == "cpu"]

    config = ReplayConfig(recent_capacity=40_000, historical_capacity=5_000)
    memory = ReplayMemory("check", AGENTS, PILOT_RULES, seed=options.seed, config=config)
    planner = Planner("check", PILOT_RULES, seed=options.seed)
    driver = Driver(options.seed)
    summary: dict[str, Any] = {
        "seed": options.seed,
        "rules": plain(PILOT_RULES),
        "replay": plain(config),
        "starts": plain(planner.config),
        "host": host,
        "pytorch": str(torch.__version__),
    }
    summary["generations"] = [
        play_generation(memory, planner, generation, driver) for generation in range(2)
    ]

    draws, rows = mixed_draw(memory, AGENTS[0])
    begin = time.perf_counter()
    if not same(rows, reference_rows(draws.rows, PILOT_RULES)):
        raise SystemExit("rebuilt rows differ from those of the environment")
    drawn = describe_draws([draws])
    print(
        f"batch of {BATCH}: {drawn.recent} recent and {drawn.historical} historical rows, "
        f"{drawn.unique} different ones, equal to the reference "
        f"({time.perf_counter() - begin:.2f} s)"
    )
    state = memory.state()
    summary["update"] = check_update(rows)
    if memory.state() != state or not same(memory.materialize(draws), rows):
        raise SystemExit("learning has changed the memory")
    stats = memory.stats()
    print(
        f"memory: {stats.live_episodes} games, {stats.payload_bytes / 2**10:,.0f} KiB of moves, "
        f"{stats.index_bytes / 2**10:,.0f} KiB of indices"
    )
    summary |= {"draw": plain(drawn), "memory": plain(stats)}
    summary["devices"] = {
        device.type: check_device(device, rows) for device in devices if device.type != "cpu"
    }
    for kind in sorted({"mps", "cuda"} - set(kinds)):
        print(f"{kind}: untested, not available")
        summary["devices"][kind] = None
    for kind in sorted(set(kinds) - {device.type for device in devices}):
        print(f"{kind}: available, but not tested because of --cpu")
        summary["devices"][kind] = None
    if options.json:
        options.json.write_text(json.dumps(summary, indent=2) + "\n")
    if not all(found["is_usable"] for found in summary["devices"].values() if found):
        raise SystemExit("a device does not agree with the CPU; do not train there")


if __name__ == "__main__":
    main()
