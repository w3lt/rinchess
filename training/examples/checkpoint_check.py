"""Store, restore, damage, and fork tiny runs of the real population in temporary directories.

1. On the CPU, with one thread and deterministic operations: a run that is stored, closed, and
   resumed must equal one that never was, in every bit. A matched fork must do the same as its
   parent. A damaged file must be noticed, and a recovery must go on from an earlier boundary.
2. On every other device: after real updates of all agents, every stored number must come
   back exactly, on the right device, and the generator of the device must go on with the same
   numbers. This is about storage and allows no difference.
3. There, the restored learners and the ones that were never stored make one update with the
   same batch. That is about computing, so it is measured and compared with the tolerances of
   ``learner_check.py``. A device need not repeat its own gradients, which is shown next to it.

``--profile smoke8`` does all of this with eight instances and needs up to 1.5 GiB on the disk.
Nothing here trains for long or measures how well anybody plays.
"""

import argparse
import json
import platform
import shutil
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import device_check  # Also forbids moving operations to the CPU silently.
import torch
from learner_check import (
    CHANGE_TOLERANCE,
    MOMENT_TOLERANCE,
    example_transitions,
    gradients,
    relative_error,
)
from model_check import difference, ignores_bias
from population_check import UPDATE_TOLERANCE, require
from rinchess_rl.checkpoint import (
    ManagedRun,
    StateError,
    fork,
    inspect,
    recover,
    use_strict_profile,
    verify,
)
from rinchess_rl.checkpoint.randomness import capture_random
from rinchess_rl.checkpoint.snapshot import Snapshot, read_snapshot, snapshot_differences
from rinchess_rl.learning import Learner
from rinchess_rl.machine import is_virtual_mac
from rinchess_rl.model import ModelInputs
from rinchess_rl.population import (
    Population,
    PopulationConfig,
    PopulationState,
    manifest,
    smoke8_config,
    smoke_config,
)
from rinchess_rl.replay.state import renamed
from torch import Tensor

CARRIES = {"smoke": [96, 32, 128], "smoke8": [0, 128, 256, 64]}
"""The carry after each generation of both runs."""


def configuration(seed: int, profile: str = "smoke") -> PopulationConfig:
    """Return a run that always has a carry when it learns: four agents or eight instances.

    The four agents learn from their first generation on, and the others from the second one.
    """
    if profile == "smoke8":
        return smoke8_config(seed=seed)
    return replace(smoke_config(seed=seed), warmup=0, replay_ratio=Fraction(1, 5))


def state_differences(one: PopulationState, two: PopulationState) -> list[str]:
    """Compare two states in every bit, apart from the last report, which contains times."""
    plain = capture_random(torch.device("cpu"))
    first, second = (
        Snapshot(replace(state, boundary=replace(state.boundary, report=None)), plain, {})
        for state in (one, two)
    )
    return snapshot_differences(first, second)


def check_continuation(place: Path, seed: int, profile: str = "smoke") -> dict[str, Any]:
    """Compare a run that is resumed after every generation with one that is never stored."""
    usual = Population(configuration(seed, profile), workers=1)
    ManagedRun.create(place, usual.config, workers=1, is_strict=True).close()
    found, carries = [], CARRIES[profile]
    for _ in carries:
        with ManagedRun.resume(place, workers=1) as run:
            report = run.run_generation().report
            usual.run_generation()
            wrong = state_differences(run.population.capture(), usual.capture())
            require(not wrong, f"a resumed run differs from an uninterrupted one: {wrong}")
        found.append({"updates": report.steps, "carry": report.carry})
    require([one["carry"] for one in found] == carries, f"the carry: {found}")
    verified = verify(place)
    print(
        f"cpu: {len(carries)} generations, resumed before each one, equal an uninterrupted run in "
        f"every bit; updates and carry {[tuple(one.values()) for one in found]}, "
        f"{verified.games} games were played again"
    )
    return {"generations": found, "is_bitwise_equal": True, "bytes": size_of(place)}


def size_of(directory: Path) -> int:
    """Return the bytes in all files of a directory."""
    return sum(one.stat().st_size for one in directory.rglob("*") if one.is_file())


def check_branches(place: Path, parent: Path) -> dict[str, Any]:
    """Compare a fork with its parent, and recover a damaged copy."""
    copy = place / "copy"
    shutil.copytree(parent, copy)
    fork(copy, place / "child", "matched", "a check")
    states = []
    for one in (copy, place / "child"):
        with ManagedRun.resume(one, workers=1) as run:
            run.run_generation()
            states.append(run.population.capture())
    source, child = states
    same = replace(
        child, config=source.config, memory=renamed(child.memory, source.config.run), ancestry=()
    )
    wrong = state_differences(source, same)
    require(not wrong, f"a matched fork differs from its parent: {wrong}")
    print("cpu: a matched fork did the same as its parent, apart from the name of the run")

    rows = inspect(copy)["snapshots"]
    agent = list(source.config.variants)[-1]
    last = copy / "snapshots" / rows[-1]["snapshot"] / f"learner-{agent}.bin"
    data = bytearray(last.read_bytes())
    data[len(data) // 2] ^= 1
    last.write_bytes(data)
    try:
        ManagedRun.resume(copy).close()
    except StateError as error:
        message = str(error)
    else:
        raise SystemExit("WRONG: one altered bit was not noticed")
    recover(copy, place / "recovered", rows[-2]["snapshot"], "a check")
    with ManagedRun.resume(place / "recovered", workers=1) as run:
        run.run_generation()
        wrong = state_differences(run.population.capture(), source)
    require(not wrong, f"a recovered run differs: {wrong}")
    print(f"cpu: one altered bit was noticed ({message}), and a recovery repeated what was lost")
    return {"is_fork_equal": True, "is_recovery_equal": True, "noticed": message}


def places_of(learner: Learner[ModelInputs]) -> dict[str, set[str]]:
    """Return where the numbers of a learner are."""
    states = list(learner.optimizer.state.values())
    networks = (learner.online, learner.target)
    return {
        "networks": {t.device.type for n in networks for t in n.state_dict().values()},
        "moments": {one[key].device.type for one in states for key in ("exp_avg", "exp_avg_sq")},
        "steps": {one["step"].device.type for one in states},
    }


def copies(learner: Learner[ModelInputs]) -> dict[str, dict[str, Tensor]]:
    """Return copies of the parameters and moments on the CPU."""
    names = dict(learner.online.named_parameters())
    found = {
        kind: {name: p.detach().cpu().clone() for name, p in network.named_parameters()}
        for kind, network in (("online", learner.online), ("target", learner.target))
    }
    for moment in ("exp_avg", "exp_avg_sq"):
        found[moment] = {
            name: learner.optimizer.state[p][moment].cpu().clone() for name, p in names.items()
        }
    return found


def compare_next_update(
    control: Learner[ModelInputs], restored: Learner[ModelInputs]
) -> dict[str, Any]:
    """Make the same update with both, and return the differences.

    An accelerator need not compute the same gradients twice, even without any restoration. So
    the control computes them twice, which shows how much of the difference is that. Then both
    get exactly the same gradients, and the steps of the optimizer are compared alone.
    """
    transitions = example_transitions()
    found = []
    for learner in (control, restored, control):
        batch = transitions.encode(learner.online)  # type: ignore[arg-type]
        with torch.no_grad():
            values = learner.online(batch.inputs)[batch.legal].cpu()
        report = learner.compute_gradients(batch)
        parts = {
            "legal_values": values,
            "targets": report.targets.cpu(),
            "loss": torch.tensor([report.loss]),
        }
        found.append((parts, gradients(learner)))
    (expected, injected), (there, others), (_, repeated) = found
    values_errors = {name: difference(there[name], one) for name, one in expected.items()}
    gradient_errors = [difference(others[name], one) for name, one in injected.items()]

    steps = []
    for learner in (control, restored):
        before = copies(learner)
        step = learner.apply_gradients(injected)
        after = copies(learner)
        changes = {
            kind: {name: new - before[kind][name] for name, new in after[kind].items()}
            for kind in ("online", "target")
        }
        moments = {
            f"{kind}/{name}": tensor
            for kind in ("exp_avg", "exp_avg_sq")
            for name, tensor in after[kind].items()
        }
        steps.append((step, {**changes, "moments": moments}))
    (one, usual), (two, again) = steps
    result: dict[str, Any] = {
        **{name: absolute for name, (absolute, _) in values_errors.items()},
        "gradients": max(absolute for absolute, _ in gradient_errors),
        "gradients_of_control_again": max(
            difference(repeated[name], tensor)[0] for name, tensor in injected.items()
        ),
        "share_of_allowed": max(share for _, share in [*values_errors.values(), *gradient_errors]),
        "norm": abs(two.gradient_norm - one.gradient_norm) / one.gradient_norm,
        "learning_rates": [one.learning_rate, two.learning_rate],
        **{
            f"step_{part}": max(relative_error(again[part][name], t) for name, t in rows.items())
            for part, rows in usual.items()
        },
    }
    result["is_accepted"] = (
        result["share_of_allowed"] <= 1
        and result["norm"] <= UPDATE_TOLERANCE
        and one.learning_rate == two.learning_rate
        and max(result["step_online"], result["step_target"]) <= CHANGE_TOLERANCE
        and result["step_moments"] <= MOMENT_TOLERANCE
    )
    return result


def check_device(
    place: Path, device: torch.device, seed: int, profile: str = "smoke"
) -> dict[str, Any]:
    """Store and restore a run on an accelerator, and compare the next update."""
    has_defect = ignores_bias(device)
    run = ManagedRun.create(place / "a", configuration(seed, profile), device)
    agents = tuple(run.config.variants)
    for _ in range(3):
        run.run_generation()
    updates = run.boundary.updates
    require(updates > 0, "nobody has learned")
    head = run.store.head
    torch.rand(7, device=device)  # A state that no new process would have by itself.
    shutil.copytree(place / "a", place / "b")
    stored = read_snapshot(run.store.snapshot(head.snapshot), head.snapshot)
    with ManagedRun.resume(place / "b", device) as again:
        wrong = snapshot_differences(
            Snapshot(again.population.capture(), capture_random(device), stored.environment),
            stored,
        )
        require(not wrong, f"{device}: these stored numbers came back differently: {wrong}")
        expected = [torch.rand(64, device=device).cpu()]
        shutil.copytree(place / "a", place / "c")
        ManagedRun.resume(place / "c", device).close()  # Must go back to the same numbers.
        expected.append(torch.rand(64, device=device).cpu())
        require(torch.equal(*expected), f"{device}: the next random numbers differ")
        for name in agents:
            places = places_of(again.population.learner(name))
            right = {"networks": {device.type}, "moments": {device.type}}
            require(
                {key: places[key] for key in right} == right
                and places == places_of(run.population.learner(name)),
                f"{device}: {name} is on {places}",
            )
        print(f"{device}: after {updates} updates, every stored number came back exactly")
        errors = {
            name: compare_next_update(run.population.learner(name), again.population.learner(name))
            for name in agents
        }
    run.close()
    for name, found in errors.items():
        print(
            f"{device}: next update of {name}: values {found['legal_values']:.1e}, "
            f"targets {found['targets']:.1e}, loss {found['loss']:.1e}, "
            f"gradients {found['gradients']:.1e} (the control again "
            f"{found['gradients_of_control_again']:.1e}), {found['share_of_allowed']:.1%} of what "
            f"is allowed; step with equal gradients: norm {found['norm']:.1e}, "
            f"online {found['step_online']:.1e}, target {found['step_target']:.1e}, "
            f"moments {found['step_moments']:.1e}{'' if found['is_accepted'] else ': WRONG'}"
        )
    if has_defect:
        print(f"{device}: DEFECT: nn.Linear ignores its bias, see device_check.py")
    return {
        "is_stored_exactly": True,
        "updates": updates,
        "next_update": errors,
        "has_bias_defect": has_defect,
        "is_usable": all(one["is_accepted"] for one in errors.values()) and not has_defect,
    }


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--require", help="fail unless this device exists, such as mps")
    parser.add_argument("--cpu", action="store_true", help="do not check any other device")
    parser.add_argument(
        "--profile", choices=CARRIES, default="smoke", help="four agents, or eight instances"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write a summary to this file")
    options = parser.parse_args()
    if options.cpu and options.require not in (None, "cpu"):
        parser.error("--cpu checks no other device")
    devices = device_check.available_devices()
    kinds = [device.type for device in devices]
    host = f"{platform.platform()}{', virtual' if is_virtual_mac() else ''}"
    print(f"PyTorch {torch.__version__}, {host}, devices: {', '.join(kinds)}")
    if options.require and options.require not in kinds:
        raise SystemExit(f"there is no device {options.require}")

    summary: dict[str, Any] = {
        "manifest": manifest(configuration(options.seed, options.profile), torch.device("cpu")),
        "devices": dict.fromkeys(("mps", "cuda")),
    }
    with tempfile.TemporaryDirectory(prefix="rinchess-checkpoint-") as directory:
        place = Path(directory)
        # The devices come first, because the strict profile cannot be left again.
        for device in devices:
            if device.type != "cpu" and not options.cpu:
                (place / device.type).mkdir()
                found = check_device(place / device.type, device, options.seed, options.profile)
                summary["devices"][device.type] = found
                shutil.rmtree(place / device.type)  # Three copies of a run need much space.
        use_strict_profile()
        (place / "cpu").mkdir()
        summary["cpu"] = check_continuation(place / "cpu" / "run", options.seed, options.profile)
        summary["cpu"] |= check_branches(place / "cpu", place / "cpu" / "run")
    for kind, found in summary["devices"].items():
        if found is None:
            reason = "not tested because of --cpu" if kind in kinds else "untested, not available"
            print(f"{kind}: {reason}")
    if options.json:
        options.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if not all(found["is_usable"] for found in summary["devices"].values() if found):
        raise SystemExit("a device does not compute as it should; do not train there")
    print("checkpoints work on every device that was checked")


if __name__ == "__main__":
    main()
