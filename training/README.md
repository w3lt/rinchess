# `rinchess_rl`: chess environments for PyTorch

Python access to the learning environment of RinChess: hundreds of games per call, with
the rules of `rinchess-core`, as NumPy arrays that PyTorch can use without copying. The
exact meaning of episodes, arrays, and datasets is defined in
[the architecture document](../crates/rinchess-rl/ARCHITECTURE.md).

The networks that estimate the value of every legal action are in `rinchess_rl.model`, and
[ARCHITECTURE.md](ARCHITECTURE.md) defines them. `rinchess_rl.learning` updates one network
from transitions, see [LEARNING.md](LEARNING.md). `rinchess_rl.replay` plans where games start,
records them, and draws transitions for each agent, see [REPLAY.md](REPLAY.md).
`rinchess_rl.population` lets eight agents, or four, play each other and learn from it, see
[POPULATION.md](POPULATION.md), checkpoints, recoveries, and forks in
[CHECKPOINTS.md](CHECKPOINTS.md), and games between the agents that are no training in
[EVALUATION.md](EVALUATION.md). No network is trained yet.

## Setup

Needed are stable Rust and [uv](https://docs.astral.sh/uv/), which provides Python 3.13.
Python 3.12 is allowed too. Everything stays in `training/.venv`; nothing is installed
globally. All commands are run in `training/`.

```sh
uv sync --locked                                     # Python, NumPy, PyTorch, tools
uv run --locked maturin develop --release --uv       # builds and installs the extension
uv run --locked pytest                               # a few minutes
```

Run the second command again after changes to Rust code and after every `uv sync`, which
removes the extension.

PyTorch is optional. Only `rinchess_rl.tensors`, `rinchess_rl.model`,
`rinchess_rl.learning`, `rinchess_rl.replay`, and `rinchess_rl.population` import it. For an installation without it
and without all tools, build a wheel, because `maturin develop` would install them again:

```sh
uv sync --locked --no-dev
uvx maturin@1.17.0 build --release --out dist
uv pip install --no-deps dist/*.whl
```

On Linux, the locked PyTorch is the CPU version. For an NVIDIA GPU with driver 580 or later, the group
`cuda` replaces the group `dev`. `examples/cloud_setup.py` installs it, together with everything else, on
a machine that has neither uv nor Rust.

## 256 games at once

```python
from collections import Counter

import numpy as np

from rinchess_rl import END_REASONS, VectorChessEnv

env = VectorChessEnv(256, max_plies=200, history=4)
observation = env.reset()
reasons: Counter[str] = Counter()
for _ in range(300):
    # A policy would choose here, among the actions where `legal_mask` is true.
    actions = env.random_actions(seed=0)
    result = env.step(actions, observation.generation)
    observation = result.observation
    done = np.flatnonzero(result.done)
    if len(done):
        reasons.update(END_REASONS[code] for code in result.reason[done].tolist())
        observation = env.reset(slots=done)
print(reasons)
```

| Call | Effect |
|---|---|
| `reset(starts, slots)` | starts episodes in all or some slots; `Start(fen, moves)` or the initial position |
| `reset_from(dataset, indices, slots)` | the same with starts from a dataset |
| `step(actions, generations)` | one action per slot; −1 leaves a slot alone |
| `observe()` | the current observation again |
| `deactivate(slots)` | empties slots |
| `random_actions(seed)` | uniform legal actions, reproducible |
| `action_names(slot)`, `diagnostics(slot)` | for people: moves in UCI notation, FEN, history, status |

`step` needs the generations of the observation that the actions were chosen for, so a
late action for an earlier episode is an error instead of a wrong move. A call that raises
`BatchError` has changed nothing. Nothing is reset automatically.

Returned arrays belong to the caller. Later calls never change them. Other Python threads
run during the native work, but one environment must not be used by two threads at once.
`workers` limits the native threads, by default to 4, and does not influence results.
`pair_features` keeps the threads of the last four values of `workers` for later calls.

## Who sees what

An observation belongs to the player who is to move, who sees their own pieces as 1–6 at
the bottom of the board. After `e2e4` that is Black:

```python
from rinchess_rl import CONTEXT_FIELDS, VectorChessEnv

env = VectorChessEnv(1, history=4)
observation = env.reset()
e2e4 = env.action_names(0).index("e2e4")
result = env.step([e2e4], observation.generation)
assert result.actor[0] == 0  # White moved, and the reward 0 is White's.

seen = result.observation
context = dict(zip(CONTEXT_FIELDS, seen.context[0].tolist()))
assert context["side_to_move"] == 1
assert seen.pieces[0, 4] == 6  # Black's king on e8 is seen as the own king on e1.
assert seen.pieces[0, 36] == 7  # White's pawn on e4 is an enemy pawn on e5.
assert context["en_passant_target"] == 44  # e3 is seen as e6 ...
assert context["en_passant_legal"] == 0  # ... but no pawn can capture there.
assert seen.history_valid[0].tolist() == [True, True, False, False]

# A square is `file + 8 * rank`, and for Black `square ^ 56`. So e7e5 looks like e2e4.
e7e5 = env.action_names(0).index("e7e5")
assert (seen.from_square[0, e7e5], seen.to_square[0, e7e5]) == (12, 28)
assert (12 ^ 56, 28 ^ 56) == (52, 36)  # e7 and e5
```

`perspective="absolute"` shows everything from White's side instead.

## Terminated or truncated

```python
from rinchess_rl import END_REASONS, Start, VectorChessEnv

env = VectorChessEnv(2, max_plies=1)
observation = env.reset([Start(moves="f2f3 e7e5 g2g4"), Start()])
actions = [env.action_names(0).index("d8h4"), env.action_names(1).index("e2e4")]
result = env.step(actions, observation.generation)

assert [END_REASONS[code] for code in result.reason.tolist()] == ["checkmate", "max-plies"]
assert result.terminated.tolist() == [True, False]
assert result.truncated.tolist() == [False, True]
assert result.reward.tolist() == [1.0, 0.0]
assert result.observation.action_count.tolist() == [0, 20]
```

After the checkmate there is no next state: the target is the reward. The cutoff is *not*
a draw. Its reward of 0 says nothing, and the next state still has a value. With
alternating players, a one-step target is

```text
reward                                    if terminated
reward - gamma * max over legal Q(next)   otherwise, also if truncated
```

Rows of terminated transitions must be removed before the maximum, since they have no
legal action. `examples/device_check.py` shows the whole calculation with PyTorch.

By default, a draw is claimed as soon as the position allows it. With
`draw_policy="explicit"`, claims are actions of kind 2 (now) and 3 (by declaring a move).

## Pairs of squares

```python
from rinchess_rl import Ablation, VectorChessEnv, geometry, pair_features, ray_relations

pieces = VectorChessEnv(8).reset().pieces
features = pair_features(pieces, Ablation.FULL)
assert geometry().shape == (12, 64, 64)  # the same for all batches
assert features.attacks.shape == features.between.shape == (8, 64, 64)
blocked, not_aligned = ray_relations(features.between)
assert features.attacks[0, 0, 8] and not features.attacks[0, 0, 16]  # a1 defends a2
```

| Ablation | Features |
|---|---|
| `tokens` | none |
| `geometry` | 12 static ones |
| `attacks` | who attacks what |
| `geometry+attacks` | both |
| `full` | also pieces between squares, blocked rays, alignment, ally or opponent |

They are computed from `pieces`, so they need not be stored.
`rinchess_rl.tensors.pair_channels` stacks them as a dense tensor for one batch, and
`model_inputs` converts an observation, with `int64` for everything that is an index.

## Values of actions

```python
import torch

from rinchess_rl import VectorChessEnv
from rinchess_rl.model import build_model, prepare, preset, select_greedy

config = preset("tiny")  # Or "small", the default, or "base".
model = build_model(config, seed=0).eval()

env = VectorChessEnv(16, history=8)
observation = env.reset()
inputs = prepare(observation, config, "cpu", perspective=env.perspective)
with torch.no_grad():
    q = model(inputs)  # [16, 20]: one value for each action, 0 for padding.
actions = select_greedy(q, inputs.legal_mask)  # NO_ACTION where nothing is legal.
result = env.step(actions.numpy(), observation.generation)
assert result.stepped.all()
```

The network is new, so these moves mean nothing. Its values belong to the player to move.
`prepare` needs `perspective`, because the arrays do not show it, and accepts only `"actor"`.
Gradients flow through `model(inputs)`, and one prepared batch can be used many times.
Values must be compared with `legal_mask`: they may all be negative, and padding is 0.

| Call | Effect |
|---|---|
| `preset(name, **changes)` | a configuration; contradictory options are errors |
| `build_model(config, seed=...)` | a new network on the CPU; with a seed, no global random state changes on any device |
| `prepare(observation, config, device, perspective=...)` | all tensors that the network needs |
| `model(inputs)`, `model.evaluate(inputs)` | the values, or also V and the advantages |
| `select_greedy(q, legal_mask)` | the best legal actions for `step` |
| `ablation("A6", "K=8", "tiny")`, `all_ablations()` | the planned comparisons |
| `diagnose(model, inputs)` | sizes of activations and gradients of every layer |
| `save_model(model, path)`, `load_model(path)` | parameters with their configuration; global random states stay as they were |

```python
from rinchess_rl import VectorChessEnv
from rinchess_rl.model import ablation, build_model, diagnose, prepare

config = ablation("A3", "no-edges", "tiny")
assert config.resolved()["edge_composition"] is None  # It has no effect here.
observation = VectorChessEnv(4, history=8).reset()
inputs = prepare(observation, config, perspective="actor")
reports = diagnose(build_model(config, seed=0), inputs)
assert "blocks.0.influence.gate_key" in reports
assert all(report.gradient_norm >= 0 for report in reports.values())
```

## One update

```python
import torch

from rinchess_rl import Start, VectorChessEnv
from rinchess_rl.learning import Agent, Learner, mean_by_color, record_step
from rinchess_rl.model import build_model, preset, select_greedy

agent = Agent(build_model(preset("tiny"), seed=0))  # Hides the absolute color.
learner = Learner(agent)

env = VectorChessEnv(2, max_plies=1, history=8)
observation = env.reset([Start(moves="f2f3 e7e5 g2g4"), Start()])
inputs = agent.prepare(observation, perspective=env.perspective)
with torch.no_grad():
    actions = select_greedy(agent(inputs), inputs.legal_mask).numpy()
actions[0] = env.action_names(0).index("d8h4")  # Checkmate.
result = env.step(actions, observation.generation)

transitions = record_step(observation, actions, result, perspective=env.perspective)
report = learner.update(transitions.encode(agent))
assert report.targets[0] == 1  # Final, unlike the cutoff in the other row.
assert (report.update, report.learning_rate) == (1, 3e-5)
print(mean_by_color(report.state_values, transitions.side))
```

Always evaluate the `Agent` and not its network, so that it sees the same in training and in
play. `save_agent` and `load_agent` keep the input policy. [LEARNING.md](LEARNING.md) defines
the targets, the order of an update, and what makes a learner invalid. If a step fails, every
`Agent` with this network raises `InvalidNetworkError`, so give a player its own copy.

## Starting positions

```sh
cargo run --release -p rinchess-datagen -- generate configs/starts-10k.toml \
    --output datasets/starts-10k                                   # seconds
cargo run --release -p rinchess-datagen -- verify datasets/starts-10k
```

After an interruption, add `--resume`. An existing directory is never overwritten.
`configs/starts-small.toml` has 400 starts. To use one source only, give it the only
weight in `[mixture]`.

```python
from rinchess_rl import Dataset, Start, VectorChessEnv

dataset = Dataset("datasets/starts-10k")
env = VectorChessEnv(256)
indices = dataset.sample(256, seed=1, split="train")
observation = env.reset_from(dataset, indices)

# The same start by hand: a position, and the moves that give it a history.
fen, moves = dataset.start(int(indices[0]))
env.reset(Start(fen, moves), slots=[0])
origin = dataset.info(int(indices[0]))  # source, split, group: never for a model
```

`sample` first draws a source by weight: 15% standard, 25% synthetic, 20% random, and 40%
classical by default. These are shares of episodes. Sources with longer episodes contribute
more transitions.

The dataset of `starts-10k.toml`, content `2cae7425917a1c0c…`:

| Source | Starts | Games or positions | Different positions | White / Black to move | Moves before: min, median, max |
|---|---:|---:|---:|---:|---:|
| standard | 1,500 | 1 | 1 | 1,500 / 0 | 0, 0, 0 |
| synthetic | 2,500 | 2,500 | 2,500 | 1,268 / 1,232 | 0, 0, 0 |
| random | 2,000 | 1,005 | 2,000 | 1,018 / 982 | 1, 30, 153 |
| classical | 4,000 | 804 | 3,938 | 2,031 / 1,969 | 4, 31, 297 |

Apart from the standard starts, which are a control, 90% are for training, 5% for
validation, and 5% for the test, exactly in each source. The six endgames have 416 to 418
starts each. No placement, position, or history occurs in two splits, and no game passes
through the final position of an evaluation opening. 70 classical games were rejected
because they were truncated. The files take 136.8 bytes per start. Starts from the same
game are related, so 4,000 classical starts are far fewer than 4,000 independent samples.
The two validation and two test families are a small basis for claims about openings.

Classical games are played with fixed nodes, so the content should not depend on the
machine. This was only checked on one.

## Agents as engines

A trained agent becomes a file that the UCI engine `rinchess-agent` plays, so that it can meet other
engines:

```sh
uv run --locked --group onnx python examples/export_agent.py results/runs/first \
    --completed 50 --agents alpha1 beta1
cargo build --release -p rinchess-inference --features runtime
../target/release/rinchess-agent results/agents/first/alpha1-G50.onnx
```

`--completed` is a number of completed generations at which the run exported its agents: a multiple of
10, and with an evaluation also 0 and multiples of 25. The first agent of a design takes up to half a minute,
and each other one about a second. Every file is compared with PyTorch before it is written.

The packages of the group `onnx` are needed for this and nothing else. The tests of the whole way need the
engine too:

```sh
RINCHESS_AGENT=../target/release/rinchess-agent \
    uv run --locked --group onnx pytest tests/test_inference_engine.py
```

[The architecture of the engine](../crates/rinchess-inference/ARCHITECTURE.md) defines the files.

## Random play

```sh
uv run --locked python examples/rollouts.py                                  # 256 slots
uv run --locked python examples/rollouts.py --dataset datasets/starts-10k --episodes 4096
```

4,096 episodes per source, at most 200 plies, `auto` claims, seed 0:

| Start | Truncated, 95% interval | Checkmate | Stalemate | Dead position | Threefold | Fifty moves |
|---|---:|---:|---:|---:|---:|---:|
| standard | 87.7% [86.6, 88.6] | 459 | 37 | 6 | 3 | 0 |
| synthetic | 1.2% [0.9, 1.6] | 38 | 78 | 3,050 | 56 | 824 |
| random | 83.6% [82.5, 84.7] | 458 | 68 | 125 | 13 | 6 |
| classical | 79.5% [78.2, 80.7] | 506 | 106 | 187 | 22 | 20 |

The intervals treat episodes as independent, although starts are drawn with replacement
and several come from one game. It is unknown whether the synthetic positions can occur in
a game. Their numbers describe the generator.

## CPU and accelerators

```sh
uv run --locked python examples/device_check.py                  # all devices found
uv run --locked python examples/device_check.py --require mps    # fails without MPS
uv run --locked python examples/numerics_check.py                # FP32, clipping, broken numbers
uv run --locked pytest tests/test_tensors.py
```

The check performs one update of a disposable network on real observations with typical
operations, on each device, and compares it with the CPU. The loss may
differ by 1e-5 and each gradient by 1e-3 of its largest element. The unmodified
`nn.Linear` is checked separately: its output and the gradients of input, weight, and bias
may differ by 1e-4, for 1 to 256 rows. Numbers that are not finite always fail. Moving
unsupported operations to the CPU silently (`PYTORCH_ENABLE_MPS_FALLBACK`) is disabled.

> **Defect found.** With PyTorch 2.16.0 on the virtual GPU of a macOS 26.6 guest,
> `nn.Linear` on `mps` ignores its bias for batches larger than 1, without any error.
> `F.linear(x, weight) + bias` is correct, and so are all other operations that were
> checked, including the gradients of `nn.Linear`. The check reports the defect and fails.
> The test expects a failure only in virtual Macs, only for more than one row, and only if
> the output lacks exactly the bias and all gradients are correct. The networks passed on a
> physical Mac, see below, so the defect did not show there. **Run the check on the machine
> that will train before trusting any result from `mps`.**

### The networks

```sh
uv run --locked python examples/model_check.py                   # all devices found
uv run --locked python examples/model_check.py --require mps     # fails without MPS
uv run --locked pytest tests/test_model_devices.py
```

This compares all values and all gradients of seven networks with the CPU, for equal
parameters and boards. Each number may differ by `1e-4 + 1e-3 · |expected|`. The biases of
the networks are random. In a new network they are 0, so a device that ignores them would
pass: with `nn.Linear` as described above, a new `tiny` network differs by 1.5e-6, but one
with other biases by 2.1. Where the defect is found, the check is repeated with biases that
are added separately, to see whether anything else is wrong, and fails in any case.

Inputs take two ways to the device: prepared on the CPU and then moved, or prepared there with
`prepare(observation, config, device, ...)`, as in training. The program compares the values and
gradients of both with the CPU. It also compares every prepared tensor: pieces, masks, and
indices must be equal, and scaled relations may differ by 1e-6.

| Machine | `nn.Linear` as it is | Biases added separately |
|---|---|---|
| **Physical** Apple M5, 16 GB | **all seven networks pass**, at most 1.4% of what is allowed | not needed |
| Virtual M4 Pro | fails, because the bias is ignored | all seven pass, at most 1.5% |

The physical result was reported by the owner of the repository, who ran the check there. The
details below are from the virtual Mac, where the check fails as it should: with
`nn.Linear`, values differ by up to 1.1 and gradients by up to 39. With biases added
separately, the largest differences of all seven networks on both ways are 2.7e-6 for values and
6.0e-6 for gradients, at most 1.5% of what is allowed. All tensors that `prepare` makes on `mps`
are identical to those of the CPU. So nothing but the known defect was found.

## Benchmarks

```sh
cargo bench -p rinchess-rl                                                     # native
uv run --locked python benchmarks/bench.py --dataset datasets/starts-10k       # Python
uv run --locked python benchmarks/model_bench.py --device cpu                  # networks
uv run --locked python benchmarks/model_bench.py --device mps
uv run --locked python benchmarks/learner_bench.py --device cpu                # one update
uv run --locked python benchmarks/update_bench.py --quick                      # ways to compute it
uv run --locked python benchmarks/parallel_bench.py --device mps               # several learners at once
uv run --locked python benchmarks/replay_bench.py --quick                      # replay
uv run --locked python benchmarks/generation_bench.py --quick --device mps     # a whole generation
```

**All numbers below were measured on a virtual machine**, not on physical hardware.
[LEARNING.md](LEARNING.md) contains times of an update on a physical Mac, and [COLAB.md](COLAB.md)
explains how to compare devices and to estimate costs. The times of the
replay memory are in [REPLAY.md](REPLAY.md), also from the virtual machine.

The first two take less than a minute each, the last two several minutes; `--only sizes`,
`memory`, or `ablations` runs one part. `--memory-limit` (in GiB) is a prediction and **no hard
limit**: `sizes` skips a batch if the last one of the same preset suggests that it would need
more, but nothing stops a measurement that needs more than predicted. After a batch ran out of
memory, larger ones of the same preset and kind of boards are skipped too. Everything else is
still measured, and the program ends with the original errors and fails. The numbers below are medians in microseconds with the
quartiles in brackets, from release builds on a macOS virtual machine with 4 cores of an
Apple M4 Pro and 6 GB of memory, Python 3.13, NumPy 2.5.5, and PyTorch 2.16.0. Other
programs were running (load about 2). Expect other numbers on other machines.

### Native parts

Criterion's estimates of the time per batch in µs, H = 8. Entering the thread pool is included.

| B | step, 1 thread | step, 4 threads | observe, 1 thread | observe, 4 threads | relations, 1 thread | relations, 4 threads |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.3 | 1.2 | 0.3 | 0.2 | 10.5 | 10.9 |
| 16 | 15.3 | 15.8 | 2.3 | 2.2 | 47.6 | 54.0 |
| 64 | 55.8 | 38.7 | 10.9 | 20.8 | 149 | 69.3 |
| 128 | 99.8 | 51.6 | 22.9 | 22.7 | 274 | 116 |
| 256 | 190 | 80.4 | 44.8 | 37.6 | 542 | 195 |
| 512 | 378 | 139 | 80.2 | 50.8 | 1,035 | 351 |
| 1024 | 756 | 247 | 163 | 88.4 | 2,094 | 641 |

For one middlegame position, generating the legal moves takes 49 ns, the sorted and encoded
actions 353 ns (`auto`) or 364 ns (`explicit`), and playing and undoing a move 39 ns.

### `VectorChessEnv.step` with the observation of all slots, H = 8, in µs

| B | 1 thread | per second | 4 threads | per second | `observe` alone, 4 threads |
|---:|---:|---:|---:|---:|---:|
| 1 | 5.0 [4.8, 5.2] | 201,661 | 5.0 [4.7, 5.2] | 201,698 | 2.4 [2.4, 2.4] |
| 16 | 18.3 [17.5, 19.5] | 872,739 | 18.2 [17.3, 19.4] | 880,725 | 4.5 [4.5, 4.6] |
| 64 | 62.1 [59.8, 65.4] | 1,029,841 | 61.6 [48.6, 73.2] | 1,038,537 | 19.3 [16.8, 23.2] |
| 128 | 119 [113, 124] | 1,077,327 | 93.0 [78.4, 105.0] | 1,376,041 | 28.8 [24.9, 35.0] |
| 256 | 237 [224, 250] | 1,078,746 | 129 [115, 146] | 1,990,607 | 43.0 [31.1, 50.3] |
| 512 | 450 [424, 479] | 1,138,514 | 202 [182, 228] | 2,534,126 | 58.5 [43.3, 67.3] |
| 1024 | 900 [853, 955] | 1,137,252 | 341 [319, 372] | 3,002,571 | 88.7 [76.5, 102.7] |

### 256 games, one thread, in µs

| one call per game, without arrays | one call per batch, with arrays |
|---:|---:|
| 484 [389, 531] | 216 [195, 227] |

### `pair_features`, 4 threads, in µs

| B | tokens | geometry | attacks | geometry+attacks | full | full, 1 thread | full, MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 12.2 [9.9, 15.0] | 12.1 [9.9, 14.8] | 12.4 [10.0, 15.2] | 17.4 [14.8, 20.0] | 0.01 |
| 16 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 58.6 [55.8, 61.7] | 58.1 [56.3, 60.8] | 58.3 [57.1, 60.6] | 51.8 [49.3, 53.7] | 0.12 |
| 64 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 77.7 [61.8, 91.6] | 77.7 [60.6, 90.9] | 78.8 [62.9, 92.7] | 150 [145, 157] | 0.50 |
| 128 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 127 [116, 136] | 128 [117, 138] | 127 [114, 136] | 285 [276, 297] | 1.00 |
| 256 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 212 [204, 224] | 211 [204, 223] | 210 [203, 220] | 546 [533, 559] | 2.00 |
| 512 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 394 [371, 430] | 381 [368, 404] | 380 [369, 400] | 1,137 [1,113, 1,162] | 4.00 |
| 1024 | 0.5 [0.5, 0.5] | 0.5 [0.5, 0.5] | 708 [696, 729] | 703 [689, 721] | 704 [692, 723] | 2,171 [2,130, 2,287] | 8.00 |

### Starts from a dataset, 4 threads, in µs

| B | `sample` | `reset_from` with replay and observation |
|---:|---:|---:|
| 1 | 0.8 [0.8, 0.9] | 16.8 [13.8, 20.8] |
| 16 | 0.9 [0.9, 0.9] | 52.4 [50.6, 54.7] |
| 64 | 1.0 [1.0, 1.0] | 104 [97, 116] |
| 128 | 1.2 [1.2, 1.2] | 152 [141, 167] |
| 256 | 1.5 [1.4, 1.5] | 295 [278, 323] |
| 512 | 2.1 [2.0, 2.1] | 597 [574, 637] |
| 1024 | 3.3 [3.3, 3.3] | 1,198 [1,154, 1,257] |

10000 starts: 1,367,722 bytes in shards (136.8 per start), about 2,802,925 bytes in memory, opened and verified in 33 ms.

### To PyTorch, synchronized, in µs

| B | `from_numpy` for 10 arrays | `model_inputs`, cpu | `pair_channels`, cpu | `model_inputs`, mps | `pair_channels`, mps |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.0 [3.0, 3.0] | 8.6 [8.5, 8.8] | 123 [119, 130] | 3,209 [3,078, 3,911] | 2,479 [2,404, 2,750] |
| 16 | 3.1 [3.0, 3.2] | 10.1 [10.0, 10.3] | 917 [894, 947] | 3,070 [2,979, 3,452] | 2,873 [2,383, 3,012] |
| 64 | 3.1 [3.0, 3.3] | 14.9 [14.8, 15.0] | 1,319 [1,289, 1,367] | 3,124 [3,000, 3,346] | 2,841 [2,726, 3,560] |
| 128 | 3.0 [3.0, 3.1] | 51.4 [45.7, 54.9] | 1,853 [1,809, 1,917] | 3,058 [2,961, 3,495] | 3,351 [3,122, 3,733] |
| 256 | 3.1 [3.0, 3.2] | 61.5 [57.0, 64.5] | 3,084 [2,764, 3,911] | 3,071 [2,882, 3,528] | 4,318 [4,207, 4,652] |
| 512 | 3.0 [3.0, 3.0] | 80.7 [76.2, 83.6] | not measured | 3,204 [3,117, 3,635] | not measured |
| 1024 | 3.0 [3.0, 3.0] | 251 [241, 263] | not measured | 3,629 [3,534, 4,185] | not measured |

Not measured: cuda, which is not available.

### Memory after 100 steps, H = 8

| B | added peak resident memory, MiB | one observation, KiB | mean actions |
|---:|---:|---:|---:|
| 1 | 0.7 | 1 | 50.0 |
| 64 | 2.2 | 59 | 33.2 |
| 256 | 6.5 | 240 | 31.4 |
| 1024 | 22.4 | 1,006 | 30.9 |

### Estimated size of 200,000 transitions with 30.9 actions per state

| layout | bytes each | MiB |
|---:|---:|---:|
| moves only: replay the prefix to rebuild a state | 11 | 2.1 |
| one board per state, shared by H frames and the next state | 84 | 16.0 |
| the same with the legal actions of each state | 241 | 46.0 |
| independent rows with H = 8 for state and next state | 1369 | 261.1 |
| for comparison: attacks and between, both states | 16384 | 3,125 |

A full batch of 256 boards needs 2 MiB of attack and ray features but 72 MiB as dense `float32`
channels, which is why relations should not be stored. The replay sizes are arithmetic: board 64
bytes, context 11 (one byte each), move 2, five bytes per legal action, and 9 for the action number,
actor, reward, end, and episode. Rows of the first three layouts find the next state in the next row.

Transfers to `mps` include two synchronizations and cost about 3 ms on this virtual GPU, whatever
the size.

### The networks, on the virtual machine

Medians in milliseconds with the quartiles in brackets, FP32, H = 8, seed 0, three warm-up
repetitions, then 0.3 to 0.5 s and at least 5 repetitions for each number, each row in its own
process. Measured on a **virtual machine** with 4 cores of an Apple M4 Pro and 6 GB of
memory, macOS 26.6.2, Python 3.13.17, NumPy 2.5.5, PyTorch 2.16.0 with 4 threads, load about
2 to 3. **These are not numbers for a Mac with 24 GB and its real GPU**, which have to be
measured there. The batches on `mps` and the ablations were measured in a later run than the
rest, in which the CPU was slower: 12% for inference with the default. So compare variants only within one table. On the
virtual GPU, `nn.Linear` ignores its bias, so the times for `mps` are
those of a slightly wrong computation.

"Forward + backward" contains no optimizer. "Peak RSS" is the largest resident memory of the
process, including Python and PyTorch. "Device snapshot" is what the driver holds after the
measurements; it contains a reserve of about 1 GiB and is no peak, which `mps` does not
report. "Kept for backward" is what live tensors add during one forward pass.

#### Batches on the CPU, virtual machine

| preset | boards | B | P | M | adapter, ms | inference, ms | boards/s | forward + backward, ms | boards/s | peak RSS, MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | mixed | 1 | 20 | 50 | 0.3 [0.3, 0.3] | 8.1 [7.7, 8.3] | 123 | 22.6 [21.8, 26.6] | 44 | 237 |
| tiny | mixed | 8 | 32 | 50 | 0.7 [0.7, 0.7] | 21.4 [20.7, 22.2] | 374 | 57.2 [57.2, 58.1] | 140 | 293 |
| tiny | mixed | 32 | 32 | 50 | 2.0 [2.0, 2.2] | 47.7 [47.4, 49.9] | 671 | 143 [138, 143] | 225 | 485 |
| tiny | mixed | 64 | 32 | 51 | 3.0 [2.9, 3.1] | 82.9 [80.8, 84.0] | 772 | 237 [235, 242] | 270 | 742 |
| tiny | mixed | 128 | 32 | 51 | 4.7 [4.6, 5.0] | 146 [142, 148] | 875 | 447 [443, 452] | 287 | 1,257 |
| tiny | mixed | 256 | 32 | 53 | 7.8 [7.5, 8.4] | 275 [269, 280] | 932 | 860 [858, 870] | 298 | 2,289 |
| small | mixed | 1 | 20 | 50 | 0.3 [0.3, 0.3] | 18.5 [18.1, 18.7] | 54 | 51.5 [50.7, 52.0] | 19 | 281 |
| small | mixed | 8 | 32 | 50 | 0.7 [0.7, 0.8] | 49.6 [49.4, 49.8] | 161 | 144 [141, 145] | 55 | 439 |
| small | mixed | 32 | 32 | 50 | 2.1 [2.0, 2.2] | 120 [119, 122] | 267 | 352 [346, 354] | 91 | 995 |
| small | mixed | 64 | 32 | 51 | 2.9 [2.8, 3.1] | 200 [197, 202] | 321 | 698 [670, 730] | 92 | 1,748 |
| small | mixed | 128 | 32 | 51 | 4.8 [4.7, 5.2] | 426 [389, 469] | 301 | 1,278 [1,265, 1,297] | 100 | 3,217 |
| small | mixed | 256 | skipped, about 5.8 GiB expected |  |  |  |  |  |  |  |
| tiny | opening | 32 | 32 | 43 | 2.0 [1.9, 2.2] | 48.1 [47.5, 49.7] | 665 | 138 [135, 140] | 232 | 483 |
| tiny | endgame | 32 | 5 | 28 | 1.5 [1.5, 1.6] | 18.5 [17.7, 19.1] | 1,734 | 56.5 [56.0, 57.2] | 567 | 310 |
| small | opening | 32 | 32 | 43 | 2.0 [2.0, 2.2] | 116 [115, 117] | 275 | 350 [343, 350] | 91 | 988 |
| small | endgame | 32 | 5 | 28 | 1.5 [1.5, 1.6] | 41.0 [40.3, 41.9] | 781 | 133 [128, 135] | 240 | 464 |
| base | mixed | 1 | 20 | 50 | 0.3 [0.3, 0.3] | 25.2 [24.9, 25.6] | 40 | 72.4 [71.9, 72.6] | 14 | 458 |
| base | mixed | 8 | 32 | 50 | 0.7 [0.7, 0.7] | 80.4 [77.8, 82.5] | 100 | 268 [264, 288] | 30 | 768 |

#### Batches on `mps`, virtual machine

| preset | boards | B | P | M | adapter, ms | inference, ms | boards/s | forward + backward, ms | boards/s | peak RSS, MiB | device snapshot, MiB | kept for backward, MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | mixed | 1 | 20 | 50 | 7.7 [7.3, 8.5] | 10.2 [9.0, 11.4] | 98 | 98.6 [92.1, 103.7] | 10 | 434 | 20 | 4 |
| tiny | mixed | 8 | 32 | 50 | 9.3 [8.6, 10.0] | 8.0 [7.5, 8.4] | 1,006 | 103 [98, 108] | 78 | 440 | 1,124 | 46 |
| tiny | mixed | 32 | 32 | 50 | 11.0 [9.2, 14.0] | 16.7 [16.5, 17.0] | 1,915 | 106 [104, 115] | 301 | 443 | 1,254 | 182 |
| tiny | mixed | 64 | 32 | 51 | 10.2 [9.6, 11.7] | 31.3 [31.0, 32.1] | 2,044 | 118 [117, 118] | 544 | 449 | 1,206 | 364 |
| tiny | mixed | 128 | 32 | 51 | 12.8 [12.4, 13.2] | 60.6 [60.1, 61.0] | 2,113 | 226 [226, 227] | 565 | 461 | 2,296 | 726 |
| tiny | mixed | 256 | 32 | 53 | 17.9 [17.1, 18.8] | 120 [119, 123] | 2,139 | 1,573 [1,468, 1,738] | 163 | 407 | 4,372 | 1,456 |
| small | mixed | 1 | 20 | 50 | 8.1 [7.3, 8.8] | 16.3 [16.0, 16.9] | 61 | 193 [188, 207] | 5 | 447 | 68 | 14 |
| small | mixed | 8 | 32 | 50 | 9.7 [9.0, 10.0] | 16.0 [15.2, 16.9] | 499 | 206 [202, 210] | 39 | 460 | 1,244 | 165 |
| small | mixed | 32 | 32 | 50 | 10.3 [9.2, 13.2] | 33.2 [33.0, 33.5] | 964 | 196 [187, 202] | 163 | 459 | 1,774 | 660 |
| small | mixed | 64 | 32 | 51 | 10.6 [10.1, 13.9] | 68.6 [68.3, 68.7] | 933 | 489 [487, 492] | 131 | 465 | 2,526 | 1,311 |
| small | mixed | 128 | 32 | 51 | 18.8 [15.7, 24.7] | 134 [133, 135] | 953 | 2,072 [1,667, 2,315] | 62 | 468 | 4,556 | 2,617 |
| small | mixed | 256 | skipped, about 5.1 GiB expected |  |  |  |  |  |  |  |  |  |
| tiny | opening | 32 | 32 | 43 | 8.8 [8.0, 12.4] | 16.5 [16.3, 16.7] | 1,944 | 120 [112, 128] | 267 | 443 | 1,254 | 181 |
| tiny | endgame | 32 | 5 | 28 | 9.0 [8.4, 9.9] | 7.8 [7.4, 8.2] | 4,110 | 100.0 [98.1, 103.4] | 320 | 442 | 108 | 50 |
| small | opening | 32 | 32 | 43 | 9.9 [9.2, 12.9] | 33.0 [32.7, 33.2] | 969 | 226 [204, 235] | 141 | 451 | 1,774 | 654 |
| small | endgame | 32 | 5 | 28 | 8.9 [8.5, 9.5] | 14.8 [14.1, 15.5] | 2,159 | 193 [185, 205] | 166 | 451 | 260 | 181 |
| base | mixed | 1 | 20 | 50 | 6.8 [6.6, 7.5] | 17.8 [16.9, 18.6] | 56 | 225 [218, 229] | 4 | 538 | 276 | 34 |
| base | mixed | 8 | 32 | 50 | 9.1 [8.5, 9.4] | 20.3 [19.8, 20.9] | 394 | 265 [258, 272] | 30 | 537 | 1,588 | 403 |

Tiny with 256 boards and Small with 128 are at the limit of this machine: in an earlier run both ran
out of memory, and here forward + backward takes 7 and 4 times as long as for half the batch.

#### Ways to save memory, Small, B = 32, virtual machine

| variant | CPU inference, ms | CPU forward + backward, ms | CPU peak RSS, MiB | MPS inference, ms | MPS forward + backward, ms | MPS device snapshot, MiB | MPS kept for backward, MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 121 [120, 123] | 370 [360, 383] | 995 | 33.7 [33.6, 33.9] | 201 [197, 206] | 1,774 | 660 |
| action_chunk=8 | 142 [140, 151] | 420 [413, 422] | 1,019 | 60.3 [59.3, 61.0] | 226 [224, 228] | 806 | 657 |
| checkpoint | 121 [118, 121] | 532 [511, 541] | 526 | 34.0 [33.5, 34.3] | 240 [232, 241] | 1,214 | 63 |
| pooled edges | 111 [105, 128] | 333 [328, 344] | 975 | 32.1 [32.0, 32.5] | 192 [190, 196] | 750 | 636 |

#### Ablations, Small, B = 32, in ms, virtual machine

"Operations" are multiplications and additions in matrix products, counted and not timed.
Percentages compare with the default. Variants that equal the default are left out.

| variant | parameters | 10⁹ operations, forward | CPU inference | CPU forward + backward | MPS inference | MPS forward + backward |
|---:|---:|---:|---:|---:|---:|---:|
| default | 5,305,254 | 12.57 (100%) | 134 [130, 138] | 465 [416, 558] | 33.9 [33.5, 35.2] | 205 [203, 237] |
| A0/squares | 2,350,402 | 3.82 (30%) | 26.5 [25.8, 27.3] | 86.0 [85.3, 86.5] | 7.4 [7.2, 7.8] | 72.4 [71.7, 74.0] |
| A1/pieces-and-space | 4,774,582 | 8.44 (67%) | 57.7 [56.7, 58.8] | 182 [181, 186] | 18.6 [16.7, 19.4] | 174 [168, 201] |
| A1/pieces-and-space-softmax | 4,656,298 | 7.94 (63%) | 50.7 [48.7, 55.6] | 163 [158, 186] | 13.1 [13.0, 13.3] | 127 [123, 130] |
| A2/bias-off | 5,151,074 | 9.32 (74%) | 57.9 [55.7, 67.0] | 187 [178, 191] | 11.1 [11.0, 11.7] | 157 [150, 164] |
| A2/tokens | 5,146,082 | 9.28 (74%) | 52.6 [50.9, 56.9] | 157 [156, 165] | 12.8 [12.0, 13.8] | 185 [178, 207] |
| A2/geometry | 5,153,702 | 9.58 (76%) | 74.2 [72.0, 76.0] | 238 [227, 279] | 17.2 [17.1, 17.4] | 171 [168, 182] |
| A2/attacks | 5,146,334 | 9.30 (74%) | 69.2 [67.3, 75.3] | 206 [197, 211] | 13.8 [13.7, 14.2] | 167 [165, 196] |
| A2/geometry+attacks | 5,153,918 | 9.60 (76%) | 68.5 [68.1, 71.8] | 204 [199, 212] | 16.6 [16.5, 16.8] | 213 [173, 250] |
| A2/full | 5,154,998 | 9.71 (77%) | 67.5 [65.1, 70.8] | 214 [208, 232] | 18.0 [17.0, 18.8] | 171 [162, 180] |
| A3/no-edges | 5,154,998 | 9.71 (77%) | 77.6 [74.8, 79.0] | 218 [210, 220] | 18.4 [17.9, 18.8] | 157 [150, 158] |
| A3/nodes | 5,270,694 | 11.81 (94%) | 117 [105, 119] | 351 [336, 386] | 29.1 [28.8, 29.3] | 203 [180, 214] |
| A4/nodes | 5,270,694 | 11.81 (94%) | 98.7 [98.4, 102.8] | 374 [364, 383] | 28.4 [28.1, 28.7] | 202 [191, 207] |
| A4/nodes+composition | 5,275,590 | 12.32 (98%) | 115 [113, 119] | 368 [347, 386] | 30.2 [30.1, 30.5] | 192 [185, 195] |
| A5/reads | 4,726,086 | 11.61 (92%) | 111 [111, 120] | 368 [351, 386] | 29.0 [28.8, 29.2] | 162 [155, 168] |
| A6/K=1 | 5,304,870 | 12.01 (96%) | 123 [119, 131] | 441 [418, 491] | 28.0 [27.8, 28.3] | 211 [203, 216] |
| A6/K=8 | 5,305,766 | 13.32 (106%) | 142 [142, 149] | 452 [435, 459] | 40.1 [39.5, 40.2] | 206 [198, 209] |
| A7/file+rank | 5,300,262 | 12.53 (100%) | 133 [127, 134] | 424 [403, 443] | 33.2 [32.9, 33.8] | 211 [205, 229] |
| A8/unified | 5,367,618 | 12.79 (102%) | 140 [140, 152] | 393 [385, 408] | 33.5 [33.3, 33.6] | 204 [197, 211] |
| A8/separate | 5,242,890 | 12.35 (98%) | 127 [121, 129] | 394 [383, 401] | 32.9 [32.6, 33.1] | 201 [190, 207] |
| A9/softmax | 5,186,970 | 12.07 (96%) | 116 [113, 118] | 373 [357, 384] | 30.2 [30.0, 30.5] | 196 [190, 203] |
| A10/direct | 4,906,214 | 10.69 (85%) | 111 [109, 114] | 347 [334, 421] | 30.9 [30.7, 31.2] | 185 [178, 203] |
| A10/relational-pooled-edges | 5,305,254 | 12.04 (96%) | 120 [114, 149] | 377 [356, 409] | 32.3 [31.7, 35.8] | 240 [226, 260] |
| A11/standard | 5,238,565 | 12.56 (100%) | 134 [129, 137] | 389 [386, 396] | 33.4 [33.1, 33.7] | 198 [189, 208] |

#### What limits the batch, virtual machine

- What is kept for the backward pass grows linearly with the batch: about 20 MiB for each
  board with Small and 5.7 MiB with Tiny. Boards with fewer pieces need much less: endgames
  with 5 pieces keep 181 MiB instead of 660 MiB at B = 32, though they have fewer actions too.
- `checkpoint` keeps a tenth (63 MiB) for 1.2 to 1.5 times the time. It is the way to
  larger batches.
- `action_chunk=8` and pooled pairs hardly change what is kept, but the snapshot falls from 1.8
  to 0.8 GiB. The logits from every action to all pairs are large, but temporary. In chunks,
  inference takes 1.2 times as long on the CPU and 1.8 times on `mps`.
- States of pairs cost more time than their operations suggest: without them (A3) inference
  takes a little more than half as long, with 77% of the operations.
- Without the gated sum, A1 has 6% fewer operations and is still twice as large as A0. Its inference
  takes 1.9 times as long as A0 on the CPU and 1.8 times on `mps`.
- Up to B = 32, forward + backward on `mps` takes about the same time for any batch, so up to
  B = 8 the CPU is faster.

## Development

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

| Path | Content |
|---|---|
| `python/rinchess_rl/` | the package; `_native.pyi` describes the extension |
| `python/rinchess_rl/model/` | the networks, see [ARCHITECTURE.md](ARCHITECTURE.md) |
| `python/rinchess_rl/learning/` | the learner, see [LEARNING.md](LEARNING.md) |
| `python/rinchess_rl/replay/` | replay memories and starts, see [REPLAY.md](REPLAY.md) |
| `python/rinchess_rl/population/` | the agents and their generations, see [POPULATION.md](POPULATION.md) |
| `python/rinchess_rl/checkpoint/` | runs that survive their process, see [CHECKPOINTS.md](CHECKPOINTS.md) |
| `python/rinchess_rl/inference/` | trained agents as files for the engine, see [its architecture](../crates/rinchess-inference/ARCHITECTURE.md) |
| `python/rinchess_rl/evaluation/` | games that compare the agents, see [EVALUATION.md](EVALUATION.md) |
| `configs/` | datasets and opening families for training |
| `examples/` | random play, exact small games, and the checks of devices |
| `benchmarks/` | measurements |
| `notebooks/` | the notebook for Google Colab, see [COLAB.md](COLAB.md) |
| `tests/` | among others, a comparison with python-chess, which is only used there |

To remove everything that these commands created:

```sh
rm -rf .venv dist datasets python/rinchess_rl/_native*.so .pytest_cache .mypy_cache .ruff_cache
```

Developed and tested on macOS on Apple silicon. An independent review found
that the test of A6 with K = 1 failed on Linux with PyTorch 2.16.0+cpu, because of rounding. That test
was changed since and has not been run on Linux again. CUDA is untested: [COLAB.md](COLAB.md) says how to
check it, and what to do on Google Colab.
