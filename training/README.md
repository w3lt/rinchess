# `rinchess_rl`: chess environments for PyTorch

Python access to the learning environment of RinChess: hundreds of games per call, with
the rules of `rinchess-core`, as NumPy arrays that PyTorch can use without copying. The
exact meaning of episodes, arrays, and datasets is defined in
[the architecture document](../crates/rinchess-rl/ARCHITECTURE.md).

There is no model and no training here yet.

## Setup

Needed are stable Rust and [uv](https://docs.astral.sh/uv/), which provides Python 3.13.
Python 3.12 is allowed too. Everything stays in `training/.venv`; nothing is installed
globally. All commands are run in `training/`.

```sh
uv sync --locked                                     # Python, NumPy, PyTorch, tools
uv run --locked maturin develop --release --uv       # builds and installs the extension
uv run --locked pytest                               # about half a minute
```

Run the second command again after changes to Rust code and after every `uv sync`, which
removes the extension.

PyTorch is optional. Only `rinchess_rl.tensors` imports it. For an installation without it
and without all tools, build a wheel, because `maturin develop` would install them again:

```sh
uv sync --locked --no-dev
uvx maturin@1.17.0 build --release --out dist
uv pip install --no-deps dist/*.whl
```

On Linux, the locked PyTorch is the CPU version.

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
uv run --locked pytest tests/test_tensors.py
```

The check performs one update of a disposable network on real observations with every
operation the next phase needs, on each device, and compares it with the CPU. The loss may
differ by 1e-5 and each gradient by 1e-3 of its largest element. The unmodified
`nn.Linear` is checked separately: its output and the gradients of input, weight, and bias
may differ by 1e-4, for 1 to 256 rows. Numbers that are not finite always fail. Moving
unsupported operations to the CPU silently (`PYTORCH_ENABLE_MPS_FALLBACK`) is disabled.

> **Defect found.** With PyTorch 2.16.0 on the virtual GPU of a macOS 26.6 guest,
> `nn.Linear` on `mps` ignores its bias for batches larger than 1, without any error.
> `F.linear(x, weight) + bias` is correct, and so are all other operations that were
> checked, including the gradients of `nn.Linear`. The check reports the defect and fails.
> The test expects a failure only in virtual Macs, only for more than one row, and only if
> the output lacks exactly the bias and all gradients are correct. It is unknown whether
> real Macs are affected. **Run the check on the machine that will train before trusting
> any result from `mps`.**

## Benchmarks

```sh
cargo bench -p rinchess-rl                                                     # native
uv run --locked python benchmarks/bench.py --dataset datasets/starts-10k       # Python
```

Each takes less than a minute. The numbers below are medians in microseconds with the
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

## Development

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
```

| Path | Content |
|---|---|
| `python/rinchess_rl/` | the package; `_native.pyi` describes the extension |
| `configs/` | datasets and opening families for training |
| `examples/` | random play and the device check |
| `benchmarks/` | measurements |
| `tests/` | among others, a comparison with python-chess, which is only used there |

To remove everything that these commands created:

```sh
rm -rf .venv dist datasets python/rinchess_rl/_native*.so .pytest_cache .mypy_cache .ruff_cache
```

Tested on macOS on Apple silicon only. Linux on x86-64 and CUDA are untested.
