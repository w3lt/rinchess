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
differ by 1e-5 and each gradient by 1e-3 of its largest element. Moving unsupported
operations to the CPU silently (`PYTORCH_ENABLE_MPS_FALLBACK`) is disabled.

> **Defect found.** With PyTorch 2.16.0 on the virtual GPU of a macOS 26.6 guest,
> `nn.Linear` on `mps` ignores its bias for batches larger than 1, without any error.
> `F.linear(x, weight) + bias` is correct, and so are all other operations that were
> checked. The check reports the defect and fails; the test expects it in virtual machines
> only. It is unknown whether real Macs are affected. **Run the check on the machine that
> will train before trusting any result from `mps`.**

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
| `tests/` | among others, a comparison with python-chess, which is only used there |

To remove everything that these commands created:

```sh
rm -rf .venv dist datasets python/rinchess_rl/_native*.so .pytest_cache .mypy_cache .ruff_cache
```

Tested on macOS on Apple silicon only. Linux on x86-64 and CUDA are untested.
