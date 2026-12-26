# The learner in `rinchess_rl.learning`

This document defines how one network learns from transitions: what it may see, its targets,
the order of an update, and what happens when a number breaks. The networks are defined in
[ARCHITECTURE.md](ARCHITECTURE.md), the transitions in
[the contract](../crates/rinchess-rl/ARCHITECTURE.md).

This is phase IV-C.1. There is one learner and nothing that feeds it: no replay buffer, no
exploration, no population, and no training run. **No network was trained to play chess.**

| Module | Responsibility |
|---|---|
| `agent` | a network with its input policy, and files that contain both |
| `targets` | one-step targets, knows neither chess nor networks |
| `learner` | configuration, batches, the update, and failures |
| `transitions` | from a step of the environment to a batch, and values by color |

## What an agent sees

`Agent` applies its `InputPolicy` in `forward` and `evaluate`, so training, play, and
evaluation cannot differ. The policy replaces `side_to_move` by 0. It enters the network as
one number of a linear layer, so 0 means that it adds nothing.

Without this, the function "+c if White is to move, −c if Black is" satisfies every target of
a game that goes on, and only the few rows that end a game contradict it.

The policy is stored as `{"version": 1, "side_to_move": "hidden"}` in files of `save_agent`.
`load_model` refuses these files, because it would lose the policy, and `load_agent` refuses
files without one. `ModelConfig`, `prepare`, the tensor contract, and files of phase IV-B are
unchanged. `side_to_move="visible"` is phase IV-B.

### Audit of absolute colors

A game with exchanged colors, reflected ranks, and the same history is the same game for its
players. The test plays 30 such pairs of random games side by side, with castling, en passant,
promotions, repetitions, and both kinds of claims, and compares everything a network sees.

| Input | Reveals the color? |
|---|---|
| `side_to_move` | **yes**, therefore hidden |
| pieces and history | no: own and opposing pieces, seen by the player who is to move *now* |
| castling rights, en passant target, squares of actions | no: relative and reflected |
| clocks, repetitions, claims, `history_valid` | no: equal in both games |
| the order and number of actions | no: sorted by reflected squares |
| relations of pairs | no: computed from the reflected pieces |
| `generation`, `actor`, `reason` | not inputs of a network |

Values of all pairs are equal to the last bit. One correlation remains and is no error: White
moves first, so the initial position and its number of earlier positions belong to White in
every ordinary game. The player sees a position there and not a color.

`mean_by_color` averages values for each color as a diagnostic. It reads the true color from
the observation and not from what the agent sees.

## Targets

```text
y = clamp(reward, −1, 1)                                             if terminated
y = clamp(reward − target(next)[argmax over legal a of online(next)[a]], −1, 1)   otherwise
loss = mean of Huber(online(current)[played] − y), delta = 1
```

- The minus sign is there because the opponent moves next. There is no discount, no reward
  along the way, and no option for either.
- Both networks belong to the learner and value the positions of both players.
- A cutoff is a row like any other. Its successor is the last observation before the reset.
- Of equal legal actions the one with the lowest index is chosen, on every device. That is the
  order of the tensor contract, so moves come before claims.
- All legal values must be finite, of current states and of successors, not only the played or
  chosen ones: the loss would not show the others. Padding may be anything. Predictions are not
  clamped.
- If all rows are terminated, no successor is evaluated.

`TransitionBatch` rejects contradictions: rows that are terminated and truncated, illegal
actions, rewards of games that go on, and missing successors. `ChessTransitions` also compares
each action with the five numbers that were recorded for it.

## One update

| Setting | Value |
|---|---|
| Optimizer | AdamW, betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, one group with all trainable parameters |
| Rate of update `u` | `3e-5 + (u − 1) / 499 · 2.7e-4` up to `u = 500`, then `3e-4` |
| Largest norm of all gradients | 1 |
| Target network | `0.995 · target + 0.005 · online` after each step; buffers of integers are copied |

1. Clear the gradients and compute targets, loss, and gradients.
2. Measure the norm, set the rate, clip.
3. Step, and check that all parameters and moments are finite.
4. Move the target network and count the update.

| What breaks | Error | The learner afterwards |
|---|---|---|
| a legal value of a current state or a successor, the loss, or a gradient | `NonfiniteError` | unchanged, without gradients |
| a parameter or a moment in the step | `NonfiniteError` | invalid |
| the step is interrupted or raises | the original error | invalid |

An invalid learner raises `LearnerInvalidError` on every use, also when its networks are read.
There is no way back: it has to be created again. Restoring a stored state belongs to IV-C.4.

## Verification

| Subject | Evidence |
|---|---|
| Targets | six exact fixtures, and 500 random rows against a loop, also on `mps` |
| Deliberate errors | copies of the real source with one error each must fail the fixtures meant for it: missing sign, maximum of the target network, values of the online network, visible padding, cutoffs as draws, no clamping, no rewards; and for updates the schedule, both Polyak weights, and the reported norm |
| AdamW, clipping, Polyak | the formulas in FP64, with and without clipping |
| Forced wins and draws | backward induction; a result moves exactly one ply for each sweep |
| Trap | a move that worked in 20 of 21 games but loses to one reply; the learner prefers the certain draw |
| Tic-tac-toe | 5,478 positions with 626, 316, and 16 ends; the solution equals a separate minimax for X and O everywhere and is a fixed point of all backups |
| Chess | mate and cutoff on the last allowed ply, one update of `tiny`, and a small network that finds a mate after overfitting all answers to one position |

Toy games are in `examples/` and `tests/`. Their solutions judge and are never targets, and
their networks are thrown away.

`examples/learner_check.py` trains small networks on tic-tac-toe with the pilot values, 6,000
updates of 64 uniformly drawn moves. This is a report and no test:

| Seed | Optimal moves, before | after | Mean error of values, before | after |
|---:|---:|---:|---:|---:|
| 0 | 57.4% | 97.1% | 0.81 | 0.33 |
| 1 | 60.3% | 96.8% | 0.81 | 0.33 |
| 2 | 61.8% | 96.1% | 0.82 | 0.34 |

The moves are good long before the values are right. All moves were drawn equally often, which
no player of games can provide.

## Devices

The first steps of AdamW are almost `rate · sign(gradient)`. If a gradient is close to 0,
rounding can turn its step around although nothing is wrong. Therefore the program compares

- loss, predictions, targets, and gradients of 64 real transitions, with a tolerance of
  `1e-4 + 1e-3 · |expected|` for each number, and
- three steps for **identical gradients**, injected on both devices. Changes of parameters may
  differ by 5e-3 of the largest change in a tensor, moments by 1e-5 of the largest one.

| Virtual M4 Pro, `mps` against CPU | Result |
|---|---|
| Steps for identical gradients | pass: online 1.6e-4, target 9.5e-5, moments 1.6e-7 |
| Gradients | **fail**, because `nn.Linear` ignores its bias there, see [README.md](README.md) |
| Gradients, biases added separately | pass, 0.9% of what is allowed |

**A physical Mac has not been checked for this phase yet.** Run this there before training:

```sh
uv run --locked python examples/learner_check.py --require mps
```

## Time of an update

`tiny`, B = 64, H = 8, FP32, medians in milliseconds with the quartiles in brackets, on a
**virtual machine** with 4 cores of an Apple M4 Pro, load about 2:

| Part | CPU | `mps` |
|---|---:|---:|
| batch to device | 6.6 [6.2, 6.9] | 27.4 [24.9, 30.6] |
| targets, loss, gradients | 429 [426, 432] | 213 [209, 216] |
| clipping, AdamW, checks, target network | 19.9 [19.5, 20.4] | 52.8 [51.2, 55.2] |
| all | 463 [456, 470] | 309 [296, 329] |

The times for `mps` belong to a slightly wrong computation. None of this is the speed of
training, which also has to play, store, and draw transitions, nor of a physical Mac.

```sh
uv run --locked python benchmarks/learner_bench.py --device cpu
```

## Limits

- Nothing shows that this learns chess. Results are rare in random games, and one-step targets
  move them by one ply at a time.
- The network sees at most eight positions, so values can depend on repetitions that it cannot
  see.
- Repeated computations on the CPU with several threads can differ in the last bit: two
  runs of the comparison above differed by up to 6e-8 in a gradient. A mode for exact repetition
  belongs to IV-C.4.
- Weight decay also applies to biases, normalization, and embeddings. That is a pilot value.
- CUDA is untested.
