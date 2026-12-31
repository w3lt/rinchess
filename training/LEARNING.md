# The learner in `rinchess_rl.learning`

This document defines how one network learns from transitions: what it may see, its targets,
the order of an update, and what happens when a number breaks. The networks are defined in
[ARCHITECTURE.md](ARCHITECTURE.md), the transitions in
[the contract](../crates/rinchess-rl/ARCHITECTURE.md).

This is phase IV-C.1. [REPLAY.md](REPLAY.md) describes the memory that provides transitions.
[POPULATION.md](POPULATION.md) describes who plays and explores. **No network was trained to play chess.**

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

1. Forget earlier gradients, copy the buffers, and compute targets, loss, and gradients.
2. Measure the norm and clip.
3. Mark both networks as invalid, set the rate, and step.
4. Check that all parameters and moments are finite, move the target network, and count the update.
5. Remove the marks.

| What breaks | Error | The learner afterwards |
|---|---|---|
| a legal value of a current state or a successor, the loss, or a gradient | `NonfiniteError` | unchanged, without gradients |
| anything is interrupted or raises before the marks | the original error | unchanged, without gradients |
| a parameter or a moment in the step | `NonfiniteError` | invalid |
| the step is interrupted or raises | the original error | invalid |

`compute_gradients` and `apply_gradients` are the two halves of `update`. Only a computation that
was completed can be applied, and only once. A new computation, an error, an interruption, and any
call of `apply_gradients` use it up. `apply_gradients(gradients)` takes other gradients instead, to
compare devices. The learner does not notice if somebody else changes `.grad` between the halves.

## Networks and ownership

The learner does not copy the network that it trains. It changes it in place, so everybody who holds
it sees each update. While it learns, only the learner may change the parameters.

A step that fails or is interrupted leaves a mixture of old and new numbers, which can be finite and
look reasonable. Therefore the learner marks **all modules of both networks** before a step and
removes the marks when everything is done. If the step fails, the marks stay. What finds a mark:

| Refused, also for references from before the step | Error |
|---|---|
| calling or evaluating an `Agent` that contains the network, also a second or a new one | `InvalidNetworkError` |
| `save_agent`, `save_model`, `Agent.state_dict` | `InvalidNetworkError` |
| a new learner for the network | `InvalidNetworkError` |
| every use of this learner, or of another one with the same network | `LearnerInvalidError` |

Every mark belongs to the learner that set it, and no other learner removes it, also not when it
rejects a batch and restores buffers. There is no way back, also not by `load_state_dict`: create a new network, or load a file. A new learner
can `restore` what `capture` returned before the failure. Copies (`deepcopy`) and files from before the step are independent
and stay usable. Copies of an invalid network are invalid too.

**What cannot be guaranteed.** Python cannot take a reference back, and PyTorch is not changed for
this. A mark only works where somebody looks for it. These are not stopped:

- calling a `QNetwork` or any other `nn.Module` directly, such as `agent.network(inputs)`,
- reading parameters, or `state_dict` of anything but an agent, such as `agent.network.state_dict()`,
- tensors, and copies made by hand, that somebody took during the step,
- other threads that began to evaluate before the step. During a step, new calls of an agent are
  refused, but this is no lock: actors need a copy of their own.

**Buffers.** A forward pass may change registered buffers, as batch normalization does. If the batch
is rejected, or its gradients are, the learner puts the same tensors back with their old numbers. It
copies only buffers and never parameters: 0.4 MiB for both networks of `tiny`, which have one constant
buffer each. Noticing changes by the version counters of PyTorch would avoid the copies, but batch
normalization changes its means and variances without them. Not supported, and not noticed, are
forward passes that change parameters, register new buffers, or keep a state in other attributes.
Random numbers that were drawn, for example by dropout, are not taken back.

**Shared tensors.** A parameter or buffer with several names is trained and followed once. Different
tensors that overlap in memory are not recognized.

## Verification

| Subject | Evidence |
|---|---|
| Targets | six exact fixtures, and 500 random rows against a loop, also on `mps` |
| Deliberate errors | copies of the real source with one error each must fail the fixtures meant for it: missing sign, maximum of the target network, values of the online network, visible padding, cutoffs as draws, no clamping, no rewards; and for updates the schedule, both Polyak weights, the reported norm, the check of values that were not played, tensors with two names, gradients from elsewhere, buffers, and marks that are missing or stay |
| Failures | interruptions before, in, and after the backward pass, while clipping, and in the step; afterwards the learner continues bit for bit like one that never saw the batch, or everything is refused |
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

| `mps` against CPU | Physical Mac, **before** the fix below | Virtual Mac, before | Virtual Mac, after |
|---|---|---|---|
| Gradients, `nn.Linear` as it is | **pass**: values 1.2e-6, gradients 1.1e-6, 1.0% of what is allowed | **fail**, the bias is ignored | the same |
| Gradients, biases added separately | not needed | pass, 0.9% | pass, 0.9% |
| Steps, online network | pass, 1.7e-4 | pass, 1.6e-4 | pass, 1.7e-4 |
| Steps, target network | pass, 9.5e-5 | pass, 9.5e-5 | pass, 9.5e-5 |
| Steps, moments | pass, 1.3e-7 | pass, 1.6e-7 | pass, 1.4e-7 |

**The owner of the repository ran the checks on the physical Mac**, an Apple M5 with 16 GB of
unified memory, and reported the results, with PyTorch 2.16.0 and without any workaround for biases. `device_check.py` passed there with a
difference of 0 in the loss and 1.7e-6 in the gradients, and `model_check.py` passed for all seven
networks on both ways to the device, with at most 1.5% of what is allowed. Tic-tac-toe gave the
shares of optimal moves in the table above. The virtual Mac fails because of the defect that is
described in [README.md](README.md).

An independent reviewer ran the 130 tests of the learner on Linux for commit `b6fd10c`, also before
the fix, with Python 3.12.16 and PyTorch 2.16.0 for the CPU: 126 passed and 4 were skipped, because
there was neither MPS nor CUDA.

**The fix.** That review found that NaN or infinity in a legal value of the current state was
accepted if another action had been played. The learner now rejects such a batch. Later,
failures, buffers, shared tensors, and marks were changed as described above. Finite batches are
computed as before: 30 updates of a network with two blocks, and 600 of tic-tac-toe, give bitwise the
same networks and moments as commit `8046b90`, on the CPU with one thread.

**After all of these changes**, for commit `da2fd72`, the owner repeated the validation of `mps` on the
same physical Mac with PyTorch 2.16.0, and it passed. The numbers in the table are from the first run.
To repeat the check of the learner:

```sh
uv run --locked python examples/learner_check.py --require mps
```

## Time of an update

`benchmarks/learner_bench.py`, `tiny`, H = 8, FP32, PyTorch 2.16.0, 4 threads, medians in
milliseconds. **These are single updates and not the speed of training**, which also has to play,
store, and draw transitions.

```sh
uv run --locked python benchmarks/learner_bench.py --device mps --batch 64
```

### Physical Mac

Apple M5 with 16 GB of unified memory, measured and reported by the owner, before the fix above:

| Device | B | Batch to device | Targets, loss, gradients | Clipping, AdamW, checks, target network | All | Peak resident MiB |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 64 | 5.1 | 308 | 13.9 | 325 | 894 |
| `mps` | 64 | 16.4 | 197 | 37.7 | 243 | 568 |
| `mps` | 128 | 23.0 | 371 | 38.0 | 427 | 499 |
| `mps` | 256 | 35.4 | 755 | 37.9 | 818 | 548 |

Peak resident memory belongs to the process on the CPU. It is **not** the memory that `mps` uses,
so it does not show which batches fit.

B = 64 remains the pilot value. By these numbers, B = 128 takes 3.3 ms for each transition instead
of 3.8 ms, so it is a candidate for later. It would also change how the network learns: there would
be half as many updates for the same number of transitions. That has not been examined.

### Virtual Mac

4 cores of a virtual machine, B = 64, load about 2, with the quartiles in brackets. The times for
`mps` belong to a slightly wrong computation.

| Part | CPU, before the fix | CPU, after | `mps`, before the fix | `mps`, after |
|---|---:|---:|---:|---:|
| batch to device | 6.6 [6.2, 6.9] | 7.2 [6.6, 7.9] | 27.4 [24.9, 30.6] | 27.8 [24.5, 30.5] |
| targets, loss, gradients | 429 [426, 432] | 438 [426, 464] | 213 [209, 216] | 211 [206, 219] |
| clipping, AdamW, checks, target network | 19.9 [19.5, 20.4] | 19.9 [19.4, 20.3] | 52.8 [51.2, 55.2] | 54.2 [52.3, 56.5] |
| all | 463 [456, 470] | 456 [455, 467] | 309 [296, 329] | 288 [282, 294] |

The additional check costs nothing that can be seen here.

The later changes were compared with commit `8046b90` in one process, in random order and with the
old learner twice, to see the noise. Medians of the paired differences in ms, on the virtual Mac:

| Part | CPU, new − old | CPU, old − old | `mps`, new − old | `mps`, old − old |
|---|---:|---:|---:|---:|
| `compute_gradients`, about 480 and 235 | +3.7 | +1.9 | −2.6 | −4.0 |
| `apply_gradients`, about 21 and 57 | +0.7 | +0.6 | +2.2 | +0.3 |

The differences are within the noise. Measured alone, copying the buffers takes 0.4 ms on the CPU
and 0.6 ms on `mps`, and setting, removing, and looking for marks 0.1 ms. That is 0.1% to 0.3% of
an update.

## Ways to compute an update

`benchmarks/update_bench.py` compares ways to compute the same update. Production code is one of
them, `baseline`, and all others exist only in `benchmarks/`:

| Name | What it does |
|---|---|
| `baseline-again` | the learner once more, to see how much equal work differs |
| `control` | the code for groups with a single group, to see what that code costs |
| `split-full` | two halves by the number of pieces, with the padding of the whole batch |
| `split` | the same halves, each with its own padding |
| `preset` | two groups from a small set of shapes: rows and actions in steps of 8, pieces of 4 |
| `explicit` | reads of the four global tokens as matrix products instead of the built-in attention |

`split-full` against `control` shows what a second group costs, and `split` against `split-full`
what less padding saves.

```sh
uv run --locked python benchmarks/update_bench.py --quick --suite checks --device mps
uv run --locked python benchmarks/update_bench.py --quick --device mps --json quick.json
uv run --locked python benchmarks/update_bench.py --full --suite updates --device mps --json base.json
uv run --locked python benchmarks/update_bench.py --compare base.json new.json
```

**The checks come first and always run.** Each way computes complete updates of 64 rows, and the
CPU computes the same ones with 64 bits. Values, targets, gradients, changes of both networks, and
moments may be twice as far from that as those of `baseline` on the same device, or 1e-6 of the
largest number if that is more. The older tolerances between devices apply as well, and steps for
given gradients are compared as in `learner_check.py`. One batch is computed once more with a
target network whose values are beyond 1, because a missing limit of the targets would not be seen
otherwise. If two actions of a successor are so close
that rounding exchanges them, the report counts that and says how much the target changes. It is an
error if they are further apart than wrong values can explain. A way that fails is still measured,
but marked as rejected and without a verdict. If it ends with an exception, the others go on
without it.

**What the suites measure**

- `updates`: complete updates, with sorting, padding, slicing, and restoring the order. Each block
  starts from the same learner after its own warm-up was taken back. Use the times *in a row* for
  decisions: the device is only synchronized at their end, apart from what the learner itself reads.
- `rows`, `attention`, `optimizer`: isolated parts, synchronized around each. They do not add up to
  an update.
- `shapes`: the first pass over a sequence of batches against later ones. The difference is **not**
  the time of compilation: it also contains memory that is reserved and caches that are filled. The
  report shows whether it follows new shapes, for training or for reading values, and what an empty cache of memory costs again.
- `memory`: one process for each way. PyTorch cannot say how much memory `mps` used at most.

`--compare` needs two reports about the same batches, the same first learner, network, processor,
device, system, and versions of Python and PyTorch. If only the work differs and there is a reason, `--justify` records it.

**Limits.** Only `--full` on a physical machine has verdicts, and only for the `--device` that it needs. The
program cannot see whether the machine has other work, so that is up to you. The games are
random, so there are more endgames than strong players would reach, and less padding to save with
them. An update begins with transitions that were already drawn and rebuilt. Rotating the order
reduces the influence of heat but does not remove it.

## Several learners at once

Training updates one agent after the other, unless `--learners` of `examples/checkpoint_run.py` says how
many should learn at the same time. [POPULATION.md](POPULATION.md#several-learners-at-the-same-time)
explains how. `benchmarks/parallel_bench.py` measures only the updates, with one process for each learner:

```sh
uv run --locked python benchmarks/parallel_bench.py --device mps --json results/parallel.json
```

`2g+4c` means two processes on the GPU and four on the CPU, and `today` is what training does now.
Layouts that need too much memory or too many cores are skipped. The minutes for all eight agents are a
projection.

On a physical Mac with an M4 Pro, 12 cores, and 24 GB, PyTorch 2.16.0, one run of 20 s for each number:

| Processes on the GPU | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| updates/s of all | 3.18 | 4.83 | 5.44 | 5.74 | 5.80 | 5.95 | 5.95 |
| resident memory of all, MiB | 613 | 1,042 | 1,564 | 2,152 | 2,621 | 3,192 | 4,202 |

What training does now was measured before and after them, with 3.06 and 3.26, so a few percent mean nothing.
Eight agents need two rounds with 4 to 7 processes.

**These short runs mislead about 8.** `benchmarks/generation_bench.py --full --learners` measures whole
generations with all 5,432 updates. On the same Mac, three runs of each number in changing order:

| Learners | 1 | 4 | 8 |
|---|---:|---:|---:|
| whole generation, minutes, mean | 29.5 | **18.0** | 80.3 |
| each run | 29.5, 29.4, 29.6 | 18.1, 18.1, 17.8 | 85.6, 68.1, 87.2 |
| updates/s of all, with their batches, mean | 3.38 | 5.89 | 1.17 |
| one update, median, ms | 278 to 280 | 606 to 613 | 1,520 to 1,773 |
| 95% of the updates below, ms | 305 to 317 | 661 to 662 | 21,030 to 27,843 |
| largest resident memory of all, MiB | 4,287 | 6,639 | 7,992 |

**Use `--learners 4` on this Mac.** It takes 39% less time than 1. **Do not use 8**: it takes 2.7 times as
long as 1, because some updates wait for many seconds. The reason was not measured; memory of the GPU that
resident memory does not show is a guess. 2, 3, and 5 to 7 were not measured with whole generations, and
neither were other Macs. These runs still had another check for finite numbers, which made no measurable
difference and is gone.

## Limits

- Nothing shows that this learns chess. Results are rare in random games, and one-step targets
  move them by one ply at a time.
- The network sees at most eight positions, so values can depend on repetitions that it cannot
  see.
- Repeated computations on the CPU with several threads can differ in the last bit: two
  runs of the comparison above differed by up to 6e-8 in a gradient. The strict profile in
  [CHECKPOINTS.md](CHECKPOINTS.md) repeats every bit.
- Weight decay also applies to biases, normalization, and embeddings. That is a pilot value.
- CUDA is untested.
- `Learner` accepts any `nn.Module` within the limits of [Networks and ownership](#networks-and-ownership).
