# The population in `rinchess_rl.population`

This document defines how several agents learn from games against each other: what
distinguishes them, who plays whom, how they choose, the order of a generation, how many updates it pays for, and
what happens if something fails. The networks are defined in [ARCHITECTURE.md](ARCHITECTURE.md),
the update in [LEARNING.md](LEARNING.md), games and memories in [REPLAY.md](REPLAY.md).

There are two experiments. `pilot8` has [eight instances](#the-eight-instances), two of each of four
families, and is the one to use for new runs. `pilot` has [four agents](#the-four-agents) and stays as
it was, so that its runs can go on. What is said about "every agent" holds for both. Neither can be
turned into the other: a run of eight begins with new networks.

This is phase IV-C.4.1. There is no evolution. Matches that are no training are defined in
[EVALUATION.md](EVALUATION.md), and the training does not depend on them. How a run survives the end
of its process is defined in [CHECKPOINTS.md](CHECKPOINTS.md). **Nothing here was trained for longer than a test.** Loss, entropy, and the
other numbers of a report say nothing about playing strength, style, or progress.

| Module | Responsibility |
|---|---|
| `variants` | the four variants, their schedules, and the control without differences |
| `tournament` | the eight instances, and which starts each pair gets in which generation |
| `policy` | schedules, probabilities, and the rule that turns a random number into an action |
| `collect` | playing planned games with frozen agents, and comparing them with the plan |
| `budget` | from insertions to updates, in integers |
| `runner` | one generation from the plan to its publication, and failures |
| `parallel` | updates of several learners at the same time, each in its own process |
| `weights` | whether networks are equal in every bit, and share no memory |
| `config`, `manifest` | all choices of a run, and where it was made |
| `state` | everything at a boundary, and whether its parts fit together |
| `storage` | one agent in a file, for inference |
| `probes`, `telemetry`, `document` | diagnostics on fixed positions, summaries, and the report of a generation |

```python
from rinchess_rl.population import Population, smoke8_config

population = Population(smoke8_config(seed=0), "cpu")
for _ in range(4):
    report = population.run_generation()
    print(report.generation, report.insertions, report.steps, report.carry)
assert population.boundary.updates == 4
```

| Configuration | Agents | Games in a generation | For |
|---|---:|---:|---|
| `pilot8_config(seed=...)` | 8 | 560 | new experiments |
| `smoke8_config()` | 8 | 56 of four plies | a test of all parts |
| `PopulationConfig(run=..., seed=...)` | 4 | 240 | runs of the earlier pilot |
| `smoke_config()` | 4 | 12 of four plies | a test of all parts |

Networks of a smoke test must not be used for anything else.

## The eight instances

| Family | Instances | Variant at the beginning |
|---|---|---|
| alpha | `alpha1`, `alpha2` | `free` |
| beta | `beta1`, `beta2` | `relational` |
| gamma | `gamma1`, `gamma2` | `spatial` |
| delta | `delta1`, `delta2` | `exploratory` |

[The variants](#the-four-agents) are those of the four agents, and so are the rules, the networks, the
warm-up, the ratio, and the capacities. Every instance has its own networks, target, optimizer, memory,
and random numbers, which belong to its ID. Siblings share nothing but the definition of their
variant, and they play each other like any other pair.

The family and the replica of an instance are permanent. They are stored in the configuration with a
version, and nothing is read from the text of an ID. The variant can change in a
[fork](CHECKPOINTS.md#forks), or be `free` for all (`EIGHT_FREE`). That never changes who plays whom, or how.

### All pairs, and two quotas

Each of the 28 pairs plays in each generation: 4 of siblings and 24 of different families. A pair gets 10
starts and plays each twice, with exchanged colors and the same history. So an instance plays 20 games
against each of 7 opponents, 70 with White and 70 with Black. Ten starts cannot have the
shares 40, 25, 15, 10, and 10%, so there are two quotas that take turns:

| Requested | A | B | Starts of all pairs | Games | Games in generation 0 |
|---|---:|---:|---:|---:|---:|
| `standard` | 4 | 4 | 112 | 224 | 336 |
| `random` | 3 | 2 | 70 | 140 | 140 |
| `capture-biased` | 1 | 2 | 42 | 84 | 84 |
| `alternative` | 1 | 1 | 28 | 56 | 0, no parents yet |
| `reverse` | 1 | 1 | 28 | 56 | 0, no mates yet |

In even generations, these pairs have A, and all others B. In odd ones it is the other way round:

- two instances of different families with the same replica, such as `alpha1` and `beta1`,
- the siblings of alpha and those of gamma.

So 14 pairs have A and 14 have B, and of the four pairs between any two families two each. An
instance has seven pairs, so it cannot have equally many: its starts are 28, 18, 10, 7, 7 with
four A, and 28, 17, 11, 7, 7 with three. After two generations every instance and every pair has the exact
shares. The number of the generation is that of the run, which a resumption, a recovery, and a fork keep.

`PopulationConfig.quotas(pair, generation)` is the only place that decides this. The
configuration stores both quotas with a version, and `starts.quotas` is their sum. What was requested
is compared with it three times: for the plan, for the played games before any memory changes, and for all
retained games of a state, each by its own generation. Exchanged quotas of two pairs are found, although
all sums are right.

Parents belong to exactly one pair, also among siblings: `alpha1` against `beta1` never uses a game of
`alpha2`. With 20 games for each pair instead of 40, a pair has fewer of them. Before it has any that
fit, its tickets become standard starts more often than those of four agents.

## The four agents

These are the agents of `pilot`, and their variants are also those of the four families of `pilot8`.
Below, `alpha` also stands for `alpha1` and `alpha2`, and so on.

| ID | Variant | Only difference from `free` |
|---|---|---|
| `alpha` | `free` | none |
| `beta` | `relational` | `gated_sum="plain"`: the gated sum over pieces is not divided by the root of their number |
| `gamma` | `spatial` | `inspection="entmax15"`: pieces weigh the 64 squares sparsely |
| `delta` | `exploratory` | twice the temperature from update 5,000 on, with the network of `free` |

`alpha` and `gamma` are names. They have nothing to do with the exponent of a replay memory or
with a discount. All networks are `tiny` with 697,420 parameters, FP32, and H = 8. The seed of a
network, the memory, and all random numbers belong to the ID and not to the variant, so with
`ALL_FREE`, the control, there are still four different learners.

**These are hypotheses and no findings.** They replace earlier plans for the pilot: a warm-up of
20,000 rows, a constant factor for the influence, a temperature for attention to squares, and
exploration that becomes equal in the end. A constant factor can be absorbed by the next linear
layer, and so can a temperature by the queries. The number of visible pieces and exact zeros
cannot.

### `beta`: a sum that grows with the number of pieces

For a head and a square, `S` is the sum of `sigmoid(b[i]) · U[i]` over the `n` visible pieces. `free`
uses `S / sqrt(max(1, n))` and `beta` uses `S`. Gates, the softmax part, masks, and projections are
the same. `n` counts pieces that the head may see and not attackers.

This is a large change, as the diagnostics show. For new networks with equal weights, the
gated part has an RMS of 2 to 5 with 30 pieces, and 12 to 28 without the divisor, next to about 1 for
the softmax part. Neither the learning rate nor the sum is adjusted for that. So a difference
between `alpha` and `beta` can also come from larger activations, or from gradients that are clipped more
often. Reports therefore contain the sizes and `clipped_share`.

### `gamma`: squares without any weight

With `z = Q K^T / sqrt(width) + bias` and `x = (z − max z) / 2`, the weights are
`p[i] = max(x[i] − tau, 0)²`, where `tau` makes their sum 1. So `[0, 0]` becomes `[0.5, 0.5]` and
`[0, −2]` becomes `[1, 0]`. Only `RelationalBlock.inspection` does this; every other attention uses
the same kernel as before.

- `tau` comes from the sorted logits. Because the largest weight is at most 1, `tau ≥ −1`, so
  numbers up to −1 can be replaced by −1 before means and variances are computed. That changes
  nothing exactly and keeps FP32 exact for any gap.
- The gradient follows from the result: `s · (g − sum(s·g) / sum(s))` with `s = sqrt(p)`. A `tau` that
  is treated as a constant gives the same values and wrong gradients; a test shows this.
- New networks weigh about 30 of 64 squares, from 5 to 63. The rest gets neither weight nor gradient
  through this path.
- This is slower than a softmax, not faster, because the weights stay a dense tensor.

### Files

A `state_dict` is the same for all variants, so it cannot show which network it belongs to.
`gated_sum` and `inspection` are therefore options of `ModelConfig`, and `save_model` and
`save_agent` keep them. `to_dict` leaves them out if they are as in earlier versions. So files of
the earlier networks are unchanged, and earlier versions of this package refuse a file of `beta` or
`gamma` because of an unknown option.

`save_exported` writes one agent of a population with its variant, schedule, input policy, and
number of updates. `load_agent` and `load_model` refuse these files, because they would lose the
schedule, and `load_exported` refuses unknown versions and contradictions between the variant and
the network. These files are for inference: without optimizer, target network, and memory,
training cannot go on from them.

## How an agent chooses

```text
p(a) = (1 − epsilon) · softmax((Q − max Q) / T)[a] + epsilon / N        over N legal actions
```

| Successful updates | epsilon | T of `alpha`, `beta`, `gamma` | T of `delta` |
|---:|---:|---:|---:|
| 0 | 1.00 | 1.00 | 1.00 |
| 5,000 | 0.10 | 0.20 | 0.40 |
| 25,000 and later | 0.02 | 0.05 | 0.10 |

Between the rows, both numbers are interpolated linearly. They are read once, before a generation
is planned, and hold for all of its games. Each choice evaluates the network once, without any
search, also while epsilon is 1.

- Probabilities are computed on the CPU in FP64. Padding may contain anything; a legal value that
  is not finite ends the run. Values are not cut off at −1 and 1.
- One number `u` in [0, 1) is drawn for each choice. The first action in the order of the tensor
  contract whose cumulative probability is *greater* than `u` is played, so 0 never selects an action
  without probability. If rounding leaves the sum below `u`, it is the last action with a positive one.
- The numbers come from `stream(seed, "population-play", version, generation, both agents, start, leg,
  acting agent)`. So for equal values, a choice depends neither on slots, order, or batches, nor on the
  name of the run. Values themselves can differ in the last bits between devices and between sizes of
  batches, and that can change a choice. Equal games on `mps` and the CPU are not promised.

**What to expect.** While epsilon is 1, `alpha` and `delta` play by the same law. A new network
also differs little from a uniform choice afterwards: with T = 0.2, its entropy is 97% of the
largest one. Reports therefore contain the entropy as a share of the uniform one and the distance from it.

## One generation

1. **Check** that the last generation was completed, that no configuration, memory, or learner was
   changed since, that all learners have the same number of updates, and that no tensors are shared.
2. **Plan** the starts of all pairs from one frozen view, and compare them with the configuration. Four
   agents have six pairs with 20 starts: 240 games, 120 for each agent, 60 of them with White. Eight
   instances have 28 pairs with 10 starts: 560 games, 140 for each, 70 with White.
3. **Copy** all online networks. Hashes of all parameters are compared with the learners
   before and after the games, so nothing can learn while it plays.
4. **Play.** Who chooses follows from the colors of the game and the side to move, not from the
   number of plies, because a start can end with Black to move. Positions of an agent are evaluated
   together, at most 128 at once. There are 240 slots, and a slot gets the next game as soon as one ends,
   so 560 games are still one generation of frozen agents.
5. **Compare** the games with the plan: each planned game exactly once, with the complete start and
   not only the name, and with the configuration: every pair, start, and leg. A memory accepts parts of a
   generation, so only this step can notice that a pair of games is missing.
6. **Commit** all games at once. P plies are 2P insertions.
7. **Learn.** One agent after the other draws batches from its own memory. Their order changes nothing,
   and [several can learn at the same time](#several-learners-at-the-same-time).
8. **Publish** the number of the generation, the carry, and the report with one assignment.

For four agents:

| Requested | Starts for each pair | Games | Games in generation 0 |
|---|---:|---:|---:|
| `standard` | 8 | 96 | 144 |
| `random` | 5 | 60 | 60 |
| `capture-biased` | 3 | 36 | 36 |
| `alternative` | 2 | 24 | 0, no parents yet |
| `reverse` | 2 | 24 | 0, no mates yet |

**Rules.** `POPULATION_RULES` end a game as soon as a draw can be claimed (`draw_policy="auto"`), after at
most 400 plies. `PILOT_RULES` of the replay memory offer claims as actions instead and are unchanged,
and all earlier measurements used them. `EXPLICIT_RULES` are the same choice for a population, as a
run of its own. A memory never contains both.

## Updates

Nobody learns before **every** agent has 100,000 insertions over all generations. The first generation
in which that is true pays for its own insertions only, and earlier ones are never paid for later. With
`S` new insertions of all agents, a replay ratio `p/q`, and batches of `B` rows,

```text
steps, carry = divmod(carry + p · S, N · q · B)
```

and each of the `N` learners performs exactly `steps` updates. The carry is an integer in units of
`1/(N·q)` rows for each learner, so nothing is lost. For four agents, 48,000 insertions, a ratio of 1, and
B = 64 that is 187 updates and 32 rows left over, and 188 updates in the next equal generation. For eight
and 308,000 insertions it is 601 updates and 36 rows, and then 602 and 8.

Eight instances insert at most 448,000 rows in a generation, 56,000 each, so none of them learns before the
second one. Agents have different
numbers of insertions, so their own ratios differ; reports contain them.

### Several learners at the same time

With `Population(..., learners=N)`, or `--learners N` of `examples/checkpoint_run.py`, N agents learn at the
same time, each in a process of its own. The default is 1, which starts no process. **On an M4 Pro with
24 GB, 4 takes 39% less time for a whole generation, and 8 takes 2.7 times as long as 1**, see
[LEARNING.md](LEARNING.md#several-learners-at-once). Measure other machines before using more than 1.

1. The main process draws the rows of all updates, agent by agent, from the same random numbers as
   always. Nobody else draws, so it does not matter who is done first.
2. Each process gets one agent: the state of its learner, and its rows with their games. It makes
   all updates and sends the new state back. Then it gets the next agent that waits.
3. When all results are there, each is checked to be of the right agent, generation, first state, and
   number of updates. Only then the learners take them over. Both networks stay the same objects.
4. All processes end. They exist only while agents learn.

On the CPU with one thread, every N gives the same bits. On `mps` and `cuda` no run repeats every bit, with
or without this. If a process fails or is killed, the whole generation is lost, as below, and no process
stays. Ctrl-C is only seen by the main process, and processes end by themselves if that one is killed.

## Failures

A generation is published completely or not at all. Memories and learners change in place, and
nothing can take that back. **Whatever fails or is interrupted between the first and the last step ends
the run**, also if no memory was changed yet:

- `run_generation`, `exported`, `memory`, and `learner` raise `PopulationInvalidError`,
- all networks are marked, so also agents that somebody kept refuse to work,
- `boundary` with the last report stays as it was, and so do agents that were exported before.

Start again from a new `Population`, or from the last boundary: `capture` returns independent copies of
everything at a healthy one, and `Population.restored` goes on from them. `ManagedRun` in
[CHECKPOINTS.md](CHECKPOINTS.md) does that with files. An interruption
right after the publication finds a completed generation and breaks nothing.

## Reports

`GenerationReport.to_dict()` returns plain data for JSON. What is undefined is `null`.

| Part | Content |
|---|---|
| `starts`, `games` | requested and realized sources, reasons of fallbacks, games of each pair, lengths, endings, cutoffs apart from draws, the shortest mate of the generation, that of the first generation with any, sizes of evaluated batches, padding |
| `learners` | only if several learned at the same time: how many, the seconds of each agent in its process, and start and memory of each process. These times overlap, while those in `seconds` are real ones |
| `agents` | epsilon, T, entropy, legal values, mean value by color, insertions, tiers, sources and reuse of samples, loss, targets, clamped targets, gradient norm, clipping, learning rate |
| `budget` | eligibility, insertions, carry with its unit, updates, samples |
| `probes` | with the weights of each agent on eight fixed positions: sizes of the influence by number of pieces with and without the divisor, and support and entropy of the inspection; best actions of `alpha` and `delta`, or of `alpha1` and `delta1` and of `alpha2` and `delta2` |
| `seconds`, `memory` | time of each phase with a synchronized device, resident memory of the process, and apart from it that of the device |

Reports of eight instances have more. `tournament` says for each pair whether it had A or B, and what was
requested, realized, and replaced. Each agent has its `family`, `replica`, and `template`, which is the
variant at the beginning, next to its present `variant`; its games and plies against each of the seven
`opponents`; `pairs_by_quotas`; its own `starts`, each counted once for its two games; and the `seconds` of
its evaluations and updates. If several agents learned at the same time, those of updates overlap too.

After three generations without a mate there is a warning. It changes nothing.

**What a single run cannot show:** each variant of the four agents has one initialization, so its effect
cannot be separated from that of the seed. Two siblings are no independent repetitions either: they play
each other and the same opponents, so what one learns changes the games of the other. And the agents play each other, so the exploration of `delta` also changes
what all others learn from. Only several seeds and the control can say more.

## Checks

```sh
uv run --locked python examples/population_check.py --cpu --profile smoke8           # only the CPU
uv run --locked python examples/population_check.py --profile smoke8                 # all devices
uv run --locked python examples/population_check.py --require mps --profile smoke8   # fails without MPS
uv run --locked python tests/legacy_compat.py /tmp/rinchess-old/training             # see the file
```

With `smoke8`, there are four generations of 56 games with four plies, B = 8, a warm-up of 80 rows, and a
ratio of 1/5: 56 insertions for each instance in each generation, and 0, 1, 1, and 2 updates with a
carry of 0, 128, 256, and 64 units of 1/40 rows.

Without `--profile`, the program checks four agents as before: three generations of twelve games with four plies, B = 8, a warm-up of 40 rows, and a ratio of 1/3: 24
insertions for each agent in each generation, and 0, 1, and 1 updates. On other devices, values,
gradients, and updates of all three architectures are compared with the CPU, steps of the optimizer
separately for equal gradients, and sparse weights with FP64, also at the edge of the support.

On the virtual Mac used for development, the GPU makes `nn.Linear` ignore its bias, which is known since
IV-A. There the program exits with 1 and says so. With separately added biases, all three architectures
agree with the CPU, at 2% of the allowed difference or less, and so do 12,358 rows of sparse weights, with a
largest difference of 5e-7. **On a physical Mac this has not been run yet, and CUDA is untested.**

## Costs

```sh
uv run --locked python benchmarks/population_bench.py --quick --device cpu --profile pilot8
uv run --locked python benchmarks/population_bench.py --full --device cpu --profile pilot8
```

`--quick` takes a few minutes and never plays a generation of a pilot. `--full` also plays the first one,
which takes much longer. Without `--profile`, four agents are measured.

**Conditions**: virtual Mac with 4 cores of an M4 Pro and 6 GB, PyTorch 2.16.0, 4 threads, FP32, new networks,
devices synchronized, medians of at least 5 repetitions. The times on `mps` are those of a GPU that computes
the bias wrongly. They are no substitute for a physical M5.

### Eight instances

Measured with `--quick --device cpu --profile pilot8`. The networks are those of the four agents.

| Update of one learner, 64 rows | median ms | p95 ms |
|---|---:|---:|
| `free`, which is also `exploratory` | 459 | 466 |
| `relational` | 450 | 456 |
| `spatial` | 522 | 524 |

| Reduced generation | Games | Plies | Rows of one evaluation | Plies per second of collection |
|---|---:|---:|---:|---:|
| small: 40 plies at most, 4 updates of each | 56 | 2,240 | 7.0 | 290 |
| schedule: all games, cut off after 12 plies, no updates | 560 | 6,719 | 29.5, sometimes 64 or more | 486 |

The process needed 1,013 MiB at most, and 978 MiB with the same measurement of four agents. **None of this
is a generation of the pilot, which was not played.** With 240 slots, eight agents share the rows that
four shared, so about 30 of them are evaluated together and not 60, and each row costs more. More slots
could change that and were not tried.

*By arithmetic and not measured:* games as long as the random ones above, 306 plies, would be 171,000 plies
and 343,000 insertions. They pay for 669 updates of each instance, 5,350 in all. With 243 ms for one, that is
about 22 minutes for each generation, besides the games. The 100,000 insertions of the warm-up would be
reached in the third generation.

### Four agents

| ms | CPU | `mps` |
|---|---:|---:|
| 32 pieces read 64 squares, B = 64, forward and backward: softmax | 4.7 | 1.7 |
| the same with Entmax-1.5 | 8.8 | 2.4 |
| values for play, 64 rows: `free`, `relational`, `spatial` | 96, 101, 121 | 45, 44, 45 |
| values for play, 128 rows | 162, 164, 228 | 74, 76, 82 |
| one update, 64 rows | 479, 501, 580 | 321, 299, 301 |

With 5 repetitions, differences of a few percent between the networks mean nothing.

One complete collection of the pilot on the CPU, without learning, took 105 s, 98% of them for networks:
240 games, 73,406 plies, 711 plies per second, and at most 63 rows in one evaluation. 31 games ended
with mate, 150 with a draw, and 59 were cut off at 400 plies. The process needed 1.0 GiB at most. All
choices were uniform, so later generations will differ.

*By arithmetic and not measured:* those 146,812 insertions would pay for 573 updates of each agent, 2,292 in
total. With 243 ms for one, as measured earlier on a physical M5, that is about 9 minutes for each
generation. With 36,000 insertions for each agent, learning would begin in the third generation. And 25,000 updates,
where exploration stops changing, are more than 40 generations.

## A pilot run

**This was not started as a part of this phase.** A finite run needs a number of generations and a time:

```sh
uv run --locked python examples/checkpoint_run.py create results/runs/pilot8-0 --config pilot8 \
    --evaluate --device mps --seed 0 --generations 5 --minutes 240
uv run --locked python examples/checkpoint_run.py resume results/runs/pilot8-0 \
    --device mps --generations 5 --minutes 240
```

**Decide about `--evaluate` before the first generation.** It exports the initial agents and plays the games of
[EVALUATION.md](EVALUATION.md) from C = 10 on, and no run can get it later. The training is the same with and
without it.

`population_run.py` does the same without checkpoints, with `--export --output DIRECTORY`, and `--config
pilot` is the experiment with four agents.

The time is only looked at between two generations, and another one begins if one as long as the last
would still fit. So a generation is never cut off, but the first one that learns takes much longer than
those before it and can exceed the time. `--all-free` is the control, and `--explicit-claims` the other
rules. The program refuses devices that ignore biases, directories with files, and places that git
would track.

## Limits

- Physical Macs and CUDA are untested, see above.
- There is one roster and one rule for the quotas. Another one needs another version.
- `population_run.py` writes nothing that can be resumed; `checkpoint_run.py` does. 
  Only the latter can have evaluation games, and those compare the agents with each other and nobody else.
- During warm-up, networks are evaluated although every choice is uniform. That is intended, so
  that the path is always the same, but it takes most of the time of these generations.
- On `mps`, the first evaluation of each new number of rows takes longer, about 0.2 s here, because
  its operations are compiled.
- One-step targets move a result by one ply at a time, and results are rare in random games. Nothing shows
  that a few generations are enough to learn anything.
