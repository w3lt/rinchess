# Evaluation and stopping in `rinchess_rl.evaluation`

This document defines the games by which the eight instances are compared with each other and with
their own past, how they are stored, what the reports mean, and when a run is complete.
[POPULATION.md](POPULATION.md) defines the training, and [CHECKPOINTS.md](CHECKPOINTS.md) how a run is
stored.

This is phase IV-C.5. Only the eight instances and their own earlier exports play. There are no engines,
puzzles, opening books, tablebases, or other positions than the initial one. **Evaluation games are never
used for training**, and no result stops a run, changes an agent, or chooses one. No run was evaluated for
longer than a test.

| Module | Responsibility |
|---|---|
| `evaluation.definition` | when there are games, how they are played, and how far a run goes |
| `evaluation.schedule` | the pairs of a boundary, their names, and their random numbers |
| `evaluation.play` | playing pairs with frozen agents |
| `evaluation.results` | what is stored about a pair, and playing it again by the rules |
| `evaluation.score`, `evaluation.pgn`, `evaluation.report` | counting, notation, and files for people |
| `checkpoint.rounds`, `checkpoint.contestants` | the due and pending work of a stored run, and agents from its exports |
| `checkpoint.evaluations`, `checkpoint.reports` | playing pending work, and reports that can be made again |
| `checkpoint.exhibitions` | games to watch that count for nothing |

The package `evaluation` knows nothing about directories, and `checkpoint` uses it.

```python
from pathlib import Path

from rinchess_rl.checkpoint import ManagedRun, verify
from rinchess_rl.evaluation import Cadence, RunEvaluation, smoke_evaluation
from rinchess_rl.population import smoke8_config
from rinchess_rl.replay import GameRules

place = Path("results/runs/evaluated")
rules = GameRules(draw_policy="auto", max_plies=2, perspective="actor", history=8)
protocol = smoke_evaluation(cadence=Cadence(league=2, history=1, major=4), rules=rules)
with ManagedRun.create(place, smoke8_config(), evaluation=RunEvaluation(protocol, limit=1)) as run:
    run.run_generation()
    assert len(run.control.pending) == 16  # Every agent against its initial self, twice.
    done = run.evaluate()
    print(done.reports[0] / "report.md")
    assert run.is_complete
assert verify(place).evaluated == 16
```

## When there are games

C is the number of durably completed generations. G0 is the initial agent, and G100 the one after 100
generations, whose last one has the number 99. Everything depends on C alone and never on the time, or on
how often a process was started.

| C | Games |
|---|---|
| 0 | none; the initial agents are exported |
| positive multiples of 10 | the league: all 28 pairs of present agents, also siblings |
| positive multiples of 25 | every agent against its own export of C − 25 |
| positive multiples of 100 | every agent against its exports of 0, C − 75, C − 50, and C − 25 instead, and the league |

| C | League | History | All |
|---:|---:|---:|---:|
| 10 | 280 | 0 | 280 |
| 25, 75 | 0 | 80 | 80 |
| 50 | 280 | 80 | 360 |
| 100, 200, … | 280 | 320 | 600 |
| all until 100 | 2,800 | 560 | 3,360 |

**A run of five generations has no league.** An [exhibition](#games-to-watch-early) shows its agents
nevertheless.

## Ten games for each matchup

A matchup has five pairs of games. The first contestant has White in leg 0 and Black in leg 1. In a history,
the present agent is the first one. Both games begin with the initial position and no moves.

| Pair | Choice of moves | Games |
|---|---|---:|
| 0 | always the legal action with the largest value, and of equal ones the first | 2 |
| 1 to 4 | the first six plies are drawn, and then as above | 8 |

- Drawn plies use `softmax((Q - max Q) / T)` over the legal actions with **T = 0.10 and epsilon = 0**, for
  all eight instances and all of their earlier selves, whatever their training does. T is a proposal for the
  pilot and not the result of any measurement.
- The random numbers have their own seed. Their keys contain the version of the protocol, the kind, the two
  instances or the instance and the C of its earlier self, the number of the pair, the leg, and the ply. They do
  not contain the present C. So a matchup draws the same numbers in every round, although not the same
  positions. Every pair and every leg has other ones.
- A game that is equal to another one counts nevertheless. Nothing is repeated to get another opening or a
  winner.
- The rules are those of the training: claims of draws are automatic, and a game is cut off after 400 plies. A mate
  with the last ply is a win. **A game that was cut off has the result `*`, and nobody has won it.** Material
  never decides.
- If an agent has no legal action or a legal value that is not finite, the work stops with an error and stays
  pending. Nobody loses because of a fault. Padding is ignored.

Agents are read from exports, in evaluation mode and without gradients, optimizer, or target network. The
exploration of the training plays no part.

**What is reproducible.** For given values, a move depends on nothing else: neither on the slot nor on other
games. The values of a network differ in their last bits between devices, and between batches of other
sizes, so a repeated evaluation can contain other games. That is why a published pair is never played again,
and why each result names device, version, and threads next to it.

## An evaluated run

```sh
uv run --locked python examples/checkpoint_run.py create results/runs/pilot8-1 --config pilot8 \
    --evaluate --device mps --seed 0 --generations 5 --minutes 240
uv run --locked python examples/checkpoint_run.py resume results/runs/pilot8-1 \
    --device mps --generations 5 --minutes 240
```

**Only a new run can have an evaluation.** Older ones have no export of G0, which nobody can make again,
so they stay as they are. The definition is a part of `run.json`, and its hash is a part of the name of every
result. `resume` reads it from there, so a run cannot forget its evaluation, and nobody can change it.
**The kind of device belongs to it too**: a run that was created with `--device mps` cannot go on with the CPU,
or the other way round. Runs with four agents, with claims as actions, or with another number of shown
positions are refused.

| | |
|---|---|
| `--limit N` | the run is complete after N generations; 1,000 without it |
| `--evaluation-seed N` | the seed of the drawn plies; 1 without it |

1. The pairs of a boundary are published in one step with the snapshot, the exports, and the report of its
   generation. The event names their number, a hash of the plan, and the exports of all contestants.
2. Pending pairs are played before the next generation, also with `--generations 0`.
3. Each finished pair is checked and then published as one commit, see [below](#what-is-checked). A pair of which only one
   game was finished is played again after an interruption, and a published pair never.
4. The league comes first, and then one set of earlier selves after the other. So there are never more than two
   sets of eight networks on the device.
5. When nothing is pending, the reports are written. They are made from published results only.

**Training does not notice any of this.** The global random numbers are put back, also after an error. In the
strict profile on the CPU, a run with an evaluation, even with one that is interrupted and uses all global
generators, equals one without in every bit of its networks, optimizers, memories, and counters.

### What is checked

`record_result` of `ManagedRun` and of its store both refuse a result unless all of this is right, and then
nothing changes and the pair stays pending:

- its form, and that it is about this pair, boundary, definition, and configuration,
- that both contestants are the exported ones, with the same export, weights, variant, and updates,
- that there is one game for each color, and that both have legal moves and the end that the rules say,
- that the numbers about the drawn plies are possible.

A store that was opened without `ManagedRun` takes no results of an evaluated run. No public name of
`rinchess_rl.checkpoint` publishes a result without this check. Names with an underscore can, and are not for
use from outside. `resume` checks the results of
the present boundary once more, so nobody trains on from a wrong one. If it finds one, `recover` can go back to
an earlier boundary.

Nobody can check whether the networks would really have chosen these moves. That would need the same games on the
same device in the same batches. Runs without an evaluation can still store anything as a result.

### Stopping

| State | Meaning | What to do |
|---|---|---|
| `training` | the next generation can begin | `resume` |
| `evaluating` | pairs are pending, because time was over or something failed | `resume`, which plays them first |
| `complete` | all generations until the limit and all of their games are there | nothing; a fork can have a higher `--limit` |
| `stopped` | somebody has recorded a decision and its reason | see [CHECKPOINTS.md](CHECKPOINTS.md) |

No generation is ever played beyond the limit. If the process ends there, the remaining games can still be played.

`--minutes` is looked at between two generations and before each pair of games. Pairs that have begun are
finished: up to 120 of them with 240 games at the same time. Then the program says how many pairs are pending at which C. That is a
pause and no failure, and nothing is lost.

### Exports, recoveries, and forks

An evaluated run exports all agents at C = 0 and at all multiples of 10 and of 25, and keeps these sets
forever: 13 at C = 100, and 121 at C = 1,000.

- A missing or altered export is an error that names the set and its C. `resume` checks those that later
  rounds need, and `run_generation` those of the next boundary before anything is played. No other agent takes
  the place of a missing one. `recover` can go back to a boundary before the missing set, if somebody asks for it.
- **A recovery or a fork gets byte for byte copies** of G0, of the latest four multiples of 25, and of the
  boundary itself. That is enough for all later rounds, so the source can be removed.
- A recovery in the middle of a round keeps the finished pairs and the remaining ones. It also copies the results
  for its next reports: those of this round, of the last league, and of the history of the last 300 generations. The
  games of older rounds stay in the source, and only their hashes are known.
- A fork needs a boundary without pending pairs. It never plays rounds of its parent again, and it has no
  results of its own yet. The hint about G0 below begins again.
- If older commits are damaged, a recovery can find exports by their own manifests. The receipt says so in
  `exports_by_manifest`.

## Reports

Each finished round has a directory `reports/C00000100-<definition>-<branch>/`:

| File | Content |
|---|---|
| `report.md` | tables for people |
| `report.json` | all numbers |
| `games.csv` | one line for each game, with its moves in UCI notation |
| `index.md`, `pgn/*.pgn` | all games of each matchup, to watch in any chess program |

They can be removed at any time. The next `resume` makes missing and damaged ones again with the same content. To
notice damage, it compares the SHA-256 of each file with `manifest.json`, and the results say which files
there have to be. `verify` names such reports and changes nothing. That finds accidents, but nobody who changes
a file and its hash. **Do not keep own files in these directories**: they do not matter for the check, but are lost
when a report is made again.

This makes a report in another place without changing the run or playing anything:

```sh
uv run --locked python examples/evaluation_run.py report results/runs/pilot8-1 \
    --completed 100 --output results/reports/g100
```

### How it is counted

- **Score = (wins + draws / 2) / games, only of pairs in which both games were finished**, as in the arena. One
  game that was cut off excludes its pair. A win and a cutoff are one win, one cutoff, and no pair. Without any
  pair, there is no score: `n/a`, or `null` in JSON.
- W/D/L counts all finished games, and "finished only" is their score. Colors, cutoffs, excluded
  pairs, and the coverage are next to it.
- Equal scores share a rank. The names only decide their order.
- The league has a table and a matrix for greedy pairs, for pairs with random openings, and for all. In the last
  one, eight of ten games have random openings.
- **Games against earlier selves are never in the table of the league, and never added up over opponents.** Each
  earlier self has its own line, and G0 is marked as untrained. Where the same earlier self was the opponent in
  several rounds, all of these scores are shown.
- At C = 25 or 75 the report shows the last league, with its own C.
- The descriptions count openings, equal games, lengths, mates, and the score of White. Captures and checks are counted
  among the plies at which at least one legal move would have been one.

### What it does not say

- Scores are relative to these opponents. In a league they add up to a half for each pair, so a rank cannot
  show that everybody becomes better or worse.
- Five pairs for each matchup are few, and one of them has no random number at all. Repeated openings are no
  independent games.
- A higher rank, a loss against an earlier self, or a circle of wins proves neither progress nor forgetting,
  nor an effect of a variant. There is no rating.

### Flat scores against G0

At C = 100, 200, … the report compares the scores of each agent against its own G0 in the latest three such rounds. If
all three combined scores lie within 0.05, it says `flat`, and if they are at least 0.95 or at most 0.05, also that they
are saturated: then G0 is too weak or too strong to show anything. With fewer than three rounds or any excluded
pair, it says `insufficient evidence`.

**This is a hint for people. It never stops a run**, and it cannot show that nothing changes any more.

## Games to watch early

```sh
uv run --locked python examples/evaluation_run.py exhibition results/runs/pilot8-1 \
    --device mps --agents alpha1 beta1 gamma1 delta1 --output results/shows/first
```

The present agents play each other by the same protocol, at any boundary and also in a run without an
evaluation. The run is only read. The files say `exhibition` everywhere, and nothing of it is in any table of the run.

## Checks

```sh
uv run --locked python examples/evaluation_check.py --cpu
uv run --locked python benchmarks/evaluation_bench.py --quick --device cpu
```

On a physical Mac with Apple silicon, first what was there before, and then the evaluation:

```sh
uv run --locked python examples/population_check.py --require mps --profile smoke8 --json population8.json
uv run --locked python examples/checkpoint_check.py --require mps --profile smoke8 --json checkpoint8.json
uv run --locked python examples/evaluation_check.py --require mps --json evaluation-check.json
uv run --locked python benchmarks/evaluation_bench.py --quick --device mps --json evaluation-bench.json
```

`evaluation_check.py` trains the real eight networks for four tiny generations with every kind of round. It
interrupts the last round, reopens the run, removes and remakes the reports, forks before the last round and removes the parent,
and alters one bit of G0. On the CPU it also compares training with and without an evaluation.

On the virtual Mac used for development, the GPU ignores the bias of `nn.Linear`, which is known since IV-A. There
the program exits with 1 and says so.

## Costs

Measured with `evaluation_bench.py --quick` on a virtual Mac with 4 cores of an M4 Pro and 6 GB, PyTorch
2.16.0 with 4 threads. The times on `mps` are those of a GPU that computes the bias wrongly. **None of these are
numbers of a physical Mac.**

All 600 games of C = 100 by the rules of the pilot, with players that compute nothing, 148,950 plies:

| Part | s |
|---|---:|
| planning | 0.001 |
| the boundary with 300 pending pairs | 0.06 |
| environment | 0.2 |
| choices | 0.6 |
| playing all games again before they are published | 0.1 |
| events and commits of 300 pairs, synchronized with the drive | 9.8 |
| report with PGN | 0.2 |

The complete check takes 0.44 ms for each pair. Comparing the hashes of the 64 files of the report takes 3 ms, and
all sizes took 0.5 ms. `resume` checks the present round again: 0.13 s for 300 pairs, and 0.4 s for each of up to
five sets of exports.

They left 1.2 MiB of events, 6.5 MiB of commits, and 2.3 MiB of reports with 1.2 MiB of PGN.

The networks of the pilot in 176 games of at most 20 plies, also against real earlier selves:

| | CPU | `mps` |
|---|---:|---:|
| decisions per second, 4.4 in a batch | 277 | 203 |
| loading and checking eight agents | 0.4 s | 2.1 s |
| peak memory of the process, with training | 993 MiB | 1,228 MiB |
| memory of the device: allocated, reserved | | 89, 226 MiB |

One set of exports has 22.6 MiB. **Estimates, not measurements**, with the 277 decisions per second of the CPU.
A real round has larger batches, so it should be faster. How long the games of trained agents are is unknown:

| Plies of a game | League | C = 100 | all until 100 | all until 1,000 | Space until 100 | until 1,000 |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 1.8 min | 3.8 min | 0.4 h | 3.5 h | 322 MiB | 2.9 GiB |
| 200 | 3.5 min | 7.4 min | 0.7 h | 6.9 h | 330 MiB | 3.0 GiB |
| 400, the most | 6.8 min | 14.7 min | 1.4 h | 13.7 h | 346 MiB | 3.2 GiB |

The space contains all exports, events, commits, and reports of evaluations, and no snapshots. At C = 1,000 the
history has 17,800 commits with 211 MiB, which `resume` reads in about 4 s.

## Limits

- The checks passed on a physical Apple M5 with 16 GB, as the owner of the repository reported. CUDA is untested.
- One round has few games. Their number is a proposal, like T.
- Each commit repeats the names of all pairs that remain. A major round writes 6.5 MiB of them.
- There are no outside opponents. That is a later phase.
