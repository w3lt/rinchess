# Experience replay and generated starts in `rinchess_rl.replay`

This document defines where training games start, what is kept of them, and which transitions a
learner gets back. The rules of an episode are in
[the contract](../crates/rinchess-rl/ARCHITECTURE.md), the update in [LEARNING.md](LEARNING.md).

This is phase IV-C.2. [POPULATION.md](POPULATION.md) describes the agents that play these games.
[CHECKPOINTS.md](CHECKPOINTS.md) describes how a memory is stored. **No network was trained to play chess**, and nothing here says how
well anybody plays.

| Module | Responsibility |
|---|---|
| `identity` | rules, names of games and transitions, and random numbers |
| `episodes` | planned starts and complete games, their verification, and rebuilding rows |
| `recorder` | from steps of an environment to complete games |
| `tiers` | the queue, the reservoir, and the law of a draw |
| `config`, `memory` | the sizes, and a memory for each agent, commits, views, draws, and counts |
| `state` | everything in a memory, to store and restore it |
| `starts` | the five sources of starts |
| `report` | what happened in a generation or in some batches |

`rinchess-rl` alone replays, checks, and generates games (`record`, `starts`). Python decides
what is kept and chosen. There is no second definition of a rule of chess.

## One generation

```python
import numpy as np

from rinchess_rl import NO_ACTION
from rinchess_rl.learning import Agent, Learner
from rinchess_rl.model import ModelInputs, build_model, preset
from rinchess_rl.replay import (
    Episode,
    GameRules,
    PlannedGame,
    Planner,
    Recorder,
    ReplayConfig,
    ReplayMemory,
    pair_games,
)

# Short games and small memories. PILOT_RULES and ReplayConfig() are the choices for the pilot.
rules = GameRules(draw_policy="explicit", max_plies=20, perspective="actor", history=8)
config = ReplayConfig(recent_capacity=600, historical_capacity=100)
memory = ReplayMemory("example", ["ada", "bob"], rules, seed=0, config=config)
planner = Planner("example", rules, seed=0)


def play(games: list[PlannedGame], generator: np.random.Generator) -> list[Episode]:
    """Play random moves. Here, the agents would choose."""
    recorder = Recorder(rules.environment(len(games)), rules)
    observation = recorder.begin(dict(enumerate(games)))
    is_over = np.zeros(len(games), np.bool_)
    while not is_over.all():
        actions = generator.integers(np.maximum(observation.action_count, 1))
        actions[is_over] = NO_ACTION
        result = recorder.step(actions, observation.generation)  # Executes and records.
        observation = result.observation
        is_over |= result.done  # Only slots that acted can be done.
    return [recorder.finish(slot) for slot in range(len(games))]


for generation in range(3):
    view = memory.freeze(generation)
    starts = [one for pair in memory.pairs for one in planner.plan(pair, generation, view)]
    view.release()  # The starts own all of their moves.
    episodes = play(pair_games(starts), np.random.default_rng(generation))
    report = memory.commit(generation, episodes)
    assert (report.games, report.insertions) == (40, 2 * report.plies)

agent = Agent(build_model(preset("tiny"), seed=0))
learner: Learner[ModelInputs] = Learner(agent)
draws = memory.draw("ada", 16)
rows = memory.materialize(draws)
learner.update(rows.encode(agent))
print(draws.ids[0], memory.stats().agents["ada"])
```

`examples/replay_check.py` does the same for four agents and compares the batch with the slow
reference and with other devices.

## Games

A game is stored as the moves before its start, two bytes each, and its actions, five bytes each.
These five are `ACTION_FIELDS` in the coordinates of the player who acted, so they name an action
without its number in a list. Everything else follows by playing the game again from the initial
position: castling rights, en passant, clocks, repetitions that are older than the frames of an
observation, all legal actions, rewards, and the end. A FEN or the last eight positions could not
provide that.

- **Identity**: `GameId(run, generation, pair, start, leg)`. The pair is in ascending order, and
  leg 0 gives its first agent White. `TransitionId` adds the number of the played action, from 0.
  Moves before the start have no identity and are never a row. Slots of an environment do not
  occur. Games are ordered by this tuple.
- **`Recorder`** binds a slot to its planned start and executes the actions itself: `step` has the
  arguments and the result of `VectorChessEnv.step`. So nobody can report another action than
  the one that was played. If anything else steps or resets a slot, its game cannot go on. A game has
  to `finish` before its slot can begin another one.
- **`commit`** checks all games of a generation before it changes anything. If anything is wrong,
  it raises `EpisodeError`, and memories, counters, and random numbers are as before. A generation
  is committed once, and numbers of generations ascend.
- **`materialize`** returns `ChessTransitions` that equal those of `record_step` at the time of the
  game in all values, in the order of the draw, with duplicates. The arrays belong to the caller.
  Only `generation` differs: it is `ply + 1` before and `ply + 2` after the action, and is no
  identity.

A network never sees names, sources, parents, distances, or results. They are not in
`ChessTransitions`, except for the reward, the flags, and the reason, which are not inputs.

### What `commit` checks, and what it trusts

| Claim of a game | Checked by `commit` |
|---|---|
| run, seed, generation, agents, rules, purpose, schema, both legs have the same start | yes |
| every move before the start and every action is legal, the end and the reward are right | yes, by playing the game again |
| the parent of a derived start exists and may be one | yes, it must be among the games that `freeze` returns now |
| replacement, distance, and all moves of a derived start | yes, the start is derived again |
| the moves of a `random` or `capture-biased` start come from the seed | **no**, only that they are legal |
| `fallback` and `attempts` | **no** |
| the named agents chose the actions | **no** |
| all planned games are there | **no**, see below |

This finds errors of a program. It is no protection against somebody who can change the program. For
the unchecked claims about starts, plan again: `Planner.plan` with the same view and configuration
returns equal starts.

A parent is only certain to be there as long as nothing was committed after `freeze`. So **commit
a generation before anything else**. Otherwise its derived starts can be rejected.

**One game of a start is accepted without the other one**, because a memory does not know the plan.
It could notice a missing leg, but not that both are missing, so a check here would promise too much.
Lost games are seldom lost at random: long ones are more likely to be missing, and without its
partner a game favors one color. Whoever plays a generation must therefore compare the identities:

```text
{episode.id for episode in episodes} == {game.id for game in pair_games(starts)}
```

`examples/replay_check.py` and the runner in `rinchess_rl.population` do this.

## Memories

Every action becomes a row for both players, so P actions are exactly 2P insertions. Agents that
did not play get nothing. For each agent:

1. The **recent** tier is a queue of the last 200,000 rows. A full queue loses its oldest row first.
2. The **historical** tier is a uniform sample of 50,000 of the rows *that left the queue*. After k
   of them, each is kept with probability `min(1, 50,000 / k)`.

A row is never in both tiers of an agent, but the same game can be, with different rows, and
other agents can keep it elsewhere. Tiers are immutable. A commit builds new ones and puts them in
place at once, so views and draws remain valid. A game is freed when no tier, view, or draw needs
it. There is no list of all games of the past. `release()` ends a view or a draw early, and every
later use raises `StaleHandleError`.

**A draw** chooses the recent tier with probability 0.8, or the only one that has rows. In the
tier, a game with n rows there is chosen with a probability proportional to `n ** alpha`, and then
one of these rows uniformly. Draws are independent and with replacement. `alpha` can be any
number from 0 (all games equally likely) to 1 (all rows equally likely, the default). Nothing is
balanced by source, result, color, or value.

The configuration of a memory cannot change, because another capacity in the middle of a run would
break the law of the reservoir. Use a memory from one thread. `workers` limits the threads of the native code and changes no
result.

## Starts

Every pair gets 20 starts in each generation, in an order of its own. Both agents play each of
them once with White and once with Black, after the same moves.

These are the quotas of `StartConfig`. `Planner.plan(..., quotas=...)` takes others for one pair and one
generation. A population of eight instances uses that: a pair gets 10 starts, by two quotas that take turns
and together are the 20 of this table, see [POPULATION.md](POPULATION.md#all-pairs-and-two-quotas).
`requested_sources` returns the requests of a pair in their order from the seed, the pair, the generation,
and the quotas, so that games can be compared with them later.

| Source | Of 20 | How |
|---|---:|---|
| `standard` | 8 | the initial position |
| `random` | 5 | 1 to 80 random moves, all depths and all legal moves equally likely |
| `capture-biased` | 3 | 1 to 160 moves, where captures have weight 4 and other moves 1 |
| `alternative` | 2 | another move at some decision of an earlier game |
| `reverse` | 2 | some plies before a mate that happened in an earlier game |

- Random games that end by the rules at or before their depth are tried again with a new depth, up
  to 64 times. A draw that could only be claimed is no end.
- **Parents** are the games of exactly this pair of which *both* agents still have *every* action in
  their recent tier when `freeze` is called. Games from `alternative` and `reverse` tickets are
  no parents, also if they had to use the standard start.
- **Alternative** chooses uniformly a parent with a decision, then one of its decisions, then one
  of the other moves. A decision is a played move for which another legal move leaves a
  position where a new episode can start. The new move is a part of the start and no row.
- **Reverse** chooses a range of distances (1–4, 5–8, 9–16, 17–32, 33–64 plies with 40, 25, 15, 10, and
  10%), then uniformly a parent that ended with mate and is long enough, then a distance in the
  range. Distance 1 is the position before the mating move. The distance is what happened, not a
  proven mate, and the players are free to do something else.
- If a source has nothing to offer, the ticket becomes a standard start and names the reason in
  `fallback`. Nothing is taken from other pairs, and the number of games is always the same.

The planner needs the same run, seed, and rules as the memory, and rejects views of others.

In the first generation there are no parents, so of 120 starts for four agents 72 are standard, 30
random, and 18 capture-biased. Of 280 starts for eight instances these are 168, 70, and 42.

## Random numbers

All of them come from the generator of the project: SplitMix64, started from the seed and FNV-1a of
a key. The key is `["rinchess-replay",1,purpose,...]` as compact ASCII JSON, where 1 is
`STREAM_VERSION`.

| Purpose | Rest of the key | Used for |
|---|---|---|
| `tickets` | generation, both agents | the order of the sources |
| `start` | generation, both agents, ordinal, requested source, attempt | one start |
| `play` | generation, both agents, start, leg | random players in `examples/replay_games.py` |
| `reservoir` | agent | what stays in the historical tier |
| `draws` | agent | batches |

- The name of the run is in no key. It names games and changes nothing else.
- Order of choices: games by identity, moves by origin, destination, and promotion (none,
  knight, bishop, rook, queen) with absolute squares, decisions by ply.
- The order of pairs, slots, and games, the number of threads, and calls of `stats`, `tiers`,
  `streams`, or the reports change nothing.
- `memory.state()` returns the usual counters and states as plain data, to look at.
  `memory.capture()` returns everything, with games and slots in their order, and
  `memory.restore(state)` brings a new memory to exactly that point.
- For `alpha` other than 0, 0.5, and 1, a power is computed by the C library, so another platform
  could round it differently and choose another row in very rare cases.

## Checks

```sh
uv run --locked python examples/replay_check.py                 # all devices, a few seconds
uv run --locked python examples/replay_check.py --require mps   # fails without MPS
uv run --locked python examples/replay_check.py --cpu           # nothing but the CPU
```

The program plays two generations of 240 random games, draws a batch from both tiers with a mate
and a cutoff, compares it with a reference that plays every game again in `VectorChessEnv`, and
updates `tiny` once. On every other device it compares loss, targets, and gradients of this batch
with the CPU, with the tolerances of `learner_check.py`. Devices that do not exist are listed as
untested. `--json` writes a summary.

| Machine | Result |
|---|---|
| CPU of a virtual M4 Pro | passes |
| `mps` of the same virtual machine | **fails**, because `nn.Linear` ignores its bias there, see [README.md](README.md#cpu-and-accelerators). With separately added biases, 0.5% of the tolerance |
| Physical Apple M5, 16 GB | **not run yet** |
| CUDA | untested |

## Costs

```sh
uv run --locked python benchmarks/replay_bench.py --quick                  # 40,000 + 10,000 rows
uv run --locked python benchmarks/replay_bench.py --full --json full.json  # those of the pilot
uv run --locked python benchmarks/replay_bench.py --quick --device mps
```

**All numbers were measured on a virtual machine** with 4 cores of an Apple M4 Pro and 6 GB of
memory, macOS 26.6.2, Python 3.13.17, NumPy 2.5.5, PyTorch 2.16.0, 4 threads, and other programs
running (load about 2). Those for the CPU are from `--full --seconds 0.5`, which took 37 s, and those
for `mps` from `--quick`. All seeds are 0, games are random with `PILOT_RULES`, H = 8. Each number
has 3 calls of warm-up and at least 5 repeats, and the device is synchronized. Times are the median
and the 95th percentile in ms. They say nothing about the speed or the success of training.

### A generation of 240 games

The last three rows are for 66,086 plies.

| Stage | median | p95 |
|---|---:|---:|
| `freeze` for six pairs | 1.0 | 2.0 |
| plan 20 `standard` starts | 0.05 | 0.07 |
| plan 20 `random` starts | 0.44 | 0.63 |
| plan 20 `capture-biased` starts | 1.0 | 1.7 |
| plan 20 `alternative` starts, 192 parents | 6.6 | 7.2 |
| plan 20 `reverse` starts, 192 parents | 1.5 | 1.9 |
| verify all games | 6.5 | 9.0 |
| derive 24 starts from their parents again | 3.4 | 4.0 |
| `commit`, 132,172 insertions, with all checks | 43.3 | 44.1 |

### A batch

Only the stages that say so compute features of pairs.

| Stage | B = 64 | B = 128 | B = 256 |
|---|---:|---:|---:|
| draw identities, alpha = 1 | 0.04, 0.10 | 0.07, 0.10 | 0.14, 0.18 |
| draw identities, alpha = 0.5 | 0.10, 0.13 | 0.20, 0.32 | 0.38, 0.48 |
| draw identities, alpha = 0 | 0.05, 0.06 | 0.09, 0.12 | 0.18, 0.26 |
| rebuild, as drawn: 64, 123, 216 games | 1.2, 1.6 | 2.4, 3.1 | 4.4, 5.9 |
| rebuild, neighbors in one recent game | 0.16, 0.25 | 0.30, 0.45 | 0.67, 0.95 |
| rebuild, each row from another historical game | 1.2, 1.6 | 2.2, 3.0 | 4.6, 5.6 |
| rebuild, last plies of the longest historical games | 2.1, 2.7 | 4.2, 5.1 | 8.0, 9.4 |
| rebuild, last plies of 64 games with about 558 moves | 1.6, 2.4 | 1.7, 2.1 | 1.7, 2.2 |
| pair features of both observations alone | 0.14, 0.18 | 0.24, 0.49 | 0.39, 0.55 |
| encode for `tiny` on the CPU, with pair features | 6.4, 7.5 | 10.4, 14.5 | 18.4, 23.2 |
| **draw, rebuild, and encode, CPU** | 8.7, 62 | 12.9, 14.7 | 23.6, 58 |
| `mps`: move ready inputs, 27, 56, and 112 MiB | 13.7, 14.6 | 19.3, 20.6 | 27.7, 82 |
| `mps`: encode there, with pair features | 33.4, 33.6 | 31.2, 37.3 | 41.8, 42.1 |
| **draw, rebuild, and encode for `mps`** | 38.1, 39.5 | 35.2, 40.1 | 45.5, 47.0 |

- Rebuilding needs 1.2 ms for a normal batch of 64 rows, 53,000 rows per second. The slowest
  median was 8.0 ms, for 256 rows from as many long games. Encoding costs more than rebuilding in
  every normal batch, so no rows are cached.
- For the same 64 rows, the reference that plays the games in an environment needs 65 to 261 ms, 74 to
  413 times as long. The benchmark fails if both differ.
- The two high percentiles on the CPU are single slow calls; the medians are not affected.
- Encoding on this virtual `mps` is slower than on the CPU. Measure the machine that will train.

### Memory

Measured with the full capacities, after each agent had inserted more than 600,000 rows:

| | |
|---|---:|
| different games in all tiers | 4,543 |
| moves and actions of these games | 6.2 MiB |
| of this, moves before the starts | 0.2 MiB |
| of this, 3,035 games that only historical rows need | 4.2 MiB |
| indices of all tiers of four agents, 1,000,000 rows | 9.6 MiB |
| caches of rows | none |
| written to disk | nothing |
| peak resident memory of the whole benchmark before encoding, with PyTorch | 282 MiB |
| the same afterwards | 843 MiB |

**The number of rows does not limit the memory**, because one historical row keeps its complete game.
In the measurement, a game has about 34 historical rows, but in the worst case it has one:

- Measured: 50,000 different games of ordinary length with one row each add 112 MiB, 2,339 bytes for
  each, a third of it for objects.
- Projected from this, not measured: 446 MiB for four agents that have no such game in common.
- Calculated, not measured: a game of 400 plies after 559 moves has 3,118 bytes of moves and actions
  instead of about 1,590, so if every game were like this, it would be about 740 MiB.

**A long run approaches the worst case**, because later rows spread the same sample over more games.
Calculated for 120 games of 270 plies for each agent in a generation:

| Generations | Different historical games of an agent | Four agents, if they share none |
|---:|---:|---:|
| 13, as measured | 1,560 (measured: 1,522 to 1,540) | 14 MiB |
| 100 | 11,800 | 105 MiB |
| 400 | 31,100 | 277 MiB |
| 1,000 | 40,900 | 365 MiB |

So plan with about 450 MiB, and with 740 MiB if games are much longer. `stats()` reports
`sparse_episodes` and `sparse_bytes` (without objects), so a run can watch it.

A stress test with 3,000 recent and 100 historical rows committed 2,880 games in 60 generations and
replaced every recent tier at least 138 times. After each generation, exactly the games that a tier
needs were alive, at most 401. The slowest of 236 batches with 64 rows took 1.2 ms.
