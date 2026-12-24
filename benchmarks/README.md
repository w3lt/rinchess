# Benchmarks

`rinchess-bench` compares search configurations under identical conditions. Run
it from the repository root, in release mode, on an otherwise idle machine:

```sh
cargo build --workspace --release
target/release/rinchess-bench help
```

## Running experiments

```sh
# Fixed depth: how much work does a result take?
target/release/rinchess-bench run --depth 5 \
    --config alpha-beta --config 'ordered: alpha-beta-ordering' \
    --format csv --output depth5.csv

# Fixed nodes: how deep does a given amount of work reach?
target/release/rinchess-bench run --nodes 200000 \
    --config full --config 'windows: full aspiration_windows=true'

# Fixed time, on some of the positions
target/release/rinchess-bench run --movetime 100 --category pawn-endgame --config full

# The complete ablation study, about 90 seconds; replaces benchmarks/results/
target/release/rinchess-bench ablation
```

A configuration is a preset, settings, or both, optionally with a label. See
[the search architecture](../crates/rinchess-search/ARCHITECTURE.md) for all
settings. To measure one technique, compare two configurations that differ only
in it.

## Method

**Cold and warm.** By default every search is *cold*: the transposition table is
cleared before it, which is not timed, and no other state survives a search. With
`--warm` the table is kept from one search to the next, in the order of the
output, separately for each configuration. Each record says which it was.

**Reproducibility.** Cold searches limited by depth or nodes are deterministic.
With `--repeat` the program verifies this: if any result, variation, or counter
differs between passes, it fails. Node counts therefore need no repetition and
have no error. Time-limited searches are not reproducible.

**Timing.** Configurations take turns on each position and whole passes are
repeated, so drifts in machine speed affect all alike. The study reports the
median pass and the distance between the fastest and slowest.

**Output.** JSON and CSV contain one record per search: position, FEN,
configuration, evaluator, budget, decision, score, principal variation, depths,
node counts, time, cutoffs, and transposition table counters. Metadata gives the
processor, system, compiler found on the path, git revision, and whether there
were uncommitted changes. Scores are raw: centipawns, or `±(31000 - plies)` for a
mate.

## Positions

[`positions/research.txt`](positions/research.txt) contains 38 positions in 13
categories, each with a permanent identifier and its provenance. Opening
positions are given with the moves that lead to them, which a test replays.
All others were set up by hand for this project. Nothing was taken from an
existing test suite.

## Ablation study

[`results/ablation.md`](results/ablation.md) is generated, together with the raw
data next to it. It covers a common depth of 4 for all configurations, a depth of
6 for the optimized ones, and a budget of 500,000 nodes. The interpretation below
refers to those files.

### Correctness

Configurations A to G returned the same score in all 38 positions at both depths,
as they must. They sometimes chose different moves of equal value.

### Contributions

Totals are dominated by the few positions with the largest trees. The second
column therefore gives the median over positions of the node count relative to
the configuration before, and the third the range.

| Added technique     | Depth | Median nodes | Range        |
|---------------------|------:|-------------:|--------------|
| alpha-beta          | 4     | 0.07×        | 0.005 – 0.89 |
| move ordering       | 4     | 0.30×        | 0.03 – 1.00  |
| transposition table | 6     | 0.72×        | 0.43 – 1.01  |
| PVS                 | 6     | 0.91×        | 0.55 – 1.46  |
| iterative deepening | 6     | 1.13×        | 0.15 – 2.63  |
| aspiration windows  | 6     | 1.01×        | 0.43 – 1.40  |

- **Alpha-beta and move ordering** account for nearly all of the gain. Together
  they reduce the total at depth 4 to 0.6 % of the nodes and make the search
  about 100 times faster. The first move tried causes 97 % of the cutoffs with
  ordering and 32 % without.
- **Nodes per second mislead.** Ordering lowers the rate from 10.3 to 6.3 million
  nodes per second while making the search almost four times as fast.
- **The transposition table** saves few nodes at depth 4, where its overhead
  cancels the gain, and 30 % at depth 6.
- **Iterative deepening** costs more than it returns for a *fixed* depth this
  small. Its purpose is to make interruption useful, and its cost varies widely
  between positions.
- **Aspiration windows** make no clear difference here. They are therefore
  disabled in the `full` preset.
- **Quiescence search** evaluates different leaves, so its differences in score
  and move are intended. At depth 6, 87 % of all nodes belong to it, and the
  total is 2.2 times that of G.
- **Preset `full`**, which reuses deeper scores, needs about as many nodes as H
  in a cold search of this depth.

### The cost of correct draws

Quiescence search originally ignored repetition and the move counter, and a
history-dependent score from a deeper search could be stored without a trace of
that dependence. Both are fixed. The version before the fix, commit
`b520e60`, can be built and compared with the same commands. Medians of three passes for all 38 positions
and of five for endgames, taking turns between both versions:

| Experiment                          | Preset or change     | Nodes   | Time    |
|-------------------------------------|----------------------|--------:|--------:|
| 38 positions, depth 6               | without quiescence   | 0.0 %   | within noise |
| 38 positions, depth 6               | `full`               | +0.01 % | within noise |
| the same with the counter at 95     | `full`               | +1.4 %  | +4 %    |
| 10 endgames, depth 8                | `full`               | +3.5 %  | +2 %    |
| 10 endgames, depth 10               | exact-depth reuse    | +5.6 %  | +12 %   |
| 10 endgames, depth 10               | `full`               | +60 %   | +63 %   |

The noise is up to 4 %. The endgames are the categories `pawn-endgame`,
`rook-endgame`, and `zugzwang`; the counter was changed with a separate program.

The loss in endgames is real and has one main cause: *fewer reusable scores*.
Quiescence search may ask for a claim one or two plies beyond the horizon, so
scores depend on the history closer to the leaves, and long sequences of quiet
moves no longer share them. If the reach of declared moves is left out, which is
unsound, most of the difference disappears. It grows with depth and is very
uneven: `rook-02` alone accounts for 1.2 of the 1.4 million additional nodes at
depth 10. A smaller part is the time per node, since quiet evasions are now
compared with earlier positions.

The earlier numbers were partly the result of reusing scores that were not valid.
One position of the collection changed its score at depth 6: `queen-01`, from
+0.76 to +0.22. In the line the old search preferred, 1. Kf2 Qf4+ 2. Kg1, Black
has perpetual check on c1 and f4. Searches without a transposition table confirm
the new value.

### What the study does not show

- Nothing here measures playing strength. That needs games.
- Depths are not comparable between configurations with and without quiescence.
- Techniques were added in one order. Their contributions depend on it.
- The positions are few and were not sampled from games. Small differences should
  not be generalized.
- All times come from one virtual machine.
