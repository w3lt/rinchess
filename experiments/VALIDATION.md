# Validation experiments

These experiments test the arena, not the engines. Their budgets are small, and
their Elo differences hold only between these variants, for this budget and these
openings.

## Method

All results in this document come from one build of the clean revision
`86e8cf637caae23794251ff3f37bbde6f0c5e55c`, made in a separate worktree with nothing
uncommitted. Each manifest records this revision and `git_dirty = false`. The runs
took place on 2026-12-25 on a virtual machine with 4 cores of an Apple M4 Pro, macOS,
rustc 1.98.0, release build. To repeat them:

```sh
git worktree add --detach ../rinchess-validation 86e8cf6
cd ../rinchess-validation
cargo build --workspace --release --locked
target/release/rinchess-arena run experiments/configs/classical-vs-material.toml
```

*Raw results* are all completed games, `*` being those cut off at `max_plies` without
a result. *Paired inference* uses only opening pairs in which both games count. By
default a cut-off game does not, so its pair is left out. Pair counts, Elo, and
intervals refer to these pairs only. Intervals are 95% bootstrap intervals over
opening pairs with 10,000 samples.

## Results

| Experiment | Budget per move | Raw results | Pairs used | Pairs 0, ½, 1, 1½, 2 | Relative Elo |
|------------|-----------------|-------------|-----------:|----------------------|--------------|
| **A** [Classical vs Material](configs/classical-vs-material.toml) | 20,000 nodes | 80 games: +74 =3 −2 *1 | 39 of 40 | 0, 0, 2, 3, 34 | +531 [+402, +755] |
| **B** [with vs without quiescence](configs/quiescence.toml) | 20,000 nodes | 80 games: +73 =2 −5 | 40 of 40 | 0, 0, 5, 2, 33 | +436 [+328, +636] |
| **D** [native vs UCI](configs/native-vs-uci.toml) | 20,000 nodes | 20 games: +10 =0 −10 | 10 of 10 | 0, 0, 10, 0, 0 | 0, no interval |
| [Classical vs Material over UCI](examples/rinchess-uci.toml), first run | 2 s + 0.02 s | 20 games: +20 =0 −0 | 10 of 10 | 0, 0, 0, 0, 10 | +∞, no interval |
| the same, second run | 2 s + 0.02 s | 20 games: +19 =0 −1 | 10 of 10 | 0, 0, 1, 0, 9 | +512 [+301, +∞] |

No game was lost on time, by an illegal move, or by a crash.

**A and B** show large effects in the expected direction. Both intervals exclude 0
clearly. Their sizes are uncertain: at such one-sided scores, few games decide the
estimate. In B both engines may visit equally many nodes. Without quiescence search
these reach deeper, yet that engine loses.

**C, reproducibility.** [reproducibility.toml](configs/reproducibility.toml) was run
twice with 2 workers and once with 4. All 24 games, with 1,644 decisions,
were identical in opening, colors, identifiers, moves, result, evaluations, depths,
node counts, and variations. Only times differ. Two games were cut off after 300
plies. With 4 pairs per pairing, this experiment says nothing about strength.

**D, equivalence.** RinChess inside the arena and as a separate UCI process chose
the same moves in all games: both games of each of the 10 pairs were identical
(2,836 moves in total). Hence every pair is worth exactly one point. This also
confirms that both receive the same history and budget.

**On a clock,** the two runs played the same schedule but different games, as
expected of timed budgets. They ran at the same time, with one worker each. If all
pairs have the same score, the variance is unknown and there is no interval. An
infinite bound means that some bootstrap samples contain only wins. With 10 pairs,
these intervals are rough.

**Recovery.** Experiment A was interrupted with SIGINT after 35 games and resumed.
All 80 games equal those of the uninterrupted run.

## Experiment A under both cut-off policies

The experiment was played twice: with `max_plies = "exclude"`, the default, and with
`max_plies = "draw"` in
[classical-vs-material-draw.toml](configs/classical-vs-material-draw.toml), which
counts a cut-off game as half a point. All 80 games were identical, so only the
evaluation differs.

|                         | `exclude` (default) | `draw`           | `draw` − `exclude` |
|-------------------------|--------------------:|-----------------:|-------------------:|
| Raw results             | +74 =3 −2 *1        | +74 =3 −2 *1     | none               |
| Pairs used              | 39                  | 40               | +1                 |
| Games used              | 78: +73 =3 −2       | 80: +74 =3 −2 *1 | +2                 |
| Pairs left out          | 1                   | 0                | −1                 |
| Pairs 0, ½, 1, 1½, 2    | 0, 0, 2, 3, 34      | 0, 0, 2, 4, 34   | one more at 1½     |
| Score                   | 95.51%              | 95.00%           | −0.51 points       |
| 95% interval            | [91.03%, 98.72%]    | [90.63%, 98.75%] | −0.40, +0.03 points |
| Relative Elo            | +531.2              | +511.5           | −19.7              |
| 95% interval            | [+402.5, +754.6]    | [+394.1, +759.1] | −8.4, +4.5         |

The difference comes from one pair, on the opening `semi-slav-botvinnik`. Classical
won with White, and the game with Black was cut off after 400 plies. Under `draw`
this pair is worth 1½ points. Under `exclude` it is left out, including the finished
game. The change of 20 Elo is small compared with the width of either interval, but
it is an effect of the policy and not of the engines.

## Independent checks

`python-chess` 1.11.2 read the exported PGN of A (both policies), B, C, and D, 332
games. It accepted every move and agreed with every checkmate, repetition, and
fifty-move draw. The pairs used, pentanomial counts, scores, and Elo differences of A
(both policies) and B agree with a separate calculation in NumPy from the raw game
records. Its bootstrap with 400,000 samples gives the same intervals to the digits
shown.

## Resources

| Run                                         | Workers | Time    | CPU time | Peak memory of the arena |
|---------------------------------------------|--------:|--------:|---------:|-------------:|
| A: 80 games, `exclude`                      | 4       | 6.4 s   | 18.8 s   | 143 MB       |
| A: 80 games, `draw`                         | 4       | 5.6 s   | 18.3 s   | 143 MB       |
| B: 80 games                                 | 4       | 5.6 s   | 20.4 s   | 142 MB       |
| D: 20 games                                 | 2       | 5.0 s   | 8.3 s    | 40 MB        |
| Clock, UCI: 20 games, first run             | 1       | 101 s   | 100.3 s  | 37 MB        |
| 200 games of 100 nodes per move against random moves | 4 | 1.2 s   | 0.4 s    | 10 MB        |
| 4,000 games of the same | 4 | 22.4 s  | 9.6 s    | 14 MB        |

CPU time includes engine processes, memory does not. In A and B, 128 MB of the
memory are 8 transposition tables of 16 MiB. The last two rows show that
memory hardly grows with the number of games, and that the arena itself needs about
5 ms per game, mostly waiting for the disk.

Extrapolated, not measured, for 1,000 opening pairs (2,000 games) between similar
engines on this machine:

| Budget                | Workers | Estimate        |
|-----------------------|--------:|-----------------|
| 20,000 nodes          | 4       | 2 to 3 minutes  |
| 200,000 nodes         | 4       | 20 to 30 minutes |
| 2 s + 0.02 s          | 1       | about 3 hours   |
| 10 s + 0.1 s          | 1       | about 14 hours  |

Closely matched engines play longer games, so expect more. A suite with 1,000
openings would be needed as well.
