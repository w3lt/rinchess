# Validation experiments

These experiments test the arena, not the engines. Their budgets are small, and
their Elo differences hold only between these variants, for this budget and these
openings.

All ran on 2026-12-24 on a virtual machine with 4 cores of an Apple M4 Pro, macOS,
rustc 1.98.0, release build, from revision `9d31289` with the arena uncommitted.
Intervals are 95% bootstrap intervals over opening pairs.

| Experiment | Budget per move | Games | Result | Pairs 0, ½, 1, 1½, 2 | Relative Elo |
|------------|-----------------|------:|--------|----------------------|--------------|
| **A** [Classical vs Material](configs/classical-vs-material.toml) | 20,000 nodes | 80 | +74 =3 −2, 1 cut off | 0, 0, 2, 4, 34 | +512 [+394, +759] |
| **B** [with vs without quiescence](configs/quiescence.toml) | 20,000 nodes | 80 | +73 =2 −5 | 0, 0, 5, 2, 33 | +436 [+328, +636] |
| **D** [native vs UCI](configs/native-vs-uci.toml) | 20,000 nodes | 20 | +10 =0 −10 | 0, 0, 10, 0, 0 | 0, no interval |
| [Classical vs Material over UCI](examples/rinchess-uci.toml), first run | 2 s + 0.02 s | 20 | +18 =2 −0 | 0, 0, 0, 2, 8 | +512 [+338, +∞] |
| the same, second run | 2 s + 0.02 s | 20 | +19 =1 −0 | 0, 0, 0, 1, 9 | +636 [+436, +∞] |

No game was lost on time, by an illegal move, or by a crash. The game cut off after
400 plies counts as half a point.

The two runs on a clock played the same schedule but different games, as expected of
timed budgets. An infinite bound means that some bootstrap samples contain only
wins. With 10 pairs, these intervals are rough.

**A and B** show large effects in the expected direction. Both intervals exclude 0
clearly. Their sizes are uncertain: at such one-sided scores, few games decide the
estimate. In B both engines may visit equally many nodes. Without quiescence search
these reach deeper, yet that engine loses.

**C, reproducibility.** [reproducibility.toml](configs/reproducibility.toml) was run
twice with 2 workers and once with 4. All 24 games, with 1,644 decisions,
were identical in opening, colors, identifiers, moves, result, evaluations, depths,
node counts, and variations. Only times differ.

**D, equivalence.** RinChess inside the arena and as a separate UCI process chose
the same moves in all games: both games of each of the 10 pairs were identical
(2,836 moves in total). Hence every pair is worth exactly one point. This also
confirms that both receive the same history and budget.

**Recovery.** Experiment A was interrupted with SIGINT after 35 games and resumed.
All 80 games equal those of the uninterrupted run.

**Independent checks.** `python-chess` 1.11.2 read the exported PGN of A, B, C, and
D, 252 games with 25,603 plies including openings. It accepted every move and
agreed with every checkmate, repetition, and fifty-move draw. Scores, pentanomial
counts, and intervals agree with a separate calculation in NumPy.

## Resources

| Run                                         | Workers | Time    | CPU time | Peak memory of the arena |
|---------------------------------------------|--------:|--------:|---------:|-------------:|
| A: 80 games                                 | 4       | 5.6 s   | 18.3 s   | 142 MB       |
| B: 80 games                                 | 4       | 5.6 s   | 20.4 s   | 142 MB       |
| D: 20 games                                 | 2       | 4.7 s   | 8.3 s    | 40 MB        |
| Clock, UCI: 20 games                        | 1       | 98 s    | 97.8 s   | 37 MB        |
| 200 games of 100 nodes per move against random moves | 4 | 1.1 s   | 0.4 s    | 10 MB        |
| 4,000 games of the same | 4 | 21.1 s  | 8.5 s    | 14 MB        |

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
