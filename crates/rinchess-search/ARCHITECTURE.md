# Architecture of `rinchess-search`

This document explains the algorithms, why they are correct, and how to compare
them. API details are in the generated documentation
(`cargo doc --no-deps --open`).

| Module      | Responsibility                                                  |
|-------------|-----------------------------------------------------------------|
| `score`     | score range, mate distances                                     |
| `eval`      | the `Evaluator` trait, material and classical evaluation        |
| `config`    | `SearchConfig`, presets, validation, text format                |
| `limits`    | limits, time management, cancellation                           |
| `history`   | repetition and move-counter state along the current path        |
| `table`     | transposition table                                             |
| `ordering`  | move ordering, killer moves, history heuristic                  |
| `pv`        | principal variations                                            |
| `search`    | full-width, alpha-beta, and quiescence recursion                |
| `engine`    | iterations, aspiration windows, results: the public entry point |
| `reference` | independent oracle                                              |

The crate depends only on `rinchess-core`, allocates nothing in the recursion,
dispatches evaluators statically, and contains no `unsafe` code. No change to
the core was necessary.

```rust
use rinchess_core::Game;
use rinchess_search::{
    ClassicalEvaluator, Decision, Preset, SearchControl, SearchEngine, SearchLimits,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Derive an experiment from a preset.
    let mut config = Preset::AlphaBetaOrderingTable.config();
    config.principal_variation_search = true;

    let mut engine = SearchEngine::new(ClassicalEvaluator::default(), config)?;
    let result = engine.search(&Game::new(), SearchLimits::depth(4))?;
    println!("{} after {} nodes", result.score, result.stats.total_nodes());

    // Progress reports, and a handle that other threads can use to stop.
    engine.set_config("full aspiration_windows=true".parse()?)?;
    let control = SearchControl::new();
    let limits = SearchLimits::nodes(20_000);
    let result = engine.search_with(&Game::new(), limits, &control, |iteration| {
        println!("{}: {}", iteration.depth, iteration.principal_variation);
    })?;
    assert!(matches!(result.decision, Some(Decision::Play(_))));
    Ok(())
}
```

## Conventions

**Scores.** A `Score` is an integer in centipawns from the point of view of the
side to move. No floating-point arithmetic is involved in searching.

| Value                    | Meaning                                  |
|--------------------------|------------------------------------------|
| `±32000`                 | infinity: only a window bound            |
| `31000 - n`              | mate given in `n` plies, `n ≤ 1000`      |
| `-31000 + n`             | mated in `n` plies                       |
| `-29999 … 29999`         | ordinary evaluation (clamped to it)      |

The range is symmetric, so negation is exact, and every value fits in 16 bits.
Faster mates are worth more and slower defeats cost less, so maximizing scores
is enough to prefer both.

During a search `n` counts from the root. The UCI adapter converts plies to
moves: `mate ⌈n/2⌉` or `mate -⌈n/2⌉`.

**Nodes.** A node is a position visited: the root, and one for every move made.
A leaf counts as a quiescence node if quiescence search is enabled and as an
ordinary node otherwise, never as both. Node limits apply to the sum and are
exact.

**Ply and depth.** *Ply* is the distance from the root, *depth* the number of
plies left to the horizon. The greatest depth is 128, and no line, quiescence
included, exceeds 256 plies.

## What the search computes

The reference search (`reference.rs`) defines the correct result. For a game `g`
with the side to move and depth `d`:

```text
V(g, d) = -mate                       if g ended by checkmate
        = 0                           if g ended as a draw
        = max(claim(g), L(g))         if d = 0
        = max(claim(g), max over legal m of max(claim(g, m), -V(g + m, d - 1)))

claim(g)    = 0 if the player can claim a draw now, else -∞
claim(g, m) = 0 if the player can claim a draw by declaring m, else -∞
```

`L` is the leaf value: the static evaluation, or the quiescence value `Q(g, 0)`
described below.

The reference is implemented directly on `rinchess_core::Game`, which already
knows every rule. It is slow and uses none of the code it checks.

A technique is **result-preserving** if a completed fixed-depth search still
returns exactly `V`. This distinction organizes the configuration:

| Setting                      | Effect on the score of a completed search      |
|------------------------------|------------------------------------------------|
| `alpha_beta`                 | none                                           |
| `order_*`, `killer_moves`, `history_heuristic` | none                         |
| `transposition_table` with `tt_score_reuse=never` or `exact-depth` | none     |
| `principal_variation_search` | none                                           |
| `iterative_deepening`        | none                                           |
| `aspiration_windows`         | none                                           |
| `quiescence`, `quiescence_max_ply` | **changes `L`**, a different problem     |
| `tt_score_reuse=at-least-depth` | **may use deeper values** than requested    |

Between equally good moves, any technique may change which one is returned.

## Configuration

`SearchConfig` is a plain struct, checked by `validate` before an engine accepts
it. It prints as `key=value` pairs and parses back to an equal value, which is
how experiments record it. A preset name may start the text, and later settings
modify it: `alpha-beta-ordering quiescence=true`.

| Preset                   | Adds                                                |
|--------------------------|-----------------------------------------------------|
| `plain-negamax`          | nothing: visits the full tree                       |
| `alpha-beta`             | pruning, moves in generation order                  |
| `alpha-beta-ordering`    | promotions, MVV-LVA, killers, history               |
| `alpha-beta-ordering-tt` | table for moves and same-depth scores               |
| `full` (default)         | quiescence, iterative deepening, PV move, PVS, reuse of deeper scores |

Aspiration windows are off in `full` and enabled with
`aspiration_windows=true`.

Dependencies, with violations rejected rather than ignored:

- Everything except quiescence and iterative deepening requires `alpha_beta`,
  because its only effect is to help pruning.
- `aspiration_windows` and `order_pv` require `iterative_deepening`, which
  supplies the estimate and the variation.
- `order_tt` and `tt_score_reuse` require `transposition_table`, and the table
  requires at least one of them.
- Without `iterative_deepening`, a search needs a depth limit, because it has no
  result until it is finished. This is checked per search.

Plain negamax has its own recursion, so its cost is not affected by code for
pruning. In the alpha-beta recursion each option is tested at one place, and
these well-predicted branches are the only cost of configurability. Whether
quiescence prunes is a compile-time parameter.

## Negamax

**Idea.** What is good for one player is equally bad for the other, so one
function can serve both by negating the values of the children.

**Correctness.** By definition of `V`. Checkmate, stalemate, and dead positions
are recognized before anything else, so evaluators never see them.

**Cost.** `b^d` leaves for `b` moves per position. `plain-negamax` measures it.

**Implementation.** One `Position` is changed in place by make and unmake.
Moves of all nodes on the path share one preallocated stack.

## Alpha-beta pruning

**Idea.** Once a move refutes a position, its other moves are irrelevant.

**Formulation.** The search is *fail-soft*. With window `(α, β)` it returns `s`:

```text
α < s < β   ⇒  V = s        exact
s ≤ α       ⇒  V ≤ s        fail low
s ≥ β       ⇒  V ≥ s        fail high

search(node, d, α, β):
    best ← -∞
    for each move m:
        s ← -search(node + m, d - 1, -β, -α)
        best ← max(best, s);  α ← max(α, s)
        if α ≥ β: break
    return best
```

**Correctness.** By induction on `d`. A child is searched with the negated
window, so its bound becomes the opposite bound for the parent. A cutoff occurs
only when the opponent already has an alternative worth no less. With the window
`(-∞, ∞)` the result is exact. The implementation relies on scores being
integers and strictly inside the infinities.

**Cost.** Between `b^d` with the worst order and about `2·b^(d/2)` with the best
(Knuth and Moore, 1975).

**Switch.** `alpha_beta`. Compare presets `plain-negamax` and `alpha-beta`.

## Quiescence search

**Idea.** A static evaluation in the middle of an exchange is meaningless. The
leaf value becomes a small search of its own, `Q`:

```text
Q(g, n) = -mate or 0                  if g ended by checkmate or as a draw
        = max(claims(g), max over legal m of -Q(g + m, n + 1))        if in check
        = max(claims(g), eval(g),
              max over captures and promotions m of -Q(g + m, n + 1)) otherwise

claims(g) = 0 if a draw can be claimed now or by declaring any legal move,
            else -∞
```

**Assumption.** The option `eval(g)`, *standing pat*, supposes that some quiet
move is at least as good as doing nothing. Zugzwang violates this, which is
accepted. In check it would be plainly wrong, since the side to move has no free
choice, so all evasions are searched instead.

**Termination.** Captures and promotions are finite, but consume plies. From
`quiescence_max_ply` (default 32) plies beyond the horizon, positions that are
not in check are no longer searched: `n` limits the last line of the definition.
Beyond that only an unbroken sequence of checks and counterchecks can continue.
If one ever reached ply 256, it would be scored as a draw. A small limit makes
`Q` cheaper and cruder.

**Draws and history.** Every draw rule applies as in the main search, with the
same history: positions of the game, of the main search, and of quiescence search
itself all count. Two kinds of quiet moves matter although captures dominate:

- *Evasions* are made and advance both the repetition count and the move counter.
  They go through the same function as moves of the main search, `play`, so the
  rules exist only once.
- *Declared moves.* A player who is not in check may claim a draw with a quiet
  move that quiescence search does not try. If standing pat is worth less than
  0, `can_claim_with_quiet_move` looks for one. The moves are generated only if
  the counter stands at 99 or if some position since the last irreversible move
  occurred twice, since no claim is possible otherwise.

A claim is a lower bound of 0 like standing pat, never a result. Captures and
evasions that are worth more are still found.

**Scope.** There is no delta pruning, no exchange evaluation, no search of
checks, and no table lookup in quiescence.

**Cost.** Usually most of the nodes. The effective branching factor is small.
Keeping the history costs a few instructions per capture, because a capture
leaves nothing to compare with.

**Switch.** `quiescence`. It changes the problem, so compare scores only between
configurations that agree on it.

## Move ordering

**Idea.** Pruning is best if the best move comes first.

| Priority | Moves                                    | Setting             |
|---------:|------------------------------------------|---------------------|
| 1        | principal variation of the last iteration | `order_pv`         |
| 2        | move from the transposition table        | `order_tt`          |
| 3        | queen promotions, by captured piece      | `order_promotions`  |
| 4        | captures, by MVV-LVA                     | `order_captures`    |
| 5        | two killer moves of the same ply         | `killer_moves`      |
| 6        | other quiet moves, by history score      | `history_heuristic` |
| 7        | underpromotions                          | `order_promotions`  |

Underpromotions come last, unlike in the usual scheme of trying all promotions
first, because they are almost never better than a queen. Moves whose technique
is disabled rank with the quiet moves.

*MVV-LVA* prefers the most valuable victim, then the least valuable attacker; the
victim of an en passant capture is a pawn. *Killers* are the last two quiet moves
that caused a cutoff at the same ply. *History* scores count cutoffs by color,
origin, and destination. A cutoff at depth `d` adds `d²` to the move and
subtracts it from the quiet moves tried before it, using

```text
h ← h + b - h·|b| / 16384
```

which keeps `|h| ≤ 16384` and lets old results fade.

**Correctness.** Ordering only permutes the legal moves. Remembered moves act by
being equal to a generated legal move, so stale ones have no effect and no move
is searched twice. Ties are broken by generation order, which makes the order a
function of the position and the state of the heuristics.

**Lifetime.** Killers, history, and the previous variation start empty in every
search and persist through its iterations.

**Cost.** Selecting the next best move is linear in the number of moves, and
cutoffs make most selections unnecessary.

## Transposition table

**Idea.** Different move orders reach the same position; its result can be
reused, or at least its best move tried first.

**Entries** of 24 bytes hold the full 64-bit Zobrist hash, a 64-bit history
context, the best move, score, depth, reach, bound type, and generation. Buckets have
four entries, selected by the upper bits of the hash.

**Probing.** A stored score may replace a search if its depth is acceptable, its
history context matches, and its bound decides:

```text
exact:  s ≤ α or s ≥ β       lower bound:  s ≥ β       upper bound:  s ≤ α
```

An exact score *inside* the window would also be valid. It is deliberately not
used, so that every node of the principal variation is searched and the variation
is always complete.

**Depth.** `exact-depth` accepts only equal depths, which preserves the result of
fixed-depth search. `at-least-depth` also accepts deeper ones, which is the usual
practice and stronger, but a "depth 6" result may then contain values of depth 7.
`never` keeps only the ordering benefit.

**Mate scores** are stored relative to the node. If mate is `n` plies from the
root and the node at ply `p`, the entry says `n - p`, and a node at ply `q` reads
`n - p + q`. The shift is strictly increasing on scores, so bounds stay bounds.

**Replacement.** The same position is overwritten, keeping its old move if the
new result has none. Otherwise the first unused entry is taken, or else the one
from an older search, with less depth, and in the lower slot, in this order of
importance. This is deterministic.

**Collisions.** Positions with equal hashes are confused. With 64 bits this is
improbable but possible, and it can only affect scores, since moves are matched
against the legal ones.

**Interruption.** A node is stored only after all its children have been
completed. An interrupted search therefore leaves only true entries.

**Memory** is allocated once, never exceeds the configured size, and is reported
as an error if unavailable.

### History-dependent scores

The hash does not cover the game's history, but `V` depends on it: the same
position can be a draw by repetition on one path and winning on another. Skipping
storage at the repeated node is not enough, because the draw score propagates to
its ancestors, and because a stored history-free score is equally wrong where the
history would allow a repetition. This is the *graph history interaction* problem.

The solution here is to store with each score what it needs from the history,
and to reuse it only where the history provides the same. This has two parts.

**The reach** `r` of a search is the largest number of plies after which it asked
whether a draw can be claimed, counting only lines of reversible moves from the
node. Each node measures it while it is searched:

```text
reach(node) = max over searched moves m of
                0                        if m is irreversible
                1 + reach(node + m)      otherwise
reach(leaf) = 0, or 1 if quiescence search looked for a declared move
reach(node decided by a table entry) = reach of the entry
```

The reach is not the depth. Quiescence search asks beyond the horizon: usually
one or two plies, but without a fixed limit in a series of counterchecks. With
`at-least-depth`, a score from a deeper search brings its own reach into a node
of smaller depth. On the other hand, captures and pawn moves cut lines short.

**The context** identifies whatever part of the history can influence a search
with reach `r`, computed in constant time:

1. *Repetition* matters if a position since the last pawn move or capture has
   already occurred twice, or if `r` is large enough for the search to repeat an
   earlier position twice by itself.
2. *The move counter* `c` matters if `c + r ≥ 100`.
3. If neither matters, the context is zero. Otherwise it is a hash of the
   multiset of reversible predecessors, of the counter, or of both.

An entry stores the reach `r` and the context for `r`. A probe computes its own
context for the *stored* `r` and compares.

*Correctness.* The searched tree is a proof of the stored bound. All its claims
were decided within `r` reversible plies. Equal contexts for `r` mean that every
such question has the same answer in the new history, so the same tree proves the
same bound there. Nothing is assumed about how the tree was found.

For the second half of the first rule: let a predecessor `Q` lie `s` plies back,
having occurred once. A draw needs two more visits. The first closes a cycle of
`s + i` plies; no player can restore a position in one move, so cycles are even
and at least four plies long. The second visit takes at least four more. The
earliest ply at which it can matter is thus

| Reversible predecessors | 0     | 1 | 2 | 3 or more |
|-------------------------|-------|--:|--:|----------:|
| Earliest ply            | never | 7 | 6 | 5         |

A unit test enumerates complete move trees and confirms both that a zero context
is always truthful and that these numbers are attained, so the rule is not more
cautious than necessary for its form.

**Trade-offs.** Correctness costs table hits, for three reasons:

- With quiescence search, reaches are larger than depths, so contexts become
  specific one or two plies closer to the horizon, where most nodes are.
- At greater depths, transpositions between quiet lines are not recognized unless
  they pass through the same set of positions.
- A context covers the whole reversible history, including positions that could
  not actually be reached again.

The effect is measured in `benchmarks/README.md`. The alternatives were to ignore
the history, which returns wrong scores, or not to store affected scores at all,
which loses more. Measuring the reach costs a comparison per move and no memory:
the byte for it was gained by storing the move more compactly.

For strict experiments, `tt_score_reuse=never` removes scores from the picture
entirely.

**Switch.** `transposition_table`, `order_tt`, `tt_score_reuse`, `hash_mib`.

## Iterative deepening

**Idea.** Search depth 1, 2, 3, and so on. Early iterations are cheap and order
the moves of later ones, and there is always a result to return.

**Correctness.** Each iteration is a complete search. If one is interrupted, its
partial result is discarded and the last completed iteration is returned. If not
even depth 1 was completed, the result has `completed_depth = 0`, the first legal
move, and the static evaluation.

**Cost.** With growth `r` per ply, earlier iterations add a factor of about
`r / (r - 1)`, which better ordering often more than repays.

**Switch.** `iterative_deepening`. Without it only the final depth is searched.

## Principal variation search

**Idea.** If the first move is the best, it suffices to show that every other one
is not better. A *null window* `(α, α + 1)` does this with the fewest nodes
(Marsland and Campbell, 1982).

```text
first move:   s ← -search(child, d - 1, -β, -α)
other moves:  s ← -search(child, d - 1, -α - 1, -α)
              if α < s < β: s ← -search(child, d - 1, -β, -α)
```

**Correctness.** Scores are integers, so nothing lies strictly inside the null
window. If `s ≤ α`, the move is not better. If `s ≥ β`, the lower bound already
justifies a cutoff. Otherwise the repeated search gives the exact value and its
variation. In a null-window node `β = α + 1`, so no repetition is ever needed.

**Cost.** Saves nodes if ordering is good and wastes them if it is not. The
statistic `pvs_researches` counts repetitions.

**Switch.** `principal_variation_search`.

## Aspiration windows

**Idea.** The score rarely changes much between iterations, so a narrow window
around the last one prunes more.

```text
α, β ← last ± margin
loop:
    s ← search(root, d, α, β)
    if α < s < β: return s
    margin ← 2·margin
    if fourth failure or s is a mate: α, β ← -∞, ∞
    else if s ≤ α: α ← s - margin
    else:          β ← s + margin
```

**Correctness.** Only a score strictly inside the window is accepted, and that is
exact. The full window cannot fail, so the loop ends. It is also used directly
if the last score was a mate, since mate scores jump. An interruption in any
repetition returns the last completed iteration.

**Switch.** `aspiration_windows` and `aspiration_margin` (default 30). The
statistic `aspiration_researches` counts failures.

## Draws

Automatic draws end the game in the search as in `Game`: stalemate, dead
position, fivefold repetition, and the seventy-five-move rule, with checkmate
taking precedence. All draws are worth 0; there is no contempt.

Threefold repetition and the fifty-move rule are **options** of a player, not
results. A player who can claim a draw is worth *at least* 0. FIDE also allows a
claim together with an intended move, which gives the simplification used in
`search.rs`:

> If the position after move `m` is claimable, `m` is worth exactly 0 to the
> player making it, unless it mates.

*Proof.* Declaring `m` and claiming guarantees 0. Playing `m` instead lets the
opponent claim, so the opponent gets at least 0 and the player at most 0. ∎

The position needs no search, yet nothing is forced: the player still chooses the
best among all moves. The reference search does not use this argument, so tests
confirm it.

At the root, positions from before the search count for repetitions, and a claim
may be possible without any move. The result is a `Decision`:

- `Play(move)`,
- `ClaimDraw(claim)`, if no move is better than a draw that is available now,
- `ClaimDrawWith(claim, move)`, if the best move is worth 0 because of a claim.

`best_move` is what to play if claiming is impossible, as in UCI.

A second occurrence is *not* scored as a draw, although many engines do so to
save effort. Repetitions are found by comparing hashes with those of earlier
positions since the last irreversible move.

## Limits

| Limit                  | Behavior                                                |
|------------------------|---------------------------------------------------------|
| `depth`                | last iteration; at least 1, at most 128                 |
| `nodes`                | exact; the search never visits more                     |
| `move_time`            | interrupted at this time, less the overhead             |
| `clock`                | budget derived as below                                 |
| `SearchControl::stop`  | polled every 1024 nodes                                 |

```text
available = remaining - overhead
target    = available / moves_to_go + ¾ increment      (30 moves if unknown)
maximum   = min(3·target, ¾·available)
```

No iteration starts after half the target, and a running one is interrupted at
the maximum. Both are at least 1 ms. With a clock, the search also ends once it
has a mate that no deeper search can improve. Time comes from a monotonic clock.

A search with only depth and node limits never looks at the clock, so cold runs
are identical down to every counter.

Interruption unwinds the recursion through the ordinary unmake path. After every
iteration, completed or not, the engine asserts that the position's hash, the
history, and the move stack are those of the root, also in release builds.

## Evaluation

An `Evaluator` maps a position to a score for the side to move. It must depend
only on placement, side to move, castling rights, and en passant, not on the move
counters, because the transposition table does not distinguish those.

`MaterialEvaluator` counts pawn 100, knight 320, bishop 330, rook 500, and
queen 900, all configurable.

`ClassicalEvaluator` sums eight terms, each computed as White minus Black:

| Term             | Measures                                                    |
|------------------|-------------------------------------------------------------|
| `Material`       | piece values as above                                       |
| `PieceSquares`   | placement, by formulas such as distance from the center     |
| `BishopPair`     | two or more bishops                                         |
| `PassedPawns`    | foremost pawns that no enemy pawn can stop, by rank         |
| `IsolatedPawns`  | pawns without a friend on a neighboring file                |
| `DoubledPawns`   | every pawn beyond the first on a file                       |
| `Mobility`       | attacked squares without own pieces or enemy pawn control   |
| `KingSafety`     | missing pawn cover, and weighted attackers near the king    |

Every term has a middlegame and an endgame value, interpolated by the remaining
pieces:

```text
phase = min(24, knights + bishops + 2·rooks + 4·queens)
term  = (middlegame · phase + endgame · (24 - phase)) / 24
```

Each term is interpolated separately and rounded toward zero. `breakdown` thus
returns contributions that add up *exactly* to the evaluation, and exchanging the
colors negates each one exactly. The evaluation is also symmetric under
left-right mirroring.

All parameters are original, chosen by hand and untuned. They are public fields
of `ClassicalWeights`, and terms can be switched off with `set_enabled`.

## Testing

| Suite              | Establishes                                                 |
|--------------------|-------------------------------------------------------------|
| `equivalence.rs`   | 19 result-preserving configurations equal the reference on random games with real histories, with every principal variation replayed and its final position checked against the score |
| `table.rs`         | the table changes nothing at depths beyond the reference's reach |
| `tactics.rs`       | mates confirmed by a separate solver, and other known results |
| `draws.rs`         | claims, repetition, and finished games                      |
| `quiescence.rs`    | every draw rule inside quiescence search, on positions where a single line decides the score; equal positions with different histories and counters in one table |
| `interruption.rs`  | limits at every node count of small searches                |
| `evaluation.rs`    | symmetry, individual terms, interpolation                   |

The suites were checked by injecting faults into the search, such as ignoring the
history context, understating the reach, omitting the ply shift of mate scores,
or standing pat in check, and confirming that each makes a test fail.

## Known limitations

- Search is single-threaded, and there is no selective pruning, reduction, or
  extension. Playing strength is therefore limited. It has not been measured.
- History contexts forgo transpositions, which costs most in deep endgames with
  long sequences of quiet moves; see `benchmarks/README.md`.
- A repetition is only recognized when it can be claimed, so avoiding or seeking
  one is seen late.
- Evaluation is untuned and computed from scratch in every leaf.
- Dead positions are recognized only by material, as in the core.
- Quiescence search does not try checks or quiet threats, so it sees a perpetual
  check only once the draw can be claimed.
- Without quiescence search, a leaf is worth its static evaluation or an existing
  claim. A claim that needs a declared move is only seen one ply earlier.

## References

- D. E. Knuth and R. W. Moore, *An Analysis of Alpha-Beta Pruning*, Artificial
  Intelligence 6 (1975).
- T. A. Marsland and M. Campbell, *Parallel Search of Strongly Ordered Game
  Trees*, ACM Computing Surveys 14 (1982).
- J. Schaeffer, *The History Heuristic and Alpha-Beta Search Enhancements in
  Practice*, IEEE PAMI 11 (1989).
- A. Kishimoto and M. Müller, *A General Solution to the Graph History
  Interaction Problem*, AAAI (2004).
- *FIDE Laws of Chess*, articles 5 and 9.
- [Chess Programming Wiki](https://www.chessprogramming.org) for terminology.
