# Architecture of the networks in `rinchess_rl.model`

This document defines the action-value networks: their inputs, one block, the decoder, and
every engineering choice. How to use them is described in [README.md](README.md), and the
tensors they read in
[the contract](../crates/rinchess-rl/ARCHITECTURE.md#tensor-contract-version-1).

The question behind them is whether an agent can learn what a square is worth in context,
from the geometry of the board, the pieces, and their interactions. Therefore all 64 squares
stay visible until an action is scored, also empty ones, and no material values, tactical
motifs, or bonuses for squares are given. **Nothing is trained yet**; the learner is defined in
[LEARNING.md](LEARNING.md). The architecture alone
says nothing about what a network learns, and names such as "influence" describe the
computation only.

```text
Observation ── prepare ──> ModelInputs ──> encoders ──> L blocks ──> decoder ──> head ──> Q [B, M]
   NumPy      (no gradient)                 X h G R      X h G R      actions
```

| Module | Responsibility |
|---|---|
| `config` | all options, presets, contradictions |
| `inputs` | from an observation to tensors: packed pieces, scaled relations |
| `layers` | attention, feed-forward layers, initialization, checkpointing |
| `encoders` | squares, history, pieces, context |
| `edges` | the state of ordered pairs of pieces |
| `influence` | pieces write to squares |
| `backbone` | one block, the global tokens, and the baseline A0 |
| `decoder` | actions, both decoders, both heads, greedy selection |
| `network` | the complete network and the factory |
| `ablations`, `diagnostics`, `storage`, `validity` | comparisons, sizes of activations and gradients, files, marks on networks in an unknown state |

## Symbols

`B` boards, `H` positions, `M` actions, `P` the largest number of pieces in the batch (at
least 1), `K` global tokens, `L` blocks, `C` channels of explicit relations. Widths: `D` for
pieces, global tokens, and actions, `S` for squares, `E` for pairs of pieces.

| Preset | D | S | E | K | L | Heads | Decoder blocks | Pairs read with width | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tiny` | 64 | 32 | 8 | 4 | 3 | 8 | 1 | 16 | 697,420 |
| `small`, the default | 128 | 64 | 16 | 4 | 6 | 8 | 2 | 32 | 5,305,254 |
| `base` | 256 | 128 | 32 | 4 | 8 | 8 | 2 | 64 | 27,001,714 |

## Inputs

`prepare(observation, config, device, perspective=...)` is the only place that knows NumPy. It moves the
arrays to the device and calls `assemble`, which only uses tensors. Exported agents contain `assemble` and
the network, see [the crate that plays them](../crates/rinchess-inference/ARCHITECTURE.md). So in both, no
size of a batch may become a constant.
The caller has to state the perspective, because the arrays do not show it, and only
`"actor"` is accepted. Black's board is already reflected; nothing is reflected again.

- Occupied squares are packed in ascending order. `piece_slot` leads back from a square to
  its piece, and to slot `P` for empty squares and for square 64.
- The channels of `pair_channels` are divided by their largest value: 7 for files, ranks,
  and the Chebyshev distance, 14 for the Manhattan distance, 6 for `between`. All others are
  0 or 1. Only pairs that start at a piece are kept, `[B, P, 64, C]` and `[B, P, P, C]`. The
  baseline needs all pairs, `[B, 64, 64, C]`.
- `action_count` and `generation` do not become inputs. `generation` stays with the caller.

## Encoders

| Stream | First state |
|---|---|
| Squares, constant part | `g[j]` = file + rank + mean over `k` of an MLP of the 12 geometry features of `[j, k]`, plus history. Computed once per call and never updated. |
| Squares, `h` `[B, 64, S]` | zero |
| Pieces, `X` `[B, P, D]` | type + owner + projected `g` of the square. Both players share the types. |
| Global tokens, `G` `[B, K, D]` | context + one learned vector for each token |
| Pairs, `R` `[B, P, P, E]` | projected explicit relations, also of a piece with itself; zero without channels |

History is one embedding for each code on each of up to seven earlier positions. Positions
that do not exist are zero *after* the embedding, so they differ from an empty square. The
position `n` plies ago always has slot `n`, and the projection has no bias. With `H = 1`
there is no such module. The context consists of the eight flags, the halfmove clock divided
by 150, the repetition count divided by 5, both clipped at 1, and an embedding of the en
passant target with 65 entries.

Whatever reads squares reads `g + history + h`.

## One block

Every line is a residual branch with its own normalization in front. The order is fixed:

1. **Pairs.** From the state before the block:

   ```text
   node[i,j]     = MLP(LN(R[i,j]) + U(LN(X[i])) + V(LN(X[j])))
   comp[i,j,c]   = sum over k of A(LN(R[i,k]))[c] · B(LN(R[k,j]))[c] / sqrt(max(1, n))
   feedback[i,j] = attention from LN(R[i,j]) to G
   R'            = mask · (R + node + W(comp) + feedback)
   ```

   `n` is the number of pieces of the board. The composition is one product of `P × P`
   matrices for each of the `E` channels: time `B·E·P³`, memory `B·E·P²`. A part that is
   switched off does not exist. `MLP` is the feed-forward layer of this stream.
2. **Pieces read pieces**, then a feed-forward layer. The logits get a bias from the explicit
   relations and another one from `LN(R')`.
3. **Squares read pieces** (influence), then a feed-forward layer.
4. **Pieces read squares**, all 64, with a bias from the explicit relations. There is no
   limit on the distance.
5. **Global tokens read** pieces, squares, and pairs. Each kind has its own softmax, and a
   linear layer combines them, so 1,024 pairs cannot outweigh 32 pieces. Then the global
   tokens read each other, then a feed-forward layer.
6. **Feedback.** Pieces and squares read the global tokens. Pairs do so in step 1 of the next
   block. The feedback to the pairs in the first block sees the encoded context.

A missing attack is a value and never a mask. Only padding is masked, and with side-specific
heads the other side.

### Directions

`relations[i, j]` leads from source `i` to target `j`. Between pieces and squares, the piece
is always the source, whoever reads. If a piece `i` reads a piece `j`, both `[i, j]` and
`[j, i]` count with their own weights, so that a piece can tell what it attacks from what
attacks it. The same holds for `R`.

### Influence

Heads are divided into those that see all, only own, and only opposing pieces: `(4, 2, 2)`.
Head `n` of the own group and head `n` of the opposing group share queries, keys, values,
gates, and biases. Only the mask differs, up to the output layer. For each head

```text
relative[j]  = sum over i of softmax_i(a[j,i]) · V[i]
influence[j] = sum over i of sigmoid(b[j,i]) · U[i] / sqrt(max(1, allowed))
```

with independent `a` and `b`. The softmax returns the same for one or for five equal
attackers; the gated sum grows with the root of their number. Both are zero without any
allowed piece. `allowed` counts the pieces that the head may see.

Two options replace one formula each, without any new parameter. They are off everywhere but in two
agents of [the population](POPULATION.md), which explains them:

- `gated_sum="plain"` leaves out the divisor of the gated sum,
- `inspection="entmax15"` uses Entmax-1.5 instead of the softmax where pieces read squares.

`to_dict` leaves both out if they are off, so files of earlier versions and of networks without
them are the same, and earlier versions refuse files of networks that need them.

## Actions

An action is the final token of the moving piece, of its source and its destination, and
three embeddings of width 8. Claims without a move have learned vectors instead of the piece
and the squares. A claim that declares a move has the squares of that move and another kind.
The index of an action is not used, and actions do not see each other.

- **Relational decoder:** each action reads pieces, squares, pairs, and global tokens with
  one softmax for each, a linear layer combines them, then a feed-forward layer. Keys and
  values are computed once for each block and shared by all chunks of actions.
  `edge_access="pooled"` replaces the `P²` pairs by one mean of the outgoing pairs of each
  piece. That is an approximation.
- **Direct decoder:** one residual layer sees the action and the pooled global tokens.

The **dueling head**, the default, predicts one value from the pooled global tokens and one
advantage for each action:

```text
Q[a] = V + A[a] − mean of A over the legal actions
```

So `V` is the mean of the legal values of a board, not their maximum and no estimate of the
result under best play. The mean is computed once over all actions, after chunks were joined.
`QNetwork.evaluate` returns `V` and `A` too. The **standard head** scores each action alone.
Values are not bounded and 0 for padding.

## Engineering defaults

| Choice | Value |
|---|---|
| Precision, dropout | FP32, none. Mixed precision was not tested. |
| Initialization | Xavier uniform weights, zero biases, embeddings and learned tokens normal with 0.02. The output layer of every residual branch is multiplied once by `1/sqrt(2 · depth)`, where depth is `L` in the backbone, the number of decoder blocks in the decoder, and 1 in the direct decoder. |
| Width of all heads together | that of the reading stream; `edge_read_width` = 2E where tokens or actions read pairs |
| Biases of keys | none, because they add the same to all logits of a softmax. Gates have them. |
| Bias of attention | no constant, for the same reason |
| Empty rows of a softmax | see everything, then their result is set to zero, so that gradients are finite too |
| Final states | normalized once more before actions are built from them |
| `action_chunk` | off. Results do not depend on it. |
| `checkpoint` | off. Recomputes blocks and chunks in the backward pass, for a tenth of the memory. |

With `K = 1` a softmax over the global tokens is constant, so the queries and keys of every
attention *to* them get a gradient of zero. That is no defect, but such a network has unused
parameters. Some attention kernels of PyTorch leave rounding instead of an exact zero, a few
billionths of the complete gradient, depending on the processor and the width of a head.
`diagnose` reports the numbers as they are.

## Comparisons

`EXPERIMENTS` contains all variants. Those of one experiment differ only in the options
named here; `ModelConfig.resolved()` returns the complete configuration to be recorded, with
`None` for options that have no effect.

| ID | Variants | Everything else |
|---|---|---|
| A0, A1 | 64 squares that attend to each other; pieces and squares, without (`pieces-and-space-softmax`) or with the gated sum | no pairs, direct decoder |
| A2 | bias off; `tokens`, `geometry`, `attacks`, `geometry+attacks`, `full` | no pairs |
| A3 | no pairs, or pairs with nodes only | |
| A4 | nodes, or nodes and composition | no feedback to pairs |
| A5 | global tokens that only read, or with all three ways back | |
| A6 | K = 1, 4, 8 | |
| A7 | file and rank, or with the geometry MLP | the same bias of pairs |
| A8 | `(8,0,0)`, `(0,4,4)`, `(4,2,2)` | |
| A9 | softmax, or softmax and gated sum | |
| A10 | direct decoder, relational with pooled pairs, relational | |
| A11 | standard or dueling head | |

What to keep in mind when results are interpreted:

- **A0** has global tokens too, which read only squares, and its squares contain the current
  piece. Its moving piece is a projection of the source square. See the next section for how it
  differs from A1.
- **A2:** without geometry the geometry MLP is off as well, so `tokens` and `attacks` differ
  from the others in the vectors of squares too. Files, ranks, and the kinds of pieces remain,
  so relations can still be *learned*. Only the explicit inputs are removed.
- **A3** also removes what the global tokens and the actions read from pairs.
- **A8** changes the number of parameters, because paired heads share theirs.
- None of these isolates the effect of leaving out pairs of empty squares.

### A0 against A1

`A1/pieces-and-space-softmax` differs from `A0/squares` in the single option `backbone`, and
`A1/pieces-and-space` adds the gated sum. So A0 → softmax → gates separates the change of the
backbone from that of the gated sum. The first step is still no controlled experiment on the kind
of tokens alone, because one option replaces the whole block:

| | A0 | A1, softmax | A1 |
|---|---:|---:|---:|
| Parameters of `tiny` | 353,586 | 645,654 | 660,804 |
| Parameters of `small` | 2,350,402 | 4,656,298 | 4,774,582 |
| Parameters of `base` | 11,879,586 | 24,104,706 | 24,730,514 |
| Attentions between tokens of the board in a block | 1 | 3 | 3 |
| Attentions from these tokens to the global ones in a block | 1 | 2 | 2 |
| Feed-forward layers of these tokens in a block | 1 | 2 | 2 |
| Gated sums in a block | 0 | 0 | 1 |

- **Size:** with `small`, A1 has 1.98 times the parameters of A0 without gates and 2.03 times with
  them. More playing strength could come from that alone.
- **Width:** A0 keeps everything about the board in 64 squares of width `S`. A1 also has pieces of
  width `D = 2S`.
- **Depth:** in a block of A1, pieces read pieces, squares read pieces, and pieces read squares, one
  after the other. In A0, squares read squares once. So the same number of blocks computes more
  steps in A1.
- **Pairs:** the attention of A0 has explicit biases for all 64 × 64 pairs of squares. A1 has them
  only for pairs with a piece, and no attention between two empty squares.
- **Heads:** half of the heads with which squares read pieces in A1 see only own or only
  opposing pieces. A0 has no such masks.
- **Current position:** the squares of A0 contain the piece on them from the start. Those of A1
  only learn of it by reading the pieces.
- **Readout:** both use the direct decoder. But global tokens read pieces and squares in A1, and
  only squares in A0, and the moving piece of an action is its token in A1 and a projection of its
  source square in A0.

A network with the same number of parameters would need other widths or numbers of blocks. No
variant here does that. Results of A0 and A1 should therefore be reported together with their
parameters and operations.

Contradictory options are errors, for example a geometry MLP without geometry, a bias without
channels, or feedback to pairs without feedback.

## Verification

- Composition, attention, centering, and the packing of relations are compared with slow
  definitions, the first with gradients.
- All general tests run for every kind of backbone, decoder, and head: single boards against
  mixed batches, permuted and padded actions, padded pieces with nonsense in them, terminal
  and inactive rows, castling, en passant, promotions, both kinds of claims, 427 actions.
- For all variants on `tiny`, every module must get a finite gradient that is not zero. Only
  with K = 1, the queries and keys named above must instead stay within one unit of rounding
  of the complete gradient, be exactly zero with the plain (`MATH`) kernel, and not change any
  value when they are replaced by random numbers.
- `examples/model_check.py` compares devices with the CPU, with inputs that were moved there and
  with inputs that were prepared there.
