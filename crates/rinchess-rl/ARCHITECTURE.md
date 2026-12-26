# Architecture of `rinchess-rl`

This document defines the episodes, the tensors, and the datasets that RinChess uses
for reinforcement learning. How to use them from Python is described in
[training/README.md](../../training/README.md).

This is the interface for models, which are described in
[training/ARCHITECTURE.md](../../training/ARCHITECTURE.md), for the learner in
[training/LEARNING.md](../../training/LEARNING.md), and for the replay memory in
[training/REPLAY.md](../../training/REPLAY.md).

```text
rinchess-core <── rinchess-rl <── rinchess-python ──> Python package `rinchess_rl`
      ^                ^            (thin, optional)
      │                │
rinchess-search <── rinchess-arena <── rinchess-datagen (generates episode starts)
                                              └──> rinchess-rl
```

| Module      | Responsibility                                                       |
|-------------|----------------------------------------------------------------------|
| `episode`   | starts, ends, claims, truncation, rewards                            |
| `encode`    | boards, context, and actions as numbers                              |
| `relations` | static and dynamic features of pairs of squares                      |
| `vector`    | many episodes at once                                                |
| `record`    | compact games, their verification, and their transitions             |
| `starts`    | random starts, and starts that continue a recorded game              |
| `dataset`   | format, verification, sampling, and statistics of episode starts     |
| `rng`, `digest` | seeds and checksums                                              |

`rinchess-core` alone decides what is legal, attacked, repeated, and over. This crate
depends on neither the arena nor the search, so the arena can later host agents that
use these encoders: `Observation::of_game` encodes any `Game`. The generator is a
separate crate because it needs the arena; a feature of this crate would create a
cycle between packages. No crate contains `unsafe` code.

## Episodes

An episode is a game with a start, an end, and rewards. One action is one ply.

| Rule | Definition |
|---|---|
| Actor | The player who is to move before the action. The observation after a move belongs to the opponent. |
| Reward | For the actor: +1 for a win, −1 for a loss, otherwise 0. Nothing else is rewarded. |
| Loss | Never happens by an own action, because chess has no losing move that ends the game. The loser does not get a transition of their own; a learner obtains the loss through the sign of the next value. |
| Terminated | The game is over by the rules of chess. There are no actions and no value to bootstrap from. |
| Truncated | The limit was reached without an end. The game has no result, the reward is 0, and the next state is complete with all legal actions. |

A one-step target for the actor is `r` after a terminated transition and
`r − γ · max Q(next)` otherwise, *including* truncated transitions. The minus is there
because the next state belongs to the opponent.

After an action, the first rule that applies decides, in the same order as in
`rinchess-arena`:

1. checkmate, stalemate, dead position, fivefold repetition, 75 moves,
2. with `AutoClaim`, a draw that can be claimed in the position on the board: threefold
   repetition, then 50 moves,
3. the limit `max_plies`, which does not count the moves before the start.

So mate on the last allowed ply is a win. Two policies exist for claims:

- **`AutoClaim`**, the default, claims as soon as the current position allows it. It does
  not look ahead: a move that would only *allow* a claim is not anticipated.
- **`ExplicitClaim`** makes claims actions of the player: for the current position, and by
  declaring a legal move that is then not played. The ordinary move stays available,
  so a player may also prefer to win.

How the arena counts cut-off games in its statistics does not matter here. A test
replays arena games under both settings and always gets truncations with reward 0.

```rust
use rinchess_rl::episode::{
    DrawPolicy, EndReason, Episode, EpisodeAction, EpisodeRules, EpisodeStart, Status,
};

let rules = EpisodeRules { draw_policy: DrawPolicy::AutoClaim, max_plies: Some(1) };
let act = |moves: &str, uci: &str| {
    let mut episode = Episode::new(&EpisodeStart::parse(None, moves).unwrap(), rules).unwrap();
    let mv = episode.game().position().parse_uci(uci).unwrap();
    let transition = episode.act(EpisodeAction::Play(mv)).unwrap();
    (transition.reward, transition.status, episode.game().position().legal_moves().len())
};
// Terminated: the reward is final, and nothing follows.
assert_eq!(
    act("f2f3 e7e5 g2g4", "d8h4"),
    (1.0, Status::Terminated(EndReason::Checkmate), 0)
);
// Truncated: the reward says nothing, and the next state has 20 legal moves.
assert_eq!(act("", "e2e4"), (0.0, Status::Truncated, 20));
```

### What a start is

A start is a position and the legal moves that follow it. The moves are replayed, so
repetitions and clocks are real. A FEN alone has no history: after
`g1f3 g8f6 f3g1 f6g8` twice, a draw can be claimed, but not in the same position
loaded from its FEN. Nothing is invented for a FEN.

Starts that are over, or drawn under `AutoClaim`, are errors. For debugging,
`allow_terminal` accepts them; such a slot has no actions from the beginning.

### Limits of the rules

The core recognizes dead positions from material alone. A locked pawn chain, for
example, is played until another rule or the limit ends it. FEN validation is
structural and does not prove that a position is reachable.

## Tensor contract, version 1

`B` is the number of slots, `H` the number of positions (1, 4, or 8), and `M` the
largest number of actions in the batch, at least 1. `M` changes from call to call and
may exceed 255.

| Name | Shape | Type | Values | Padding |
|---|---|---|---|---|
| `pieces` | [B, 64] | uint8 | 0 empty; 1–6 own P N B R Q K; 7–12 the opponent's | 0 |
| `history_pieces` | [B, H, 64] | uint8 | the same; index 0 is the current position, then older ones | 0 |
| `history_valid` | [B, H] | bool | whether the position exists | false |
| `context` | [B, 11] | int32 | see below, not scaled | 0 |
| `from_square`, `to_square` | [B, M] | uint8 | 0–63; 64 for claims without a move | 64 |
| `promotion` | [B, M] | uint8 | 0 none, 1 N, 2 B, 3 R, 4 Q | 0 |
| `action_kind` | [B, M] | uint8 | 1 move, 2 claim, 3 claim by declaring a move | 0 |
| `claim_rule` | [B, M] | uint8 | 0 none, 1 threefold repetition, 2 fifty moves | 0 |
| `legal_mask` | [B, M] | bool | whether the action exists | false |
| `action_count` | [B] | int32 | the number of actions | 0 |
| `generation` | [B] | int64 | identifies the state of the slot | |

The columns of `context`:

| Column | Name | Values |
|---:|---|---|
| 0 | `side_to_move` | 0 White, 1 Black, in both perspectives |
| 1, 2 | `own_kingside`, `own_queenside` | castling rights, 0 or 1 |
| 3, 4 | `opponent_kingside`, `opponent_queenside` | likewise |
| 5 | `en_passant_target` | the target in the FEN, 0–63, or 64 |
| 6 | `en_passant_legal` | 1 if a capture there is legal |
| 7 | `halfmove_clock` | plies since the last capture or pawn move |
| 8 | `repetition_count` | occurrences of the position including this one, from 1 |
| 9, 10 | `claim_threefold`, `claim_fifty` | 1 if the draw can be claimed now |

The FEN target exists after every double step. Column 6 tells whether it matters, and
only then does it distinguish positions for repetitions.

`generation` and `action_count` are for the program. The Python constant
`MODEL_INPUTS` lists what a model may see. The length of the episode, the origin of a
start, and everything else about its source are not in any of these arrays.

### Perspective

Squares are numbered a1 = 0, b1 = 1, …, h8 = 63. By default, the player to move sees
their own pieces at the bottom. For White nothing changes. For Black

- ranks are reflected and files are not: `square ^ 56`,
- own pieces are 1–6, although they are black,
- castling rights, the en passant target, and the squares of actions change likewise.

Kingside stays kingside. All `H` positions are shown from the side of the player who
is to move *now*, whoever was to move then. With `Perspective::Absolute`, "own" means
White, and nothing is reflected.

```rust
use rinchess_rl::encode::{Observation, Perspective};
use rinchess_rl::episode::DrawPolicy;
use rinchess_core::Game;

let mut game = Game::new();
game.play_uci("e2e4").unwrap();
// Now Black is the actor.
let seen = Observation::of_game(&game, DrawPolicy::AutoClaim, Perspective::Actor, 4);
assert_eq!(seen.context[0], 1);
assert_eq!(seen.boards[0][4], 6); // The black king on e8 is the own king on e1 ...
assert_eq!(seen.boards[0][36], 7); // ... and the white pawn on e4 an enemy pawn on e5.
assert_eq!(seen.context[5], 44); // The target e3 is seen as e6.
assert_eq!(seen.boards.len(), 2); // Two positions exist; the others are padding.

// Black's e7e5 has the same numbers as White's e2e4.
let reply = seen.candidates.iter().find(|c| c.action.to_string() == "e7e5").unwrap();
assert_eq!((reply.code.from, reply.code.to), (12, 28));
```

### Actions

Candidates are sorted by `(kind, claim_rule, from, to, promotion)` as seen in the
chosen perspective. The order depends on nothing else, in particular on no engine.
These five numbers identify an action. Castling is the move of the king, and
en passant is the move of the pawn. A claim that declares a move has the squares of
that move but another `kind`.

An index only means something together with the observation it was chosen for. Every
slot therefore has a `generation` that changes with each step, reset, and
deactivation, and `step` requires it. An index that is still in range after a reset, but
now means another move, is rejected.

### What the observation leaves out

The simulator keeps the whole game. The observation contains at most eight positions,
so it does **not** determine future repetitions: a position from 20 plies ago may
return, and nothing in the tensors shows it. The repetition count and the clocks
soften this but do not remove it. For a value function, the state is only partially
observed in this respect.

## Pairs of squares

For source `i` and target `j`, `relations` computes from `pieces` alone, in either
perspective:

- `attacks` [B, 64, 64] bool: the piece on `i` attacks `j`. Defended own pieces and
  empty squares are included, and so are attacks by pinned pieces. Pawns attack
  diagonally only. These are attacks and not legal moves.
- `between` [B, 64, 64] uint8: the number of occupied squares strictly between `i` and
  `j`, 0–6, or 7 if they share no rank, file, or diagonal. A square is not aligned
  with itself.

`geometry` has 12 static int8 features [12, 64, 64], computed once for all batches:
`file_delta` and `rank_delta` (`j − i`), `file_distance`, `rank_distance`, `same_rank`,
`same_file`, `same_diagonal`, `manhattan`, `chebyshev`, `knight`, `king`, and `is_self`.
For a pair of a square with itself everything is 0 except `is_self`.

Blocked rays, missing alignment, and whether two occupied squares belong to allies or
opponents follow from these arrays and `pieces`. They are derived when a batch is used.
A square is neither an ally nor an opponent of itself.

All 64 squares and all pairs are present. Missing attacks are values and no attention
mask. There are no features for forks, pins, or other motifs, and none about value or
future positions. The arrays take 8 KiB per board and are never stored.

## Batches

`VectorEnv` has a fixed number of slots. Each is inactive, active, or finished.

- A call is validated completely before anything changes. If one slot cannot do what
  is asked, no slot changes, and the error names all such slots.
- `NO_ACTION` (−1) leaves a slot alone. Finished slots accept nothing else until they
  are reset. There is no automatic reset, so the last state is never lost.
- Threads belong to the environment, and their number is limited. Results do not
  depend on it. Up to 16 slots are handled by the calling thread.
- Randomness depends on a seed and the slot's index and generation, not on the order
  of execution.

## Datasets

A dataset contains starts of episodes, not transitions and no labels. It is a directory:

```text
manifest.json                 written last; without it there is no dataset
starts-0000-standard.jsonl    shards, one trajectory per line
arena/, arena-openings.toml   the source games, not needed for loading
```

A line stores a game once and marks where episodes start:

```json
{"id":"1c15466ca6cbcaff","source":"classical","split":"train","group":"family:grob",
 "category":"grob","generator":"classical-50 vs classical-100",
 "moves":"g2g4 d7d5 f1g2 c8g4 c2c3","starts":[{"ply":4},{"ply":5}]}
```

| Field | Meaning |
|---|---|
| `id` | checksum of `fen` and `moves`, the same in every dataset |
| `source` | `standard`, `synthetic`, `random`, or `classical` |
| `split` | `train`, `validation`, `test`, or `control` |
| `group` | what must not be divided between splits |
| `category`, `generator` | the endgame or opening family, and who played |
| `evaluation_overlap` | openings of an evaluation suite that the game passes through |
| `fen` | the position before the first move, if not the initial one |
| `moves` | all moves up to the last start; later ones are not stored |
| `starts` | `ply` of each start; `copies` if it counts more than once |

To reconstruct a start, load `fen` or the initial position and play the first `ply`
moves. `Dataset::start` does that and never returns later moves. The generator, the
split, and the other fields are only available as `StartInfo`, apart from observations.

The manifest contains the versions, the seed, the configuration, checksums and sizes of
all shards, reasons for rejections, the opening families, statistics, and the revision
and machine. It contains no paths. `content_sha256` identifies the content; times and
the machine are not part of it. Opening a dataset compares all checksums, replays all
games, and rejects unknown fields, terminal starts, moves after the last start, and
groups or starts that occur in two splits.

### Sources

| Source | Construction | Group |
|---|---|---|
| standard | the initial position, counted with copies | the split `control` |
| synthetic | KQK, KRK, KPK, KBNK, KRKP, KRPKR at random squares, both colors and turns | the position up to exchanged colors and reflected files |
| random | uniformly random games of random length | the game |
| classical | arena games between evaluators and node budgets, from own opening families | the family |

- **Synthetic** positions have no castling rights, no target, and the clocks `0 1`.
  They are valid and not over, and the player who just moved is not in check. Whether
  they can be reached from the initial position is unknown, and no result is claimed.
- **Classical** games are played and stored by the arena's own runner and read through
  its verifying reader. Each pair of engines plays each opening with both colors.
  Games with engine failures or forfeits are rejected. Truncated games are too, unless
  `keep_truncated` is set; then only their moves are used and they are not called
  draws. Other arena experiments can be imported by listing them in `imports`.
- Starts are never positions where a draw could be claimed, so they suit both policies.

### Splits

The split is chosen per group before starts are taken. Opening families are assigned in
[training/configs/openings.toml](../../training/configs/openings.toml) before any game
is played: 36 for training, 2 for validation, 2 for the test. They are compared with the
arena's evaluation suite: a family that an evaluation opening begins with can only be
used for training, and every game that passes through the final position of an
evaluation opening is flagged and excluded from claims about unseen openings.

The statistics count what splits share in three ways: placements of pieces, positions
as the player to move sees them, and complete histories. Only histories, meaning starts,
are guaranteed to be disjoint. Common positions can occur in several splits because
openings transpose.

### Reproducibility

Every attempt to produce a start depends only on the seed, the source, and its number.
Attempts run in parallel and are judged in order. Therefore the content is the same
for any number of threads and after interruptions. `--resume` continues only with the
same configuration, openings, imports, and program. The number of attempts is bounded,
and a source that cannot provide its share is an error with all reasons for rejections.

## Verification

- All rules above are fixed by examples in `tests/episode.rs` and `tests/encoding.rs`.
- `tests/vector.rs` compares 100,800 random transitions in all four combinations of
  policy and perspective with a slow, separate definition that works on FEN text. Starts
  include castling, all promotions, en passant that would expose a king, and draws. A
  failure prints the start and all moves.
- The Python tests repeat 100,000 transitions through the arrays against scalar games,
  and compare actions, claims, ends, history, clocks, and attacks with python-chess.
- `rinchess-datagen/tests/arena_parity.rs` compares every ending with the arena.
- `rinchess-datagen/tests/generate.rs` covers threads, interruptions, refusals,
  damaged files, and splits.
