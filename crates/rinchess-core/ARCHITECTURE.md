# Architecture of `rinchess-core`

This document explains how the core works and why. API details are in the
generated documentation (`cargo doc --no-deps --open`).

| Module               | Responsibility                                          |
|----------------------|---------------------------------------------------------|
| `square`, `piece`, `castling`, `bitboard` | value types                        |
| `chess_move`, `move_list` | 16-bit moves and their stack buffer                |
| `attacks`            | attack tables and sliding attacks                       |
| `zobrist`            | compile-time hash keys                                  |
| `position`           | state, validation, attack queries, dead material        |
| `position::fen`      | FEN parsing and formatting                              |
| `position::movegen`  | legal move generation, UCI move parsing                 |
| `position::make`     | make and unmake                                         |
| `game`               | history, repetition, draw claims, termination           |
| `perft`              | move-tree leaf counting                                 |

## Board representation

Squares are numbered little-endian rank-file (`A1 = 0`, `H1 = 7`, `H8 = 63`).
`Square` is a 64-variant enum rather than an integer: an invalid square cannot
exist, `Option<Square>` fits in one byte, and the compiler can drop bounds
checks on 64-entry tables.

`Position` stores placement twice:

- six bitboards by piece type and two by color, for set-wise operations;
- a 64-byte array with the piece *type* on each square, for lookups during make
  and unmake. Color comes from the color bitboards.

All mutation goes through two private functions, `place` and `remove`, which
update both. The invariants of a position are listed in the documentation of
`Position`. They are established by validation and preserved by legal moves,
and later code relies on them. For example, the generator needs no special case
to avoid capturing a king, because the side not to move is never in check.

## Move encoding

A `Move` is a `u16`: origin in bits 0-5, destination in bits 6-11, and kind in
bits 12-15. Bit 14 marks captures and bit 15 promotions, so both tests are a
single mask. Recording the kind means that make and unmake need not rediscover
it from the board.

| Code | Kind             | Code  | Kind                            |
|-----:|------------------|------:|---------------------------------|
| 0    | quiet            | 4     | capture                         |
| 1    | double pawn push | 5     | en passant                      |
| 2    | kingside castle  | 8-11  | promotion to N, B, R, Q         |
| 3    | queenside castle | 12-15 | promotion capture to N, B, R, Q |

`MoveList` holds 321 moves on the stack. That is a proven upper bound for every
position that passes validation, derived in its documentation, and not only for
reachable positions, whose known maximum is 218. Legal moves are therefore never
dropped. A push beyond the capacity, which only a caller could cause, panics.

## Attack generation

Pawn, knight, and king attacks are lookups. Bishops, and rooks along files, use
Hyperbola Quintessence; rooks along ranks use a 512-byte table.

Magic bitboards were the main alternative. They need fewer operations per
lookup, but also tables of several hundred kilobytes, precomputed magic numbers
or a search for them, and either run-time initialization or unsafe indexing to
reach their full speed. The chosen method has about 2 KB of slider tables, all
built at compile time, contains no data-dependent branches, and needs only
subtraction and byte swapping, which both ARM64 and x86_64 provide as ordinary
instructions. The small footprint also leaves the cache to future search and
network code. Should profiling of a real engine show slider lookups to be a
bottleneck, `attacks` can change internally without affecting its callers.

An attacked square is not a legal destination. The `attacks` module and
`Position::attackers_to` ignore pins and checks and include defended pieces.

## Legal move generation

The generator emits only legal moves, without making them:

1. King destinations are tested against enemy attacks with the king removed
   from the occupancy, so it cannot hide behind itself.
2. In double check, nothing else can move.
3. In single check, other moves must land on the checker or between it and the
   king.
4. Pinned pieces must stay on the line through their king.
5. An en passant capture is accepted only if recomputing the attackers of the
   king with the resulting occupancy finds none. This one test covers ordinary
   pins, both pawns leaving the king's rank, and check evasion.
6. Castling requires the right, empty squares between king and rook, and that
   the king does not start on, cross, or reach an attacked square.

Listing, counting, testing for any move, and testing one move all use the same
generator with a different `Sink`. There is therefore a single implementation
of the rules, and `is_legal` agrees with `legal_moves` by construction.

**Captures** are all moves that capture, including en passant and capturing
promotions. **Quiets** are all others, including castling and *non-capturing
promotions*. Together they are exactly the legal moves.

## Incremental updates

`make_legal_move` updates the position in place and returns a 24-byte `Undo`
with what the move destroys: captured piece type, castling rights, en passant
target, both counters, and the hash. The capture square follows from the move.
Restoring the hash and counters is cheaper than reversing them and stays exact
even where counters saturate.

`make_move` checks legality first and leaves the position untouched on failure.
`make_legal_move` requires a legal move, which debug builds verify. Breaking
the requirement cannot cause undefined behavior, since the crate forbids
`unsafe`, but it can panic or produce a meaningless position.

## Zobrist hashing and repetition identity

Keys come from SplitMix64 with a fixed seed, evaluated at compile time. A test
pins hash values that were computed by a separate implementation.

A position has two notions of en passant:

- `en_passant_target` is the raw FEN field, set after every double push and
  preserved by serialization;
- `legal_en_passant_target` is set only if some legal capture exists.

The hash and `RepetitionKey` use the second, because the Laws of Chess (9.2)
call positions the same only if the possible moves are the same. `Position`
equality uses the first, because it compares complete states.

Testing legality while hashing costs little: it is needed only after a double
push, and usually ends at once because no enemy pawn is adjacent.

Repetition is decided by `RepetitionKey`, which contains the full placement,
side to move, castling rights, and legal en passant target. Its hash only speeds
up rejecting unequal keys. A search may prefer to compare hashes alone.

## Draw adjudication

Automatic endings are checked after every move in this order: checkmate,
stalemate, dead position, fivefold repetition, seventy-five-move rule. Checkmate
thus takes precedence, as article 9.6.2 requires.

Threefold repetition and the fifty-move rule must be claimed, either for the
current position or together with an intended move, as articles 9.2 and 9.3
allow. A successful claim ends the game without playing the move.

Dead positions are recognized from material alone: at most one minor piece on
the board, or only bishops on squares of one color. This is sound, because no
sequence of moves can lead to mate in those cases, but incomplete. Material
that cannot *force* mate, such as two knights, is never treated as dead.

## What needs history

Everything on `Position` depends on the position alone. The halfmove clock is
part of the position, but its consequences are left to `Game`, as is everything
about repetition. A search can work on a clone of the game's position, with its
own stack of hashes, and never needs a `Game` per node.

## Performance trade-offs

- Move generation does more work per node than a pseudo-legal generator but
  never produces a move that must be discarded.
- Checkers and pins are computed when needed instead of being stored, which
  keeps make and unmake simple and `Position` at 152 bytes.
- `MoveList` occupies 656 bytes. Creating one initializes it, so reusing a
  buffer with the `_into` functions is faster in tight loops.
- Slider lookups favor small tables over minimal instruction counts.
