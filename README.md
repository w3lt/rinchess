# RinChess

RinChess is an experimental chess engine and research project investigating the
relationship between reinforcement learning and classical tree search in
computer chess.

## Research objectives

The project will compare three approaches on equal terms:

- classical search-based engines,
- reinforcement learning-based agents,
- hybrid engines combining learning and search.

All of them share one chess environment, so that differences in results come
from the approach and not from the rules implementation.

## Status

- **Phase I, the chess core**, is complete: positions, strictly legal move
  generation, make/unmake, Zobrist hashing, FEN and UCI move notation, complete
  games with draw rules, and perft.
- **Phase II, classical search**, is complete: a configurable alpha-beta search,
  handcrafted evaluation, a UCI engine that plays in ordinary chess GUIs, and
  reproducible benchmarks.

There is no learning yet, and no parallel search, opening book, or endgame
tablebase.

## Workspace

```text
rinchess/
├── Cargo.toml                  workspace manifest
├── crates/
│   ├── rinchess-core/          the chess environment
│   ├── rinchess-search/        search, evaluation, and the benchmark runner
│   └── rinchess-uci/           the UCI executable `rinchess`
└── benchmarks/
    ├── README.md               method and interpretation
    ├── positions/              versioned research positions
    └── results/                ablation study
```

`rinchess-uci` depends on `rinchess-search`, and both on `rinchess-core`. The
design is explained in
[crates/rinchess-core/ARCHITECTURE.md](crates/rinchess-core/ARCHITECTURE.md) and
[crates/rinchess-search/ARCHITECTURE.md](crates/rinchess-search/ARCHITECTURE.md),
which also covers the algorithms and their correctness.

## Playing against RinChess

Build the engine:

```sh
cargo build --workspace --release
```

The executable is `target/release/rinchess`. Add it to any GUI that supports UCI
engines, for example:

- **Cute Chess**: *Tools → Settings → Engines → +*, choose the executable as the
  command and `UCI` as the protocol.
- **En Croissant**: *Engines → Add new → Local*, and choose the executable.
- **Arena**: *Engines → Install New Engine*, and choose the executable.

No configuration is needed. It can also be used from a terminal:

```text
$ target/release/rinchess
position startpos moves e2e4 e7e5
go depth 5
```

| Option          | Default     | Meaning                                              |
|-----------------|-------------|------------------------------------------------------|
| `Hash`          | 16          | transposition table size in MiB                      |
| `Clear Hash`    |             | forget earlier searches                              |
| `Move Overhead` | 10          | milliseconds reserved per move for delays            |
| `Evaluator`     | `classical` | or `material`                                        |
| `Search Preset` | `full`      | for research: a named configuration                  |
| `Search Config` |             | for research: settings such as `quiescence=false`    |

UCI cannot express draw claims. If a draw can be claimed and nothing better is
available, the engine says so in an `info string` and still sends a move; most
GUIs then declare the draw by themselves. Pondering, MultiPV, `go searchmoves`,
and `go mate` are not supported, and using them is reported.

## Using the core as a library

Search a tree without allocating:

```rust
use rinchess_core::{MoveList, Position};

fn count_leaves(position: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut moves = MoveList::new();
    position.legal_moves_into(&mut moves);
    let mut nodes = 0;
    for &mv in &moves {
        let undo = position.make_legal_move(mv);
        nodes += count_leaves(position, depth - 1);
        position.unmake_move(mv, undo);
    }
    nodes
}

assert_eq!(count_leaves(&mut Position::startpos(), 3), 8_902);
```

Play a game, with draws claimed explicitly:

```rust
use rinchess_core::{DrawClaim, Game, Outcome};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut game = Game::new();
    for _ in 0..2 {
        for mv in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            game.play_uci(mv)?;
        }
    }
    assert_eq!(game.repetition_count(), 3);
    assert_eq!(game.outcome(), None);
    game.claim_draw(DrawClaim::ThreefoldRepetition)?;
    assert_eq!(game.outcome(), Some(Outcome::Draw));
    Ok(())
}
```

The search crate's API is shown in its
[architecture document](crates/rinchess-search/ARCHITECTURE.md).

## Build and test

Stable Rust with edition 2024 is required. No crate has external runtime
dependencies.

```sh
cargo build --workspace --release
cargo test --workspace
cargo test --workspace --release
```

The default suite takes seconds. It includes perft up to 20 million nodes per
count, property-based tests, and a differential comparison of more than 80,000
positions with the independent [`shakmaty`](https://crates.io/crates/shakmaty)
library. The search is compared with an independent reference implementation, and
the UCI executable is tested as a subprocess. All random tests use fixed seeds.

The extended tests need release mode and take well under a minute on a recent
four-core machine:

```sh
# All extended tests
cargo test --workspace --release -- --ignored

# Perft against the Chess Programming Wiki, up to 8 billion nodes per count
cargo test -p rinchess-core --release --test perft -- --ignored --nocapture

# Search against the reference, and the transposition table at greater depths
cargo test -p rinchess-search --release -- --include-ignored

# Differential tests on 3 million positions
cargo test -p rinchess-core --release --test differential -- --ignored --nocapture

# Property-based tests with more cases
PROPTEST_CASES=20000 cargo test -p rinchess-core --release --test properties
```

Other quality gates:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo doc --workspace --no-deps
```

## Benchmarks

Comparisons of search configurations are described in
[benchmarks/README.md](benchmarks/README.md). For example:

```sh
target/release/rinchess-bench run --depth 5 --config alpha-beta --config full
target/release/rinchess-bench ablation    # about 90 seconds
```

Microbenchmarks use Criterion:

```sh
cargo bench -p rinchess-search
cargo bench -p rinchess-core              # everything, about a minute
cargo bench -p rinchess-core -- perft     # only names containing "perft"
```

The run begins by printing the sizes of the core types. In the `perft` and
`traverse_leaves` groups, "elements per second" means nodes per second. `perft`
counts the last ply without playing it, while `traverse_leaves` makes and
unmakes every move, which is closer to what a search does. Run benchmarks on an
otherwise idle machine.

## Known limitations

- Dead positions are detected from material alone. Positions that are dead for
  other reasons, such as a fully locked pawn chain, are not recognized.
- FEN validation is structural. It guarantees a well-defined position, not one
  reachable from the starting position.
- Repetitions are counted from the position a `Game` starts from, since a FEN
  does not record earlier positions.
- Only standard chess is supported, without Chess960 castling.
- The search is single-threaded and has no selective pruning. Its limitations are
  listed in its architecture document. Playing strength has not been measured.
- SAN, PGN, clocks, resignation, and draw offers are not implemented.

## Licensing note

The differential tests link `shakmaty`, which is licensed under
GPL-3.0-or-later. It is only a development dependency and is not part of the
library or anything depending on it.
