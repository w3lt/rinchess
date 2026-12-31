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
- **Phase III, tournaments and experiments**, is complete: RinChess Arena plays
  reproducible, resumable tournaments between native and UCI engines and evaluates
  them with confidence intervals and sequential tests.

- **Phase IV-A, the learning environment**, is complete: batched episodes with exact
  rewards and endings, a versioned tensor contract, reproducible starting positions,
  and a Python package for NumPy and PyTorch.
- **Phase IV-B, the networks**, is complete: a relational transformer that estimates the
  value of every legal action, a baseline, and the variants for planned comparisons.
- **Phase IV-C, learning from games**, has begun: one learner with exact targets and
  checks, a replay memory for each agent with generated starting positions, and a
  population of eight agents, two of each of four kinds, that play each other and learn
  from it, and that are compared with each other and with their own past. So far it only
  ran in short tests.

The networks are not trained. There is also no parallel search, opening book, or endgame
tablebase.

## Workspace

```text
rinchess/
├── Cargo.toml                  workspace manifest
├── crates/
│   ├── rinchess-core/          the chess environment
│   ├── rinchess-arena/         the tournament runner `rinchess-arena`
│   ├── rinchess-datagen/       the generator of starting positions for learning
│   ├── rinchess-inference/     trained agents as UCI engines, empty unless enabled
│   ├── rinchess-python/        Python bindings, empty unless enabled
│   ├── rinchess-rl/            episodes, tensors, and datasets
│   ├── rinchess-search/        search, evaluation, and the benchmark runner
│   └── rinchess-uci/           the UCI executable `rinchess`, and a library for UCI
├── benchmarks/
│   ├── README.md               method and interpretation
│   ├── positions/              versioned research positions
│   └── results/                ablation study
├── training/                   the Python package `rinchess_rl` with the networks
└── experiments/
    ├── README.md               how to run and interpret experiments
    ├── VALIDATION.md           what the first experiments showed
    ├── configs/, examples/     complete experiments
    └── openings/               opening suites
```

`rinchess-uci` and `rinchess-arena` depend on `rinchess-search`, and all of them on
`rinchess-core`. `rinchess-rl` depends only on the core, and `rinchess-inference` on
`rinchess-rl` and `rinchess-uci`. The design is explained in one
document per crate, and four for the Python package:

- [crates/rinchess-core/ARCHITECTURE.md](crates/rinchess-core/ARCHITECTURE.md),
- [crates/rinchess-search/ARCHITECTURE.md](crates/rinchess-search/ARCHITECTURE.md),
  with the algorithms and their correctness,
- [crates/rinchess-arena/ARCHITECTURE.md](crates/rinchess-arena/ARCHITECTURE.md),
  with the tournament rules and the statistics,
- [crates/rinchess-rl/ARCHITECTURE.md](crates/rinchess-rl/ARCHITECTURE.md), with the
  episodes, the tensor contract, and the dataset format,
- [crates/rinchess-inference/ARCHITECTURE.md](crates/rinchess-inference/ARCHITECTURE.md),
  with the files of exported agents and how they are evaluated,
- [training/ARCHITECTURE.md](training/ARCHITECTURE.md), with the networks,
  [training/LEARNING.md](training/LEARNING.md), with the learner,
- [training/REPLAY.md](training/REPLAY.md), with starts and replay memories, and
  [training/POPULATION.md](training/POPULATION.md), with the agents and their generations,
- [training/CHECKPOINTS.md](training/CHECKPOINTS.md), with checkpoints, recoveries, and forks, and
  [training/EVALUATION.md](training/EVALUATION.md), with games between the agents that are no training.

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

## Playing against a trained agent

`rinchess-agent` plays an agent of a training run as a UCI engine:

```sh
cargo build --release -p rinchess-inference --features runtime
cd training
uv run --locked --group onnx python examples/export_agent.py results/runs/first \
    --completed 50 --agents alpha1
../target/release/rinchess-agent results/agents/first/alpha1-G50.onnx
```

In a GUI, choose `rinchess-agent` as the command and the file as its argument. The first build
downloads ONNX Runtime. The agent evaluates its network once for each move and does not search, so limits
of time change nothing. `Threads` is the only option.

## Running experiments

RinChess Arena compares engines in tournaments:

```sh
target/release/rinchess-arena run experiments/configs/classical-vs-material.toml
```

It plays each opening with both colors, records every game, survives
interruptions, and reports relative Elo differences with confidence intervals.
Any UCI engine can take part. With node or depth budgets the games are exactly
reproducible. See [experiments/README.md](experiments/README.md).

## Learning environment

[training/README.md](training/README.md) explains how to build the Python package, play
batches of games, and generate starting positions. Nothing else in the workspace needs
Python.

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

Stable Rust with edition 2024 is required. The engine and its libraries have no
external runtime dependencies. The arena uses a few common crates, for file
formats, checksums, and process control, and needs a Unix system. Only
`rinchess-agent` needs more, ONNX Runtime, and is not built without its feature.
Once built, nothing accesses the network.

```sh
cargo build --workspace --release
cargo test --workspace
cargo test --workspace --release
cargo test -p rinchess-inference --features runtime    # downloads ONNX Runtime once
```

The default suite takes seconds. It includes perft up to 20 million nodes per
count, property-based tests, and a differential comparison of more than 80,000
positions with the independent [`shakmaty`](https://crates.io/crates/shakmaty)
library. The search is compared with an independent reference implementation, and
the UCI executable is tested as a subprocess. The arena is tested with engines that
misbehave in many ways, and its PGN with an independent parser. All random tests use fixed seeds.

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

`rinchess-python` is empty without its feature `extension`, so none of these commands
looks for Python. With the feature, an interpreter is needed:

| Command | Python | What it covers |
|---|---|---|
| all commands above | not needed | everything except the bindings |
| `cargo clippy -p rinchess-python --features extension -- -D warnings` | 3.12 or newer | the bindings |
| `maturin develop --release` in `training/` | 3.12 or 3.13 | builds and installs the bindings |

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
cargo bench -p rinchess-arena               # what tournaments cost besides thinking
cargo bench -p rinchess-rl                  # batched episodes, about a minute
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
  listed in its architecture document. Playing strength has only been measured
  between variants of RinChess, not against other engines or on a rating scale.
- PGN and SAN can be written but not read. Draw offers are not implemented.

## Licensing note

The differential tests link `shakmaty` and `pgn-reader`, which are licensed under
GPL-3.0-or-later. They are only development dependencies and not part of the
libraries or executables. The arena's runtime dependencies have permissive
licenses. External engines run as separate programs and are neither included nor
downloaded.
