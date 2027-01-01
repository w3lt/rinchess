# Experiments

`rinchess-arena` plays tournaments between chess engines and tells how certain the
results are. This directory contains the opening suite and complete experiments.

```text
experiments/
├── configs/      the validation experiments of the arena
├── examples/     templates to adapt
├── openings/     opening suites
└── VALIDATION.md what the validation experiments showed
```

Rules, time accounting, statistics, and guarantees are explained in
[the architecture document](../crates/rinchess-arena/ARCHITECTURE.md).

## Quick start

From the root of the repository:

```sh
cargo build --workspace --release
target/release/rinchess-arena validate experiments/configs/classical-vs-material.toml
target/release/rinchess-arena run experiments/configs/classical-vs-material.toml
```

The results are written to `results/<name>-<UTC time>/`, which Git ignores. Start
with `report.md` there.

| Command                                       | Purpose                                     |
|-----------------------------------------------|---------------------------------------------|
| `validate <file>`                             | check everything, start each engine once, estimate the resources |
| `run <file> --dry-run`                        | print the schedule                          |
| `run <file> [--output <dir>] [--concurrency <n>]` | play                                    |
| `resume <dir>`                                | play what is missing                        |
| `report <dir>`                                | regenerate all derived files                |
| `export <dir> --format pgn\|csv [--output <file>]` | write the games, by default to standard output |
| `inspect-engine <path> [-- <arguments>]`      | show the options of a UCI engine            |

`rinchess-arena help` lists all options and the exit statuses: 0 success, 1
failure, 2 invalid input, 3 finished with failed engines, 4 interrupted.

## Examples

| Question                                 | File                                                     |
|------------------------------------------|----------------------------------------------------------|
| Classical against material evaluation    | [configs/classical-vs-material.toml](configs/classical-vs-material.toml) |
| The same, with half a point for cut-off games | [configs/classical-vs-material-draw.toml](configs/classical-vs-material-draw.toml) |
| Search with and without quiescence       | [configs/quiescence.toml](configs/quiescence.toml)       |
| RinChess against RinChess over UCI       | [examples/rinchess-uci.toml](examples/rinchess-uci.toml) |
| RinChess against your own Stockfish      | [examples/vs-stockfish.toml](examples/vs-stockfish.toml) |
| Trained agents against each other and random moves | [examples/trained-agents.toml](examples/trained-agents.toml) |
| Two revisions, with a sequential test    | [examples/two-revisions.toml](examples/two-revisions.toml) |
| The same games twice                     | [configs/reproducibility.toml](configs/reproducibility.toml) |
| Native and UCI RinChess are equivalent   | [configs/native-vs-uci.toml](configs/native-vs-uci.toml) |

The examples with Stockfish, trained agents, and revisions need files that you
provide. Their comments explain how. The arena never downloads anything.

**Resuming an interrupted experiment.** Ctrl-C, SIGTERM, a crash, or a power
failure loses only the games in progress:

```sh
target/release/rinchess-arena run experiments/configs/quiescence.toml --output results/q
# Ctrl-C
target/release/rinchess-arena resume results/q
```

The configuration, opening suite, and engines must be unchanged. For native engines
this includes the arena itself: do not rebuild it in between.

**Regenerating a report.** Only `games.jsonl`, `manifest.json`, `config.toml`, and
`schedule.json` are needed, not the engines:

```sh
target/release/rinchess-arena report results/q
target/release/rinchess-arena export results/q --format pgn --output q.pgn
```

## Writing an experiment

Unknown keys are errors, and all problems are reported at once. Relative paths are
relative to **the configuration file**. `PATH` is not searched. Everything not
listed as required has the default shown.

```toml
schema_version = 1                 # required
name = "my-experiment"             # required; letters, digits, '-', '_', '.'
seed = 42                          # required
description = "free text"          # optional

[tournament]
format = "match"                   # required; or round-robin, self-play, comparison
pairs = 50                         # opening pairs per pairing: 100 games
# games = 100                      # instead of pairs for self-play or paired = false
rounds = 1
# baseline = "A"                   # comparison only: who meets all others
concurrency = 1                    # games at the same time
# max_plies = 400                  # no limit by default
draw_policy = "auto-claim"         # or strict, for native engines only

[openings]
path = "openings.toml"             # default: only the initial position
selection = "sequential"           # or random
replacement = false                # true allows openings to repeat
paired = true

[limits]                           # required, the same for all engines
type = "nodes"                     # nodes, depth, movetime, or clock
nodes = 20000                      # depth | movetime_ms | initial_time_ms, increment_ms

[timing]
communication_overhead_ms = 0
margin_ms = 50
native_move_overhead_ms = 10

[process]                          # protection against broken engines
startup_timeout_ms = 10000
ready_timeout_ms = 10000
search_timeout_ms = 600000
watchdog_grace_ms = 2000
stop_timeout_ms = 1000

[recording]
analysis = "compact"               # or full, off

[statistics]
bootstrap_samples = 10000
max_plies = "exclude"              # or draw: cut-off games count half a point
forfeits = "include"
engine_failures = "exclude"

# [sprt]                           # match only; stops early
# elo0 = 0                         # first engine minus second
# elo1 = 10
# alpha = 0.05
# beta = 0.05

[[engines]]
name = "A"
type = "native"
preset = "full"
evaluator = "classical"            # or material
hash_mib = 16
search = { quiescence = false }    # changes to the preset

[[engines]]
name = "B"
type = "uci"
command = "path/to/engine"         # required
args = []
# working_dir = "path"
fingerprint_files = []             # such as network files
keep_alive = false                 # true keeps the process between games
options = { Threads = 1, Hash = 16 }
optional_options = {}              # skipped if unsupported
# limits = { type = "nodes", nodes = 1 }    # a budget of its own; reported
```

A third type, `random`, plays random legal moves and has no settings but a name.

**Which budget?** Use `nodes` to compare variants of RinChess: games are
reproducible and parallel games do not disturb each other. Such results ignore
differences in speed: a slower evaluation costs nothing. Use `movetime` or `clock`
for different engines or if speed matters, with one worker on an idle machine.

## Opening suites

[`openings/default.toml`](openings/default.toml) has 64 openings of 8 to 22 plies:
open and semi-open games, closed games, Indian defenses, flank openings, gambits,
quiet systems, and sharp lines. They are well-known theory, written down for this
project. No book or database was copied.

```toml
schema_version = 1
name = "My openings"

[[opening]]
id = "italian"
name = "Italian Game"
category = "open"                  # optional
moves = "e2e4 e7e5 g1f3 b8c6 f1c4"

[[opening]]
id = "endgame"
name = "Rook endgame"
fen = "8/5pk1/8/8/8/8/R4PK1/3r4 w - - 0 1"
```

Prefer moves to a FEN. A FEN describes a position but not how it arose, so earlier
repetitions are unknown to the arena and to engines. Both can be combined.

## Interpreting results

- Elo differences are relative to the opponent, the budget, and the openings. They
  are not ratings. Differences between variants of one engine are usually larger
  than against other engines.
- Look at the interval, not the estimate. If it contains 0, the experiment has not
  shown which engine is stronger.
- Look at failures and cut-off games before the score. *Raw results* show all
  completed games. *Paired inference* shows the subset behind the estimate, the
  interval, the pentanomial counts, and the SPRT: opening pairs in which both games
  count.
- A game cut off at `max_plies` has no known result. By default its pair is left
  out. `statistics.max_plies = "draw"` counts it as half a point instead. Choose
  before the experiment, and report the choice.
- Decide the number of games beforehand. Adding games until the result pleases
  invalidates the interval. If stopping early matters, use `[sprt]`, and report its
  decision rather than the Elo estimate.
- Deterministic engines repeat their games when an opening repeats. More games then
  add no information, which is why `replacement = true` causes a warning.

The number of pairs needed grows with the inverse square of the difference. For a
rough guide, *assume* that the average score of a pair varies with a standard
deviation of 0.25 between openings. Near equality, the 95% interval is then about
±340/√pairs Elo: ±48 for 50 pairs, ±11 for 1000. The real value depends on the
engines and is part of every result.

## Running on a Linux server

The arena runs without a terminal, prints plain lines, and needs no network. It
builds with stable Rust on x86_64 and ARM Linux:

```sh
cargo build --workspace --release
nproc
target/release/rinchess-arena validate my.toml         # compare with the estimate
nohup target/release/rinchess-arena run my.toml --output results/my \
    --progress 60 > my.log 2>&1 &
echo $! > my.pid
tail -f my.log
kill -TERM "$(cat my.pid)"                              # stop in order
target/release/rinchess-arena resume results/my
```

- Use `nohup` or `tmux`: closing the connection otherwise ends the arena at once.
  Completed games are safe even then.
- Virtual cores are often shared or hyperthreads. Leave some idle, and avoid timed
  budgets on shared machines.
- Keep the results on a persistent disk. Each game is synchronized to it.
- Copy the whole result directory to evaluate it elsewhere. `report` and `export`
  work on any machine.
- Expect about 20 KB per game with the default recording, or 2 KB with
  `analysis = "off"`.
