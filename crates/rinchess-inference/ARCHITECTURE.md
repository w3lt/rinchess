# Architecture of `rinchess-inference`

The crate plays agents that the Python package trained. It has a library that evaluates any number
of boards in one call, and the UCI executable `rinchess-agent`.

## One definition

An agent is defined once. The rules and the encoding are in Rust, and everything after them is in
Python. Nothing is translated by hand: Python exports its own code to an ONNX file, and this crate
runs the file with [ONNX Runtime](https://onnxruntime.ai).

| Step | Defined in | Runs here |
|---|---|---|
| 1. Board, history, context, and legal moves as numbers | `rinchess_rl::encode` | the same code |
| 2. Attacks, and pieces between two squares | `rinchess_rl::relations` | the same code |
| 3. List the pieces, scale and select relations | `rinchess_rl.model.inputs.assemble` | in the file |
| 4. Hide the color | `rinchess_rl.learning.agent.InputPolicy` | in the file |
| 5. The network | `rinchess_rl.model` | in the file |
| 6. The first of the best legal actions | `rinchess_rl.learning.targets.legal_argmax` | in the file |

So this crate knows nothing about networks. A new design needs no change here as long as it reads the
same inputs.

## The file

`training/examples/export_agent.py` writes it. The inputs are the arrays of the
[tensor contract](../rinchess-rl/ARCHITECTURE.md), with `B` boards and at most `M` actions, and:

| Input | Type and shape | Content |
|---|---|---|
| `attacks`, `between` | bool and uint8 `[B, 64, 64]` | the relations of step 2 |
| `piece_index` | int64 `[P]` | 0, 1, 2, ... with one number for each piece on the fullest board |

| Output | Type and shape | Content |
|---|---|---|
| `q` | float32 `[B, M]` | the value of each action, 0 for padding |
| `action` | int64 `[B]` | the best legal action, `M` without any |

`B`, `M`, and `P` are open in every file. The metadata have one entry, `rinchess`, which is a JSON object:

| Field | Meaning |
|---|---|
| `format`, `version` | `rinchess-onnx-agent`, 1 |
| `contract` | the version of the tensor contract |
| `inputs` | names and types of all inputs, in their order |
| `history`, `perspective`, `draw_policy` | how the agent saw games in its training |
| `agent`, `design`, `run`, `completed`, `updates` | which agent it is; `completed` is the number after `G` |
| `weights` | the hash that evaluations of the run use for these weights |

**A file with anything unknown is refused.** An agent that got other numbers than in its training would
still play legal moves, only badly, and nobody would notice.

## Making a file

To export a network takes much longer than to write its weights. So each design is exported once, as a
template with weights that mean nothing, and an agent only replaces them. The name of a template has a
hash of all that is fixed in it: the configuration, the input policy, the versions of the exporter, and the
source code of the package.

Before a file gets its name, its values and moves are compared with PyTorch on a few boards. A template
that is damaged is made again. Agents that claim draws as actions cannot be exported, because UCI has no
claims, and neither can networks without pieces or without all relations.

The exporter also writes stack traces with paths of the machine. They are removed.

## Evaluating

```text
games ── observe ──> Observations ── pad, relations ──> ONNX Runtime ──> a value for each candidate, and the best
```

`evaluate` takes any number of boards and pads them to the largest numbers of actions and pieces among
them. Games that are over may be among them. Memory grows with the batch, so `max_boards` can divide it.
Boards of several callers are not collected into one batch.

The last bits of a value depend on the other boards of its batch, because padding changes the order of sums.
Tests allow a difference of 1e-5.

Only `runtime.rs` names `ort`, the Rust interface of ONNX Runtime, because that is a release candidate. Its
version is pinned exactly.

- **The processor is chosen explicitly.** Without that, ONNX Runtime uses CoreML on a Mac, which took about six
  times as long for one board.
- One thread is the default. More did not make a single board faster.
- The feature `cuda` is for NVIDIA GPUs. **It has never run on one.**

## The program

Each `go` is one evaluation and the answer is the move with the highest value. There is no search and no
randomness, so limits of time, depth, and nodes change nothing, and the same moves always lead to the same
game. The value is sent as `info string` and not as a score, because nobody knows what it is in centipawns.

- The history comes from the moves of `position`. After a FEN without moves the agent sees no earlier
  positions, so experiments should begin with moves.
- Without a legal move the answer is `bestmove 0000`. If a game is a draw and the GUI asks nevertheless, it gets
  the first legal move, and the agent is not asked.
- `go infinite` keeps its answer until `stop`.
- If a legal value is not finite, the program ends with an error, and the arena records a failed engine instead of a
  lost game.

Parsing commands is the work of `rinchess-uci`, whose library both engines use.

## Building

The crate is empty without the feature `runtime`, so other builds of the workspace neither download nor link
ONNX Runtime. With it, the first build downloads the library, about 80 MB, and links it into the program.

The download uses `aws-lc-sys`, whose C code is compiled, so a C compiler is needed.

A release build on a Mac also needs a part of Clang, see `build.rs`.

## Tests

`cargo test -p rinchess-inference --features runtime` plays games with a tiny network in `tests/data` and
compares values and moves with those of PyTorch, for batches of 1, 8, 32, and 128. `training/tests/inference_fixture.py`
makes these files, and a test in Python fails if they are outdated.

`training/tests/test_inference_engine.py` compares whole games of the program with PyTorch, for the three
networks of the real size.

## What is not known

- Everything was measured and tested on a Mac with Apple silicon. Linux, Google Colab, and CUDA are untested.
- All networks so far were untrained. If the values of a trained agent differ from PyTorch by more than the
  limits, the export fails. Then the reason has to be found, and the limits stay as they are.
