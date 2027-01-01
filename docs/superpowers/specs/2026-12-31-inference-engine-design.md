# One engine that plays every trained agent

Status: approved by the owner on 2026-12-31. The plan is
[2026-12-31-inference-engine.md](../plans/2026-12-31-inference-engine.md).

## Why

The owner wants to see how well the agents improve, and how the training is going. The league and the
games against earlier selves cannot show that, because their scores are relative to the agents. So the
agents have to play opponents from outside, such as Stockfish.

That is three projects, in this order:

1. **This one:** an engine that plays any trained agent and speaks UCI.
2. **The ladder:** at the generations that already have an evaluation, the arena plays the agents against
   Stockfish and weaker opponents, computes ratings, and keeps compact records in Git.
3. **The viewer:** charts of the ratings and of the training, and all games to replay.

The same engine is meant to serve hybrid search later, where the search in Rust calls a network.

## Goals

- A trained agent is a UCI engine that the arena and any chess program can run.
- **The agent is defined once.** Rules and encoding are in Rust, everything about the agent is in Python,
  and nothing is translated by hand.
- One engine runs all designs of `pilot8` without being built again, and later ones that need the same inputs.
- It evaluates any number of boards in one call.
- It chooses the moves that PyTorch chooses.

## Not goals

- The ladder, ratings, records, and the viewer. They get their own designs.
- A user interface for people to play against agents. The owner deferred it.
- Search, or any use of the time that a move is given.
- Training, self-play, and the league. They stay in PyTorch.
- Collecting boards of several callers into one batch. The library takes as many boards as a caller has. A
  queue between callers belongs to the first project that has several, such as hybrid search.
- Agents that claim draws as actions, because UCI cannot express a claim, and networks without the relations
  between pieces, such as the baseline. The export refuses both.

**What would make this a failure:** an engine that plays well-formed chess, but not as the agent that was
trained. Every check below is about that.

## Approaches

| | For | Against |
|---|---|---|
| A process of Python for each agent | reuses all code | one board at a time, and no use for hybrid search |
| A server of networks with thin clients | batches | a second program that can fail |
| The network written again in Rust | no Python | two definitions that have to be kept equal |
| Rust code generated from ONNX (`burn-onnx`) | pure Rust | the engine is built again for each design |
| **The agent exported to ONNX, run by ONNX Runtime from Rust** | one definition, any design | a C++ library, and a crate that is a release candidate |

The owner chose Rust and a single definition, and approved the last one. The first idea was to translate the
Python source. Exporting records the operations on tensors instead, and PyTorch maintains the exporter.

## What was measured

By throwaway programs on a virtual Mac with 4 cores of an M4 Pro, PyTorch 2.16.0, ONNX Runtime 1.32.0 from
Python, and `ort` 2.0.0-rc.15 from Rust. The networks were untrained: `alpha1`, `beta1`, and `gamma1` of
`pilot8`, one of each design. Other programs were using the machine, so **the times are rough**.

| Question | Result |
|---|---|
| Rust against PyTorch, batches of 1, 8, 32, 128 | the same move on all boards, values within 3e-6 |
| Listing the pieces, PyTorch against NumPy | equal in every bit on 171,600 boards from games and 11,250 artificial ones, and on 6,400 of the former on `mps` |
| The edited model against the present one | values and gradients equal in every bit, 492 boards on the CPU |
| One board, one thread, in Rust | 5.7 ms |
| Batches of 8 and 32, one thread, in Rust | 4.3 and 5.3 ms for each board |
| ONNX Runtime against PyTorch, one thread | about 1.5 times faster for one board, about equal in batches |
| Memory with 128 boards | 1.9 GB |
| Converting an agent, with and without the optimizer of the exporter | about 60 s with three at once, 10 s alone |
| New weights in a converted file, only `alpha1` | 0.1 s, and the values are right |
| A file from the exporter without its optimizer, in Rust, only `alpha1` | right values; 6.7 instead of 5.6 ms for one board, and about 1 instead of 0.4 s to load |

- **New weights can only be put into a file that was made without the optimizer**, because it renames and
  rearranges them. The slower file is the price, and the design accepts it: an agent takes seconds and not a
  minute. All other times above are those of optimized files.
- Batches gain little on this CPU. **CUDA is untested.**
- Four threads were not faster than one.
- `ort` chose CoreML by itself, cut the network into 143 parts, and took about six times as long for one board.
  Naming the CPU as provider did not prevent it. `AutoDevicePolicy::PreferCPU` did.

## Design

```text
Python, once for each design         Python, for each agent        Rust
export steps 3 to 6 ──▶ template ──▶ put weights in ──▶ agent.onnx ──▶ library, any batch
                                                                         └─▶ UCI, one board
```

### What is where

| Step | Where |
|---|---|
| 1. Encode the board, history, context, and legal moves | Rust, `rinchess-rl`, as today |
| 2. Attacks, and pieces in between | Rust, `rinchess-rl`, as today |
| 3. List the pieces, scale and select relations | Python, in the file |
| 4. Hide the color, by the input policy of the agent | Python, in the file |
| 5. The network | Python, in the file |
| 6. The first of the best legal actions | Python, in the file |

### Changes to the Python package

1. **Listing the pieces** moves from NumPy to PyTorch, and training uses the same function. Sorting never
   depends on equal keys, because not every runtime keeps their order. The caller says how many pieces there
   are at most, in training as in the file, so a GPU never has to wait for that number.
2. **The part of `prepare` that works on tensors becomes one function**, from raw arrays to `ModelInputs`.
   Training and the export both call it. The throwaway program had a copy, which must not be kept.
3. **Sizes stay flexible.** `len(tensor)` becomes `tensor.shape[0]` at three places in `network.py` and
   `decoder.py`, the decoder does not split if there are no chunks, and `legal_argmax` does not write the
   number of actions into the file.
4. **The export** gets a module and a program in `examples/`. It reads an exported agent of a run and writes
   an `.onnx` file. The template of a design is made once, without the optimizer of the exporter, and
   kept in a cache. Its key contains everything that is fixed in the file and is no weight: the complete
   configuration of the network, the input policy, and the versions of the code and the exporter. Weights are
   matched by their full names, and a missing, extra, or differently shaped one is an error. The exporter has
   to fail if it fixes any size.
5. **The program takes a run, C, and the name of an agent**, not only a file, because the file of an agent does
   not know its run. C is the number of completed generations. An exported agent stores the number of its last
   generation instead, which is C - 1, so G50 has the number 49. Exports exist at multiples of 10, and in
   evaluated runs also at 0 and at multiples of 25. Asking for another C is an error that names those that exist.
6. The packages for ONNX get their own dependency group, so training does not need them.

No format of runs, snapshots, or exported agents changes.

### The file

Inputs are the raw arrays of steps 1 and 2 and `piece_index`, whose length is the largest number of pieces on
a board of the batch. Outputs are `q` and `action`. All of them have flexible numbers of boards, actions,
and pieces.

The metadata contain the format and its version, `CONTRACT_VERSION` of `rinchess-rl`, the names and types of the
inputs, the length of the history, the perspective, the policy of draws, the agent, its design, its run,
the number of completed generations, and the hash of its weights. **The engine refuses a file whose format,
contract, or inputs it does not know.** It never guesses.

The exporter also writes stack traces with paths of the machine and lines of source code. They are removed,
which makes the file of an agent four times smaller.

Each file is compared with PyTorch on a few boards before it gets its name. So neither a damaged template nor
a wrong weight can become an agent.

The files are derived and can be made again, so Git ignores them. One tiny file for the tests of the crate is
the exception.

### The Rust crate

`crates/rinchess-inference` has a library and the program `rinchess-agent`.

- **It is empty without the feature `runtime`**, like `rinchess-python`. The usual build of the workspace
  neither downloads nor links ONNX Runtime.
- The version of `ort` is pinned exactly.
- The library loads a file, takes any number of `Observation`s, pads them, computes the relations, checks that
  there are as many pieces as it says, and returns values and actions for each board. A caller can limit
  the number of boards in one evaluation, because memory grows with it.
- The device is chosen explicitly, and the CPU is the default. CoreML is never chosen by itself. CUDA is an
  option behind its own feature, and is marked as untested until it passed the checks on a real GPU.

### The UCI program

```sh
rinchess-agent path/to/alpha1-G50.onnx
```

- It names itself after the agent and its generation, so records show who played.
- The history comes from the moves of `position`. After a FEN without moves there is
  none, so experiments should begin with moves.
- Every `go` is one evaluation and the move with the highest value. **It has no randomness and no search**, so
  time, depth, and nodes change nothing. With `go infinite` it waits for `stop`, as UCI demands.
- It reports the value as `info string`, and no score in centipawns, because nobody has calibrated one.
- Without a legal move it answers `bestmove 0000`, like `rinchess`.
- The only option is `Threads`, 1 by default. It also limits the threads that compute the relations.
- A legal value that is not finite, or no usable file, ends the program with an error. The arena then records a
  failed engine and no lost game.
- Commands are read by the parser of `rinchess-uci`, which becomes a library for this. There is no second one.

## Checks

| Check | Demand |
|---|---|
| Listing the pieces against the present NumPy version, which stays in the tests as the reference | equal in every bit, shape, and type: games, all numbers of pieces from 0 to 64, empty batches; on the CPU, and on `mps` and CUDA if present |
| Preparation and networks before and after the change | values, gradients, and the strict profile equal in every bit on the CPU |
| `legal_argmax` before and after | equal, also with ties |
| Exported file against PyTorch, all designs, batches of 1, 8, 32, 128 | values within 1e-5 |
| Moves | equal, unless the two best values are closer than 2e-5 |
| Rust from moves in UCI notation to a move, against Python | the same, for whole games with castling, en passant, promotion, and repetition |
| A board alone and in a mixed batch | values within 1e-5 |
| Weights put into a template, against a direct export | equal values, for all designs |
| A file of another version, without metadata, or with other inputs | refused with a clear message |
| An agent with claims as actions, the baseline, or a C without an export | refused with a clear message |
| The name and C in the file, against the run | equal, also for G0 |
| The arena plays games with the program | complete and without failures |
| `update_bench.py` before and after | updates are not slower beyond the noise |

The limits are absolute and come from untrained networks. If a trained agent exceeds them, the reason has to
be found first. They are not raised to make a check pass.

Tests that need ONNX are skipped with a reason if it is not installed. They have to run at least once for
each design before this is called done.

## Risks

- `ort` is a release candidate. Its interface can change, so only one module uses it.
- Conversion depends on the versions of PyTorch and its exporter. A new version has to pass all checks.
- Only a Mac with Apple silicon was tested. Whether the library that `ort` downloads works on Linux and on Colab
  is unknown.
- Only untrained networks were tested. The first real exported agent has to pass the same checks.

## Left to the builder

The names of modules and functions, the layout of the cache, how padding is stored, and how the tests share
their boards between Python and Rust.
