# Inference Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every trained agent becomes a UCI engine that chooses the moves PyTorch chooses.

**Architecture:** Python exports everything from the raw arrays of the Rust encoder to the chosen action as one
ONNX file: a template for each design, into which the weights of an agent are put. The Rust crate
`rinchess-inference` runs any such file with ONNX Runtime, for any number of boards, and its program
`rinchess-agent` speaks UCI.

**Tech Stack:** PyTorch 2.16 (`torch.export`, `torch.onnx.export(dynamo=True)`), ONNX, ONNX Runtime 1.32,
Rust 2024, `ort` 2.0.0-rc.15.

**Spec:** [2026-12-31-inference-engine-design.md](../specs/2026-12-31-inference-engine-design.md)

## Global Constraints

- No format of runs, snapshots, or exported agents changes. Training computes the same bits on the CPU.
- Values of the file and PyTorch differ by at most 1e-5. Moves are equal unless the best two values are closer
  than 2e-5. These limits are never raised to make a check pass.
- `ort = "=2.0.0-rc.15"`, used by one module only. The crate is empty without the feature `runtime`.
- The CPU is the default device. CoreML is never chosen (`AutoDevicePolicy::PreferCPU`).
- `unsafe_code = "forbid"`, `missing_docs = "warn"`, and `clippy` without warnings, as in the workspace.
- `ruff`, `ruff format`, and `mypy --strict` without findings. Lines of Python have at most 100 characters.
- Packages for ONNX are in the dependency group `onnx`. Without it, tests are skipped with a reason.
- Nothing of the machine, such as paths, gets into a file.
- Sentences in documents and comments are plain and short, as in the rest of the repository.

## Review Focus

1. A GUI asks for a move in a game that is already a draw but has legal moves: it gets a legal move, not `0000`
   (Task 6).
2. `go infinite` is followed by another `go`, `position`, or the end of the input: no `go` is answered twice, and
   the program ends (Task 6).
3. An export is interrupted, or a cached template is damaged: there is no half file, and no wrong agent (Task 2).
4. The output directory contains the agent of another run with the same name: it is not overwritten (Task 3).
5. A batch contains a game that is over, or no board at all: the others are evaluated, and nothing panics (Task 5).

## Files

| File | Responsibility |
|---|---|
| `training/python/rinchess_rl/tensors.py` | from arrays to tensors, and the channels of pairs |
| `training/python/rinchess_rl/model/inputs.py` | `assemble`, the one definition of step 3 |
| `training/python/rinchess_rl/inference/graph.py` | steps 3 to 6 as one module, its inputs, and what can be exported |
| `training/python/rinchess_rl/inference/template.py` | the ONNX file of a design, and the cache |
| `training/python/rinchess_rl/inference/files.py` | the file of an agent: weights, metadata, comparison |
| `training/python/rinchess_rl/inference/runs.py` | agents of a run |
| `training/examples/export_agent.py` | the program |
| `crates/rinchess-uci/src/{lib,command,io,position}.rs` | what every UCI engine needs |
| `crates/rinchess-inference/src/{lib,about,runtime,agent,session,main}.rs` | the engine |

---

### Task 1: One definition of the preparation, in PyTorch

**Files:** Modify `tensors.py`, `model/inputs.py`, `model/network.py:76`, `model/decoder.py:86,105,202`,
`learning/targets.py:21`. Test: `tests/test_model_packing.py` (new), `tests/test_learning_targets.py`.

**Interfaces, produced:**
- `tensors.length(index: Tensor) -> Tensor`: the length of `0, 1, 2, ...` as a tensor and never as a constant of
  an exported graph.
- `tensors.widen(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]`: `CATEGORIES` as `int64`.
- `tensors.PairTensors(geometry, attacks, between)`, each a tensor or `None`, and `tensors.pair_tensors(features,
  device) -> PairTensors`.
- `tensors.stack_channels(pairs: PairTensors, pieces: Tensor) -> tuple[Tensor, tuple[str, ...]]`. `pair_channels`
  keeps its signature and calls it.
- `model.inputs.count_pieces(pieces: NDArray[np.uint8]) -> int`: the most on a board, at least 1.
- `model.inputs.pack_pieces(pieces: Tensor, piece_index: Tensor) -> tuple[Tensor, Tensor, Tensor]`
- `model.inputs.assemble(arrays: Mapping[str, Tensor], pairs: PairTensors, piece_index: Tensor, config) -> ModelInputs`
  where `arrays` are the ten `MODEL_INPUTS` as the encoder makes them.

- [x] Write `test_model_packing.py` with the old NumPy function as `reference_pack`. Compare bits, shapes, and types
  for boards from random games, all numbers of pieces from 0 to 64, mixed numbers with empty boards, and batches of
  0 boards, on `cpu` and on `mps`/`cuda` if present. Run: fails, because the signature is another one.
- [x] Add to `test_learning_targets.py`: `legal_argmax` equals the old formula, written out in the test, on 1,000 rows
  with ties, padding, and rows without a legal action.
- [x] Implement. `pack_pieces` sorts the distinct keys `square` or `square + 64`. `prepare` moves arrays once, calls
  `assemble`, and does nothing else with tensors. `len(tensor)` becomes `tensor.shape[0]`, the decoder does not
  split without `action_chunk`, and `legal_argmax` uses `length`.
- [x] Compare with `main` in a second working tree: hashes of prepared inputs, values, gradients, and a `smoke` run in
  the strict profile must be equal.
- [x] Run the tests of models, learning, and tensors, then `ruff` and `mypy`. Commit.

### Task 2: The file of an agent

**Files:** Create `inference/{__init__,graph,template,files}.py`, `tests/test_inference_files.py`,
`tests/inference_cases.py`. Modify `pyproject.toml`, `uv.lock`, `.gitignore` (`*.onnx`).

**Interfaces, produced:**
- `graph.INPUTS: Mapping[str, str]`: the 13 names in their order with the types `uint8`, `bool`, `int32`, `int64`.
- `graph.require_exportable(config: ModelConfig) -> None`, raises `ValueError`.
- `graph.PlayingGraph(agent)`: the module; `graph.feed(observation, config) -> dict[str, NDArray]`: its inputs.
- `template.TemplateCache(directory: Path).get(config, policy) -> onnx.ModelProto`
- `files.About(agent, design, run, completed, updates, weights)`, `files.write_agent(agent, about, path, cache)`,
  `files.read_about(path) -> dict[str, Any]`
- Metadata: the key `rinchess` with a JSON object with exactly `format` (`"rinchess-onnx-agent"`), `version` (1),
  `contract`, `inputs`, `history`, `perspective`, `draw_policy`, `agent`, `design`, `run`, `completed`, `updates`,
  `weights`.

- [x] Tests: for a tiny network of each of the three designs, values and actions of the file against PyTorch for batches
  of 1, 3, 8, and 32 within the limits; weights in a template against a direct export; a template is made once and used
  for the second agent; changing any field of the configuration, the policy, or the source gives another key; a
  damaged template is made again; a missing, extra, or differently shaped weight, the square backbone, and networks
  without all relations are errors; an interruption leaves no file; no text of the file contains a path or source
  code; `action_chunk` and `checkpoint` do not change the file.
- [x] Implement. The graph is always built with `action_chunk=None, checkpoint=False`. The template has the weights of
  another seed, so a weight that was not replaced shows up in the comparison. The exporter runs with
  `Dim.DYNAMIC`, `SDPBackend.MATH`, `opset_version=20`, `optimize=False`. The key is a hash of the configuration, the
  policy, the versions of `torch`, `onnx`, and `onnxscript`, the contract, and all source files of the package.
  `write_agent` compares the file with PyTorch at two sizes before `os.replace`.
- [x] Add `onnx`, `onnxscript`, `onnxruntime` as group `onnx`; `uv lock`. Run the tests, `ruff`, and `mypy` with and
  without the group. Commit.

### Task 3: Agents of a run

**Files:** Create `inference/runs.py`, `examples/export_agent.py`, `tests/test_inference_runs.py`.

**Interfaces, produced:** `runs.export_agents(directory: Path, completed: int, agents: Sequence[str] | None, output: Path,
cache: TemplateCache) -> list[Path]`, which writes `<agent>-G<completed>.onnx`.
**Consumes:** `RunStore.read`, `check_identity`, `load_contestants`, `fingerprint`, and Task 2.

- [x] Tests with a `smoke8` run that has an evaluation: G0 and a later export; agent, C, run, design, and hash in the file
  are those of the run; a C without an export names those that exist; an unknown agent names the known ones; claims
  as actions are refused; the file of another run is not overwritten, but the same agent is replaced.
- [x] Implement, with the program: `export_agent.py RUN --completed C [--agents A ...] [--output DIR] [--templates DIR]`,
  by default into `results/agents/<run>`. Commit.

### Task 4: `rinchess-uci` as a library

**Files:** Create `crates/rinchess-uci/src/{lib,io,position}.rs`. Modify `main.rs`, `command.rs`, `session.rs`,
`worker.rs`, `Cargo.toml`.

**Interfaces, produced:** `rinchess_uci::command::{Command, Go}`,
`rinchess_uci::io::{Commands, send, complain}` with `Commands::new(impl BufRead)` and
`next_command(&mut self) -> Result<Option<Command>, String>`, where `None` is the end of the input and lines that cannot be
understood are reported and skipped; `rinchess_uci::position::set_up(Option<&str>, &[String]) -> Result<Game, String>`.

- [x] Move the code with its tests, and add tests of `Commands` for bad UTF-8, unknown commands, and the end of the input.
  All tests of the crate and of the arena pass as before. Commit.

### Task 5: The library `rinchess-inference`

**Files:** Create `crates/rinchess-inference/{Cargo.toml,ARCHITECTURE.md}`, `src/{lib,about,runtime,agent}.rs`,
`tests/agent.rs`, `tests/data/{tiny.onnx,tiny.json}`, `training/examples/export_fixture.py`. Modify the workspace.

**Interfaces, produced:**
- `Options { threads: NonZeroUsize, device: Device, max_boards: Option<NonZeroUsize> }`, `Device::{Cpu, Cuda(i32)}`, the
  latter only with the feature `cuda`.
- `Agent::load(&Path, Options) -> Result<Agent, Error>`, `about(&self) -> &About`, `observe(&self, &Game) -> Observation`,
  `evaluate(&mut self, &[&Observation]) -> Result<Vec<Evaluation>, Error>`,
  `set_threads(&mut self, NonZeroUsize) -> Result<(), Error>`
- `Evaluation { values: Vec<f32>, best: Option<usize> }`: a value for each candidate, and the index of the best.

- [ ] The fixture is a one-block network with random weights and the metadata of an agent, and `tiny.json` has games as moves in UCI notation
  with values and actions from PyTorch, including castling, en passant, promotion, and repetition. A test in Python
  compares the committed file with the present code, so it cannot become outdated silently.
- [ ] Tests: the games alone and in batches of 1, 8, 32, and 128 with different sizes mixed; `max_boards` changes nothing;
  no boards, finished games, and boards with too much history; and files with another format, version, contract,
  input, or perspective, without metadata, or that are no ONNX are refused with messages that name the reason.
- [ ] Implement. Padding is `ObservationBatch::of`; relations run in a pool of `threads`. `runtime.rs` is the only module that
  names `ort`, and checks names, types, and fixed sizes of the inputs. Commit.

### Task 6: The program `rinchess-agent`

**Files:** Create `src/{session,main}.rs`, `tests/protocol.rs`.

- [ ] Tests with the real executable: the handshake names agent and generation; moves of `tiny.json`; `info string value`;
  one `bestmove` for each `go`; `go infinite` waits; another `go`, `position`, `quit`, and the end of the input while it
  waits; mate and stalemate give `0000`; a draw with legal moves gives a legal move; `Threads` with good and
  bad values; a file that cannot be used ends with an error before anything is printed; `--help`.
- [ ] Implement in one thread: `go` computes at once, and an infinite one keeps its answer until `stop`. Commit.

### Task 7: The whole way, and documents

**Files:** Create `training/tests/test_inference_engine.py`. Modify `README.md`, `training/{README,CHECKPOINTS,COLAB}.md`,
`experiments/README.md`, `experiments/examples/`.

- [ ] A test in Python that runs the program named by `RINCHESS_AGENT`: for `alpha1`, `beta1`, and `gamma1` of `pilot8`, whole random
  games, same values and moves as `Agent` in PyTorch. Skipped with a reason without the variable.
- [ ] Play a tournament of the arena between two exported agents and the random mover, without failures.
- [ ] Measure `update_bench.py` before and after, and the time of a move and of batches in Rust.
- [ ] Write the documents, run all tests of Rust and Python, `cargo fmt`, `clippy` with and without `runtime`, `ruff`, `mypy`.
- [ ] Open the pull request, audit it, fix what is found, and repeat until nothing is left. Do not merge.
