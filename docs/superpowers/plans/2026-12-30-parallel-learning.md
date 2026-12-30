# Parallel Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan
> task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a generation of `pilot8` faster by letting several agents learn at the same time, without
changing the experiment.

**Architecture:** First a small change of its own: one look for numbers that are not finite. Then a
method that puts a later state into a learner in use, a module that lets processes learn, and an option
that reaches it from the programs. With one learner, the code of today runs.

**Tech Stack:** Python 3.13, PyTorch 2.16, `multiprocessing` with `spawn`, pytest.

**Spec:** `docs/superpowers/specs/2026-12-30-parallel-learning-design.md` and
`docs/superpowers/specs/2026-12-30-joined-finite-check-design.md`

## Global Constraints

- No other algorithm, setting, precision, rule of sampling, budget, or format of snapshots.
- `--learners` is 1 by default, and `Population._learn` does not change.
- A strict run refuses more than 1 learner, also when it is resumed.
- `cloud_run.py` does not change.
- On the CPU with one thread, every number of learners gives the same bits.
- The joined check and parallel learning are separate commits.
- `ruff check`, `ruff format --check`, `mypy`, and all tests pass before each push. Commands run in
  `training/` with `.venv/bin/`.

## Review Focus

- 0 learners, or more than there are agents: an error before a new run writes anything. (Task 4)
- A generation without updates, as in the warm-up, with several learners: no process starts. (Task 3)
- A run from before this change is resumed: it prints no new note with 1 learner. (Task 4)
- A process ends before it has read its first task: an error with its agent, and no hanging. (Task 3)
- Ctrl-C a second time, while processes are being ended: still none is left behind. (Task 3)

---

### Task 1: One look for numbers that are not finite

**Files:** Modify `python/rinchess_rl/learning/learner.py` (`_require_finite_state`). Test
`tests/test_learning_learner.py`.

- [ ] Write `test_every_broken_number_after_the_step_is_noticed`: for each of NaN, +inf, −inf, and for
  each tensor (every trainable parameter; `step`, `exp_avg`, `exp_avg_sq` of each), break the last number
  of only that tensor and expect `NonfiniteError` from `_require_finite_state`, and
  `LearnerInvalidError` from `online` afterwards. Also
  `test_the_largest_numbers_are_finite`: every tensor filled with the largest FP32 passes.
- [ ] Run them on the code of today. They must pass there too, since no meaning changes.
- [ ] Group the tensors by `(device, dtype)`, and check `torch.cat` of each group once. Same reason,
  `_block`, and `NonfiniteError`.
- [ ] Show that the tests can fail: leave out one kind of tensor by hand, run, and put it back.
- [ ] Compare several updates with the revision before, bit for bit, on one thread. Run
  `tests/test_learning_*.py`. Commit.

### Task 2: A later state for a learner in use

**Files:** Modify `python/rinchess_rl/learning/learner.py`, `python/rinchess_rl/learning/state.py`. Test
`tests/test_learning_state.py`.

**Produces:** `Learner.advance(state: LearnerState, updates: int) -> None` and
`state_hash(state: LearnerState) -> str`, a hash of the counter and of every name and bit.

- [ ] Write tests: after `advance`, the learner equals the state bit for bit, goes on like the usual one,
  and `online`, `target`, and all parameters are the same objects as before. A count that does not fit,
  0 updates, waiting gradients, and a tensor with another shape raise `StateError` and change nothing.
  An interruption in the middle leaves an invalid learner.
- [ ] Run them: they fail, since there is no `advance`.
- [ ] Move everything after the first checks of `restore` into `_load(state)`, and call it from both.
- [ ] Run `tests/test_learning_*.py`. Commit.

### Task 3: Learning in processes

**Files:** Create `python/rinchess_rl/population/parallel.py`. Modify
`python/rinchess_rl/population/runner.py`. Test `tests/test_population_parallel.py`,
`tests/population_cases.py` (`without_times` drops `learners`).

**Consumes:** `Learner.advance`, `state_hash`.

**Produces:**
- `Ticket(run, generation, agent, before, steps, start)`, compared as a whole.
- `Task(ticket, model, learner, batches, state)`; `batches` is one list of `(Episode, ply)` per update.
- `Result(ticket, state, summary, seconds, update_ms, memory)`.
- `learn_together(tasks: Sequence[Task], count: int, device: torch.device) -> Learned` with
  `results: dict[str, Result]` and `processes: list[dict]`.
- `LearningError(RuntimeError)`, which names the agent.
- `Population(..., learners: int = 1)` and the same for `Population.restored`;
  `Population.update_times: Mapping[str, Sequence[float]]` in milliseconds.
- The report gets `learners` with `count`, `agents`, and `processes`, only if processes learned.

- [ ] Write the tests of equality from the spec: 1 against 2, 3, and 8 learners over generations of which
  at least two learn; a forced, reversed order of finishing; no process without updates.
- [ ] Write the tests of failure: a wrong ticket of each kind; an error after another agent has
  returned; death before the first task, while receiving, learning, and sending; Ctrl-C while starting,
  learning, and ending, and twice; the main process is killed. Each one checks that the boundary is the
  old one and that no process is left.
- [ ] Run them: they fail, since there is no `parallel`.
- [ ] Implement as the spec says. SIGINT is blocked around starting and ending; the tracker of
  `multiprocessing` starts before that, because it unblocks signals.
- [ ] Run `tests/test_population_*.py`. Commit.

### Task 4: The option in managed runs

**Files:** Modify `python/rinchess_rl/checkpoint/session.py`, `checkpoint/environment.py`,
`examples/checkpoint_run.py`. Test `tests/test_checkpoint_run.py`, `tests/test_checkpoint_programs.py`.

**Produces:** `ManagedRun.create(..., learners=1)` and `ManagedRun.resume(..., learners=1)`. The environment
has `learners` only if it is more than 1.

- [ ] Write tests: 1, 3, 1 with `resume` in between equals an uninterrupted run with 1; a strict run
  refuses 2 when created, before a directory exists, and when resumed; 0 and 9 are refused; an old
  snapshot gives no note with 1; `--learners` reaches the run from the command line.
- [ ] Run them, implement, and run `tests/test_checkpoint_*.py`. Commit.

### Task 5: Times

**Files:** Modify `benchmarks/generation_bench.py`, `benchmarks/device_compare.py`. Test
`tests/test_device_bench.py`.

**Produces:** `generation_bench.py --learners N`; its report has `learners`, `updates_per_second` from
the real time, and `all_processes_peak_resident`.

- [ ] Write tests: with 2 learners, parts add up to the whole, none is negative, and every update has a
  time; `device_compare` refuses reports with different numbers of learners, and accepts old ones as 1.
- [ ] Run them, implement, and run `tests/test_device_bench.py`. Commit.

### Task 6: Documentation and the whole suite

**Files:** Modify `training/LEARNING.md`, `training/CHECKPOINTS.md`, `training/POPULATION.md`,
`training/README.md`.

- [ ] Describe the option, what stays equal and what does not on `mps`, and the measurements of the
  owner's Mac. Name no recommended number before the full generations were measured.
- [ ] Run `ruff check`, `ruff format --check`, `mypy`, and the whole suite. Commit, push.
- [ ] Give the owner the commands for the physical Mac.
