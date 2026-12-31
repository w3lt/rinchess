# Several agents learn at the same time

Status: amended after the review of 2026-12-30, approved by the owner, implemented, and
measured on the owner's M4 Pro. **4 learners are recommended there**, see [Measured](#measured).

## Why

A usual generation of `pilot8` takes about 31 minutes on the owner's Mac (M4 Pro, 12 cores, 24 GB),
and 28 to 29 of them are learning. Both are **projections** from a run with a sixteenth of the updates.
The agents learn one after the other: 8 agents with about 596 updates each.

The goal is to make training faster **without changing the experiment**. That means:

- The algorithm, the settings, the precision, the rules of sampling, and the formula of the budget
  stay the same.
- On the CPU with one thread, every bit stays the same, whatever the number of learners is.
- On `mps`, runs do not repeat bit for bit, with or without parallel learning. Two equal runs of today
  already differ in the last bits. That can change moves later, and with them the games, the
  insertions, and even the number of updates. So "the same games" is no promise there.

## What was measured

`benchmarks/parallel_bench.py` on that Mac, revision `30b46e9` with uncommitted changes, `mps`, 20 s for
each layout, one run. `today` was measured first and last: 3.06 and 3.26 updates/s, so **differences of
a few percent mean nothing here**.

| Learners on the GPU | Updates/s, measured | Learning of 8 agents, projected | Peak of all processes |
|---:|---:|---:|---:|
| 1 | 3.18 | 25.0 min | 613 MiB |
| 2 | 4.83 | 16.5 min | 1,042 MiB |
| 3 | 5.44 | 15.1 min | 1,564 MiB |
| 4 | 5.74 | 13.8 min | 2,152 MiB |
| 5 | 5.80 | 14.0 min | 2,621 MiB |
| 6 | 5.95 | 14.1 min | 3,192 MiB |
| 8 | 5.95 | 13.4 min | 4,202 MiB |

- The projection is ours. It uses the rate that belongs to the number of learners still at work, while
  the program keeps the rate of each process, which is wrong when agents are left over.
- **The GPU is full at about 6 updates/s.** An earlier version of this text said 5.6, from 3 learners.
- 5 and 6 learners are not better than 4: eight agents need two rounds with each of them, and the second
  round does not fill the GPU.
- One learner with one thread is as fast as today, so the number of threads explains nothing.
- The peak is resident memory, which may not include all memory of the GPU.
- Only the network `free` was measured, with four batches that were ready. That is the network of four
  of the eight agents.

Mixes with the CPU reached 5.56 at most, need more memory, and would treat agents differently.

## Design

### The option

- `--learners N` for `create` and `resume` of `checkpoint_run.py`, and for `generation_bench.py`. N is 1
  to the number of agents; anything else is an error.
- The default is 1, and **with 1 the code of today runs, unchanged**, without another process.
- A strict run refuses more than 1 with a clear error. That also holds when a strict run is resumed,
  where the command line does not say that it is strict.
- N is no part of the configuration of a run, like `--workers`. A run can go on with another N at every
  start. The environment of a snapshot records it, and a difference is only a note.
- The format of snapshots does not change. `cloud_run.py` does not change.

### One generation

1. **Draw.** The main process draws all rows of all updates, agent by agent, from the same memory and
   random numbers as now. It also computes the counters of the report that need the rows, because they
   use the identity of the games in memory. Nothing else ever draws, so the order in which processes
   finish cannot change a batch.
2. **Start.** It starts N processes with `spawn`. Without updates, as in the warm-up, it starts none.
3. **Send.** Each process gets one agent: its task, its state, and all of its rows together with their
   games. After the result it gets the next agent that waits.
4. **Learn.** The process builds the learner, restores the state with `Learner.restore`, and makes
   all updates. It rebuilds each batch from its rows with the code of today.
5. **Return.** It sends back the new state, the numbers of the report, and its times.
6. **Check and take over.** Only when **all** results have arrived and were checked, the main process puts
   the states into its learners.
7. **End.** All processes end before the probes. Nothing stays in memory while games are played.

Rows are sent once instead of batches one by one. All rows of 600 batches with their games took 0.8 MiB
in a test with random games, while one batch takes 0.12 MiB. So there is no queue of batches, no number of
batches in advance to choose, and no process that waits for its next batch.

### Whose state it is

A task names the run, the generation, the agent, the number of updates before, the number of updates
to make, and a hash of the state at the beginning. A process hashes the state that it restored, and
its result repeats all of that. The main process refuses a result unless everything fits.

This matters because `alpha1`, `alpha2`, `delta1`, and `delta2` have the same network: a state of the
wrong one would fit without any error.

### Putting a state into a learner

**Learners are never replaced.** The population also refers to their networks in `_agents` and
`_modules`. With a replaced learner, exports and probes would use the old network, and a failure
would not invalidate the new one.

`Learner` gets one new method for a learner that is in use. It takes a state that is exactly the
expected number of updates ahead, and does what `restore` does: check everything first, block, copy into
the same tensors, set the optimizer and the counter, release, and compare every bit. Both share their
code. If it fails in between, the learner stays invalid, and with it the generation.

States travel as one plain array for each tensor, about 10.6 MiB for each agent.

### Processes

- Each process has one pipe of its own. A shared queue is not used: when a process was killed while it
  sent a large result, reading the queue hung in spite of its timeout.
- Each side closes the end of the pipe that it does not use. Otherwise a death is not noticed.
- The main process waits for pipes and for the end of processes together.
- Each process computes with one thread, also when it rebuilds batches. Only the attacks between
  pieces use up to four, for 0.1 ms of each update.
- Ctrl-C reaches only the main process. It is blocked while processes start, so that they inherit
  this, and it is handled right afterwards.
- A process ends by itself when the main process is gone. It looks between two updates, and a waiting
  pipe ends anyway.
- After any error the main process ends all processes, first politely, then by force, and waits for
  them.

### Failures

They stay as they are. If anything fails, is killed, or is interrupted, the generation is lost, nothing is
published, and `resume` plays it again. The error names the agent and what happened in its process.

### Times

- `replay to ready inputs` is the drawing, and `learning` is the real time from starting the processes
  until the last state is in its learner. They do not overlap, so parts still add up to the whole.
- A new part of the report, `learners`, has N and for each agent the times in its own process: start,
  restoring, rebuilding and encoding, updates, and sending. It also has the peak memory of each process.
  **These overlap and are never added to the real time.** With one learner, this part is missing.
- Updates per second are all updates divided by the real time of `learning`.
- The device is not synchronized more often than now.
- `generation_bench.py` gets the times of single updates from the processes. Now it can only see those of
  the main process, and would fail without any. `device_compare.py` refuses to compare reports with
  different numbers of learners.

## Tests

All of them compute on the CPU with one thread and very small networks. "Equal" means networks, targets,
moments, memories, random numbers, counters, reports without times, exports, and the next draws, bit for
bit.

| Test | What it would find |
|---|---|
| 1 and 2 learners are equal over 3 generations, at least 2 of which learn | states that do not reach the games, exports, or the next updates |
| the same with 3 | mistakes with agents that are left over |
| the same with 8, once | mistakes when all learn together |
| 1, then 3, then 1, with a snapshot and `resume` in between | anything that depends on N in a snapshot |
| the processes finish in a forced, reversed order | results that depend on who is first |
| results of siblings, of another generation, and with a wrong count | states in the wrong place |
| one process fails after another one has returned its state | half a generation that is published |
| a process is killed while it receives, while it learns, and while it sends | hanging, and processes left behind |
| Ctrl-C while processes start, learn, and end | the same |
| the main process is killed | processes left behind |
| the new method of `Learner`: same objects, marks, a failure in the middle, a state that does not fit | references to old objects, and learners that are half new |
| a strict run refuses more than 1, also when resumed | bits that were promised and not kept |

Equal bits on `mps` are not tested, because two runs of today do not have them either.

## Measurements that decide

On the owner's M4 Pro, plugged in and with nothing else running:

1. `learner_check.py --require mps` passes.
2. `generation_bench.py --full` with 1, 4, and 8 learners, three times each, in changing order. That takes
   about four hours and can run over night. It has all three networks, real batches, starting,
   and heat, so `parallel_bench.py` is not extended.

Accepted if:

- all tests above and the whole test suite pass, and no process is left behind,
- the whole generation takes at least 25% less time than with 1 learner,
- the machine does not swap.

The number to recommend is the smallest one within 3% of the fastest. **We expect 4**: by projection it is
3.7% behind 8, which is less than this benchmark can tell apart, with half of the memory.

Only the M4 Pro is supported for now. The M5 with 16 GB was not measured.

## Measured

By the owner at `f2cbdab`, reported on 2026-12-31, 9 runs with `--full`. Minutes of a whole generation:

| Learners | Round 1 | Round 2 | Round 3 | Mean | Against 1 |
|---|---:|---:|---:|---:|---:|
| 1 | 29.50 | 29.39 | 29.60 | 29.50 | |
| 4 | 18.08 | 18.14 | 17.84 | 18.02 | 39% less |
| 8 | 85.63 | 68.05 | 87.21 | 80.30 | 2.7 times as long |

- `learner_check.py --require mps` passed, and 4 learners pass the limit of 25%.
- **8 was expected to be slightly faster than 4 and is far slower.** Runs of 20 s for each number did not
  show it. Half of its updates took over 1.5 s, and one in twenty over 21 s. The reason is not known.
- Whether the machine swapped is not recorded by the benchmark and was not reported.
- A usual generation is projected to take 15.8 minutes with 4 learners and 25.9 with 1. All runs contained
  the joined check, so this difference is that of parallel learning alone.
- **The joined check was removed afterwards**, as its gain was not larger than the noise. Whole generations
  were not measured again without it.

## Expected

This was written before the measurements. About 18 to 19 minutes for a usual generation with 4 learners instead of 31. This is a projection. It
does not contain starting the processes, whose first update alone took 4 s in the measured generation.

## Order of the work

1. The joined check, which has [a text of its own](2026-12-30-joined-finite-check-design.md), and was removed again.
2. The new method of `Learner`.
3. Learning in processes, with the tests of failures.
4. Times in the report and in `generation_bench.py`.
5. The measurements, and then the recommended number in the documentation.

## Not a part of this

Other settings of learning, FP16, fused AdamW (it rounds differently, and old snapshots would refuse
it), faster games, processes that stay alive between generations, and parallel learning in
`cloud_run.py`.
