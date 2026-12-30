# Several agents learn at the same time

Status: proposed, not approved yet.

## Why

A usual generation of `pilot8` takes 31 minutes on the owner's Mac (M4 Pro, 12 cores, 24 GB), and
about 29 of them are learning: 8 agents with about 596 updates each, one agent after the other. The
goal is to make training faster **without changing the experiment**: still eight agents, the same
games, batches, number of updates, and settings.

## What was measured

`benchmarks/parallel_bench.py` on that Mac, revision `30b46e9`, `mps`, 20 s for each layout:

| Layout | Updates per second | Learning of 8 agents |
|---|---:|---:|
| today | 3.17 | 25.1 min |
| 2 on the GPU | 4.85 | 16.4 min |
| 3 on the GPU | 5.44 | 15.0 min |
| 2 on the GPU, 2 on the CPU | 5.56 | 14.9 min |
| 8 on the CPU | 4.13 | 19.4 min |

The minutes are projections. That for three on the GPU differs from the 16.4 of the program, because
the last two agents run faster than three did. No layout got beyond 5.6, so that is about the limit of
this machine. Four or more on the GPU were not measured.

## Approaches

1. **All agents on the GPU, some at a time. Proposed.** As fast as the best mix, every agent is treated
   the same, as today, and the CPU stays free.
2. **Two on the GPU and two on the CPU.** Equally fast. But agents would differ by the rounding of their
   device, and it needs twice the memory and a fixed place for each agent.
3. **One pass of the GPU for several agents.** Two agents took 388 ms instead of 307 ms one by one, on
   a virtual Mac. Rejected.

## Design

- A new option `--learners N` for `create` and `resume` of `checkpoint_run.py`, and for
  `generation_bench.py`. The default is 1, which is exactly what happens now. `--strict` needs 1.
- `N` is no part of the configuration of a run, like `--workers`. **An existing run can go on with
  it**, and can go back to 1.
- When a generation begins to learn, it starts `N` processes, and ends them afterwards. Starting takes
  seconds, and nothing stays in memory while games are played. Each process takes the next agent that
  waits, until none is left.
- The main process keeps the replay memory and all agents. It draws the batches of each agent, in the
  same order as now, and sends them to its process, a few in advance. A batch has about 120 KiB.
- A process gets the state of the learner, makes all updates of this generation, and sends back the new
  state and the numbers for the report. The main process replaces its learner by one with this state,
  through `Learner.restore`, which already checks every number.
- States are sent as packed arrays and never by pickling `LearnerState`: its tensors share memory, so
  that made 5.7 GiB of one agent.
- **Failures stay as they are.** If a process fails or is killed, or after Ctrl-C, all others are ended,
  the generation is lost, and `resume` plays it again. Nothing incomplete is published.
- The report has the real time of learning, and for each agent the time in its own process.

**Second, separate change:** after each step, the learner looks at 540 parameters and their moments one
by one for numbers that are not finite. Joining them first finds the same and takes 8 ms instead of 29,
on a virtual Mac. No result changes.

## How we know that it is right

- On the CPU with one thread, a generation with `--learners 2` gives bit for bit the same networks,
  moments, memories, and next batches as with 1.
- A run that is stopped and resumed with another `N` is accepted.
- A process that fails, is killed, or is interrupted loses only its generation and leaves no process.
- The joined check notices NaN and both infinities in every parameter and moment.
- On the owner's Mac: `learner_check.py --require mps`, then `generation_bench.py --full` with 1, 3, 4,
  and 8 learners, which decides which `N` to use.

On `mps`, the last bits can differ from those of a run with one learner. They already differ between
two equal runs there.

## Expected

About 20 minutes for a usual generation instead of 31. This is an estimate from the numbers above.

## Not a part of this

Other settings of learning, FP16, fused AdamW (it rounds differently, and old snapshots would refuse
it), faster games, and parallel learning in `cloud_run.py`.
