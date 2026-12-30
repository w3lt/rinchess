# One look for numbers that are not finite

Status: approved. The owner agreed to do this first and apart from
[parallel learning](2026-12-30-parallel-learning-design.md), approved it, and it is implemented. **The
measurements that decide are still missing.**

## Why

After each step, `Learner._require_finite_state` looks at every trainable parameter and at every tensor of
the optimizer, one by one, for numbers that are not finite. On `mps`, that is more than a thousand small
operations for each update. On a virtual Mac it took 28.4 to 28.9 ms, and 8.1 ms with joined tensors.
**That says nothing certain about a physical Mac**, which has to be measured.

## Design

- The same tensors are checked: parameters, both moments, and the counters of steps, which AdamW keeps
  on the CPU.
- They are grouped by device and by type of number. Each group is joined into one tensor, and that is
  checked at once.
- Everything else stays: the same moment after the step and before the target network follows, the same
  reason, the same `NonfiniteError`, and the same invalid learner afterwards.
- It only reads, so no result can change. Snapshots do not change.
- It needs about 10 MiB for a moment, for each learner that works at the same time.

## Tests

- NaN and both infinities are noticed in **every** parameter, in both moments of each, and in every counter
  of steps.
- The largest finite numbers are accepted. Joining does not add anything up, so nothing can overflow.
- After an error, the learner is as invalid as before, with the same reason.
- Several updates on the CPU with one thread give the same bits as before.
- The existing tests of learning and invalidation pass unchanged. Where one names a line of the code
  that has changed, only that name changes.

## Measurements that decide

`parallel_bench.py --device mps --layouts 1g 4g 8g` on the owner's M4 Pro, at the revision before and at the
one after this change. Its updates contain the check, so this gives all four cases in about five minutes for each round:

| | Checks of today | Joined checks |
|---|---|---|
| One learner | A | B |
| Several learners | C | D |

Three rounds in changing order. D is compared with B and with C. **The gains are not added up**, as both
changes may save the same time between operations of the GPU.

It is kept only if B is faster than A, or D than C, by more than the rounds differ among themselves,
and if neither case gets slower.
