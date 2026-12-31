# Checkpoints, recoveries, and forks in `rinchess_rl.checkpoint`

This document defines what survives the end of a process, how it is written, and what can be done
with it. [POPULATION.md](POPULATION.md) defines the training that is stored here, which does not
change by being stored.

This is phase IV-C.4, with the eight instances of IV-C.4.1 and the evaluations of IV-C.5, which
[EVALUATION.md](EVALUATION.md) defines. **No run was trained for longer than a test.**

| Module | Responsibility |
|---|---|
| `files`, `arrays`, `bundle` | durable files, packed numbers, and directories with a manifest |
| `randomness`, `environment` | global random numbers, and with what a run was made |
| `snapshot`, `exports` | a complete population, and all agents for inference |
| `records`, `control`, `retention` | commits, pending work and stops, and what is kept |
| `history`, `candidates` | reading a run from its last commit, and looking at damaged runs |
| `store` | locks and publication |
| `identity` | what a run is, which never changes |
| `session` | the only writer of a run, with its population |
| `branches` | recoveries, forks, and complete checks |
| `rounds`, `contestants`, `evaluations`, `reports` | what the evaluation of a run needs, who plays, playing it, and its reports |
| `exhibitions` | games to watch |
| `backup`, `lease` | copies in another place, and who may write them |

```python
from pathlib import Path

from rinchess_rl.checkpoint import ManagedRun, fork, verify
from rinchess_rl.population import smoke8_config

place = Path("results/runs/first")
with ManagedRun.create(place, smoke8_config(seed=0)) as run:
    run.run_generation()  # Returns after the generation is on the disk.
with ManagedRun.resume(place) as run:  # Also in another process.
    assert run.completed == 1
    run.run_generation()
fork(place, Path("results/runs/warm"), "warm", "less noise", schedules={"delta1": "free"})
assert verify(place).commits == 3
```

## What is guaranteed

**A new process goes on from the last published boundary.** A boundary lies between two
generations. If a process ends in the middle of the updates of the last agent, the whole generation is
lost, with the updates of all others, its games, its draws, and its carry, and it is played
again.

- **On every device**, all stored numbers come back exactly: networks, moments, steps, memories in
  the order of their slots, counters, and random numbers.
- **On the CPU in the strict profile**, everything that follows is equal in every bit too. The
  profile is one thread of PyTorch, one worker, and deterministic operations. A run created with
  `is_strict=True` (`--strict`) refuses to go on without it, or with another version or processor.
- **How many agents learn at the same time** (`learners`, `--learners`) is no property of a run. Every
  `resume` can choose another number, and if it is more than 1, a snapshot says so. The strict profile
  needs 1.
- **On `mps` and `cuda`, later numbers can differ in the last bits**, and then grow apart. That is
  not caused by storing: a learner there does not even repeat its own gradients.
- Nothing is promised between different devices, versions, or numbers of threads.

The number of completed generations C is also the number of the next generation. The initial
boundary has C = 0, and its last generation is `None`. It is published before anything is played.

| Operation | Run | Directory | Meaning |
|---|---|---|---|
| `create` | new | empty | publishes new networks |
| `resume` | same | same | goes on from `HEAD`, or refuses |
| `recover` | same, new branch | empty | goes back to a snapshot that somebody has named |
| `fork` | new, with a parent | empty | another experiment with everything that was learned |
| `inspect` | | read only | reads small files |
| `verify` | | read only | checks all files, restores the current state, and plays its games again |

## Programs

```sh
uv run --locked python examples/checkpoint_run.py create results/runs/first \
    --config pilot8 --device mps --generations 5 --minutes 240
uv run --locked python examples/checkpoint_run.py resume results/runs/first \
    --device mps --generations 5 --minutes 240
uv run --locked python examples/checkpoint_run.py inspect results/runs/first
uv run --locked python examples/checkpoint_run.py verify results/runs/first
uv run --locked python examples/checkpoint_run.py recover results/runs/first results/runs/second \
    --snapshot s00000004-0123456789ab --reason "the last one is damaged"
uv run --locked python examples/checkpoint_run.py fork results/runs/first results/runs/warm \
    --run warm --reason "less noise for delta1" --schedule delta1=free
```

`--config pilot8` creates a run of eight instances and `--config pilot` one of four agents. All other
commands read from the directory which one it is.

With `--evaluate`, `create` makes a run that also plays the games of [EVALUATION.md](EVALUATION.md) and is
complete after `--limit` generations. Only a new run can have that.

`--generations` counts **additional** completed generations. With 0, the run is only opened. The
time of `--minutes` includes writing. It is only looked at between two generations, so a generation
that takes longer than the last one can exceed it. Ctrl-C is safe at any moment. At the end, the
program reads the directory again and prints what is there.

`population_run.py` works as before. Nothing can go on from its directories.

## The directory of a run

```text
run.json              what the run is: names, configuration, and receipt. Written once
HEAD                  the name and the hash of the commit that is valid
commits/<id>.json     one published step, with the hash of the one before it. Kept forever
events/<id>.json      its report, result, or reason. Kept forever
snapshots/<id>/       a complete state: a manifest and 22 files, or 14 for four agents
exports/<id>/         all agents for inference, and set.json. Kept forever
staging/              what is not finished
generations.jsonl     a copy of all reports for people
reports/<round>/      tables and games of an evaluated run for people. Can be made again
```

A name contains C and random digits of the system, so a new attempt never meets an old file.
Documents are strict JSON without repeated names. Tensors and memories are plain numbers with a
table of their types and shapes, so reading them cannot run code. Exports are files of
`save_exported`, and `load_exported` reads them. `examples/export_agent.py` turns them into engines, see
[README.md](README.md#agents-as-engines). The manifest lists size and SHA-256 of each file.
Both are compared before a file is used. Links, other files, and other names are errors.

**Checksums find damage, not intention.** Whoever can write to the directory can also write right
checksums. So all parts are also compared with each other: the budget must fit the updates and the
carry, serial numbers the generations, streams the number of draws and discards, slots the counters,
and the report the state. All retained games are played again. A state that passes can still be a
forgery by somebody who knows all of this.

**Versions.** `run.json`, the manifests of snapshots, and `set.json` have version 1 for four agents and 2 for
eight instances, whose configuration has a `tournament`. Runs of four agents are written exactly as
before, so earlier programs can go on from them and this one from theirs. An earlier program refuses a run
of eight with `version is 2, and this version only reads 1`. The file of a single exported agent is
the same for both. Of a run with an evaluation, only `run.json` is different: it has version 3 and the
`evaluation`, so earlier programs refuse it instead of going on without its games. Runs without one are
written exactly as before.

### Publication

1. The writer holds a lock on the directory, and `HEAD` must still name the last commit.
2. The space on the disk must suffice for everything new and a reserve of 256 MiB. Nothing is ever
   removed to make room.
3. All files are written to `staging`, synchronized, closed, read again, and compared. The manifest
   comes last. The snapshot is decoded and compared with the memory in every bit.
4. The directory gets its name, and then the event and the commit get theirs.
5. **`HEAD` is replaced atomically, and its directory is synchronized. Only this publishes.**
6. Afterwards, `generations.jsonl` is brought up to date, except after a result, and old snapshots are removed. A failure
   here is a warning, because both can be done again.

If something fails before step 5, the old boundary is valid. The session ends then, because its
memory is ahead of the disk. If only the last synchronization fails, `UncertainPublicationError`
says so. Then `resume` finds one of both boundaries as a whole and synchronizes it first.

A complete directory that `HEAD` does not lead to means nothing. Nothing is chosen by its name or
its time.

**Limits of this.** On macOS, `F_FULLFSYNC` asks the drive to empty its cache; if a filesystem does
not support it, and on Linux, `fsync` is used. A drive can still lose what it has confirmed. Files
are read back from the cache of the system. Tests kill processes at each step, which does not show
what happens without power. Network filesystems are not supported.

### What is kept

| What | When | How long |
|---|---|---|
| snapshots | every C, also 0 | the latest three, with the current one |
| snapshots of milestones | C = 100, 200, … | forever |
| pinned snapshots, and those with pending work | | as long as that |
| exports | C = 10, 20, …; in an evaluated run C = 0 and all multiples of 10 and of 25 | forever |
| commits and events | each step | forever |

At C = 103, the snapshots 100 to 103 and the exports 10 to 100 exist. Several commits about one
snapshot count once. While somebody reads a run, for example for a fork, nothing is removed, and the
next publication does it. Directories that the run did not publish are never removed. A process that was killed can
leave one, as large as a snapshot. `inspect` lists them as `leftovers`, and while nobody writes the run,
they can be deleted by hand.

`examples/checkpoint_run.py` estimates the space for all generations before the first one. This is
what they need at most, if all games are as long as the rules allow and nobody pins a snapshot: 216
MiB for five generations of the pilot, 652 MiB for 100, and 8.3 GiB for 1,000. [Usual
games](#disk-for-a-long-run) need about half to three quarters of that. For evaluated runs, it contains their
exports, results, and reports, and `--generations 0` still needs the space of the pending games.

### Random numbers

| Source | Used by a run | In a snapshot |
|---|---|---|
| `reservoir` and `draws` of each agent | yes, they advance | their states |
| `tickets`, `start`, `population-play` | yes, new for each name | no: seed, generation, and names give them again |
| `population-init`, and the CPU generator of PyTorch during construction | for new networks; then put back | no |
| global generators of Python, NumPy, PyTorch, and the device | no | their states |

No key contains the name of a run, a time, or a directory. The global generators are restored last,
after everything that could use them. If anything fails, they stay as they were. If a device cannot
keep its state, `UnsupportedError` says so, and the run does not go on. New global generators begin
anywhere; `checkpoint_run.py create` seeds them.

**An evaluation cannot use up the global random numbers of the training.** What a schedule takes is
put back when it ends, also if it fails or is interrupted. Each generation begins with the global
random numbers of the published boundary, whatever used them since, as it would in a new process. So
it has no effect on a run to seed them between two generations.

### Environment

Every snapshot names versions, device, threads, and the revision of the source, without names of
people, computers, or directories. To resume, these must be equal: type of the device, PyTorch,
NumPy, major and minor version of Python, default type of floats, machine, and all format versions of
this package. **There is no migration.** Everything else is a note. In the strict profile, threads,
workers, system, processor, and the kind of build must be equal too. Another revision is always only
a note, so whoever changes the training between two generations must know what that means.

## Pending work and stops

[Evaluated runs](EVALUATION.md) use this, and find their own schedule in `run.json`. In all others, no
schedule is enabled, and exports alone never create work.

- A schedule can name fixtures for a new boundary, but never for the initial one. They are committed
  together with it.
- A definition and a fixture can be any printable text of up to 200 characters. Names that only look
  alike when they are joined, such as `a/b` with `c` and `a` with `b/c`, are different work.
- In an evaluated run, `record_result` only takes results that are right, see
  [EVALUATION.md](EVALUATION.md#what-is-checked). In all others, a result can be anything.
- `record_result` publishes one result with the remaining work, and perhaps a decision to stop, as
  one commit about the same snapshot. What it took can be stored next to it as `telemetry`, which does not
  belong to the result. The same result again changes nothing. Another one for the same
  fixture is a `ConflictError`. After a crash, the work can be done again, and only one result counts.
- `run_generation` raises `ControlError` while something is pending or after a stop.
  `store.clear_stop` needs a reason, and both stay in the history.

## Backups

`Backups` in `checkpoint/backup.py` keeps copies on storage that promises neither locks, nor renames, nor
an order of writes, such as a mounted Google Drive. `examples/cloud_run.py` uses it after each
generation, see [COLAB.md](COLAB.md).

| Path | Content |
|---|---|
| `packs/*.log.tgz` | what is new since the backup before: commits, events, exports, reports. Kept forever |
| `packs/*.state.tar` | one snapshot. Removed when no receipt needs it |
| `receipts/*.json` | a complete backup: the head, and all packs with their sizes and hashes |
| `lease.json` | which session writes |

Every file has a new name and is read back. The receipt is written last, so an interrupted backup does
not exist, and the one before is as it was. `restore` reads the newest backup completely, builds the run
in another directory, checks the history and all bundles, and only then gives it its name. If anything is
wrong, it says so and takes the backup before. The latest three can be restored, and the last one from
which a run was restored. That one is proven: storage that uploads later can lose a pack without telling
the session that wrote it, and then all backups after it are lost too. A restored run has the
same files as the original, apart from `generations.jsonl`, which `resume` makes again.

Nothing chooses between two histories: if two sessions continued one run, `restore` needs the name of a
receipt. A backup is no recovery and no fork. The branch stays the same, because only one of them
goes on.

## Recoveries

`resume` never goes back on its own. If `HEAD`, a commit, or a snapshot is damaged, it refuses, and
the program lists what `recover` could use:

- **published**: `HEAD` leads to it, or a later commit contains its hash. Name the snapshot.
- **ambiguous**: it is complete, but nothing proves that it was ever published. That also applies to
  the last commit if `HEAD` itself is lost. Name its commit to accept that.

A recovery copies the snapshot byte by byte and keeps pending work, a stop, and known results. The
source stays as it is, also its earlier reports and exports, which are not copied: keep it. If older
commits are damaged, `history_gap` in the receipt says from where on results are unknown.

Of an evaluated run, the exports that later games need and the latest results are copied too, see
[EVALUATION.md](EVALUATION.md#exports-recoveries-and-forks). The same is true for the exports of a fork.

## Forks

A fork needs a published snapshot without pending work or a stop. `run.json` gets a receipt with the
parent, its snapshot and commit with their hashes, C, the reason, and all changes. The child does not
need its parent afterwards.

- **Nothing is reset.** Networks, moments, memories, warm-up, carry, schedules, and random streams
  go on. This version has no option for a reset.
- **Games get the name of the child**, with their starts and the names of their parents, also of
  parents that are not retained any more. Only the field of the run changes. So inherited games can
  be parents of new ones, and games of any other run still cannot.
- The last report and `first_mate` stay those of the parent. `ancestry` says who played which
  generations. Reports of the parent are not copied as work of the child.
- A child without changes does exactly the same as its parent, apart from names.
- `--schedule AGENT=VARIANT` gives an agent the exploration of another variant for all future games.
  Only variants with the same network are possible, so `delta=free` and `alpha=exploratory` for four agents. The
  schedule goes on at the same number of updates. Exports contain the new variant.
- For eight instances it is `delta1=free` or `alpha2=exploratory`. Siblings keep their schedules, and the
  family, the pairs, and the quotas do not change. A child of a parent with an odd C goes on with the
  quotas of an odd generation.
- `--limit N` gives a child of an evaluated run another number of generations. Its protocol cannot change.
- Everything else is refused: other networks, rules, agents, capacities, budgets, and seeds. So four
  agents never become eight, or the other way round. Expansion needs a new run.
- With epsilon = 1, all choices are uniform, so another temperature changes nothing yet.

A smoke run stays a smoke run.

## Checks

```sh
uv run --locked python examples/checkpoint_check.py --cpu --profile smoke8
uv run --locked python benchmarks/checkpoint_bench.py --quick --device cpu --profile smoke8
```

Without `--profile`, these check and measure four agents as before.

On a physical Mac with Apple silicon:

```sh
uv run --locked python examples/population_check.py --require mps --profile smoke8 --json population8.json
uv run --locked python examples/checkpoint_check.py --require mps --profile smoke8 --json checkpoint8.json
uv run --locked python benchmarks/population_bench.py --quick --device mps --profile pilot8 --json bench8.json
uv run --locked python benchmarks/checkpoint_bench.py --quick --device mps --profile smoke8 --json storage8.json
```

The check compares stored numbers exactly. Then both learners, restored and never stored, get the
same batch. Values and gradients are compared with the tolerances of `learner_check.py`, next to how
much the device differs from itself. The steps of the optimizer are compared for equal gradients.

Measured on a virtual Mac with an M4 Pro, four cores, and 6 GB, on the CPU, in one process each and with
five repeats. These are no numbers of a physical Mac.

| After 2 updates, median and p95 in ms | `smoke8` | `smoke` |
|---|---:|---:|
| capture | 165, 241 | 81, 86 |
| pack | 73, 86 | 36, 39 |
| write, hash, and synchronize | 585, 740 | 283, 338 |
| read back and hash | 37, 39 | 18, 18 |
| decode and compare | 303, 353 | 139, 141 |
| **publish**, with the three rows above and the store | 1,005, 1,188 | 504, 556 |
| read and check a snapshot | 139, 141 | 67, 68 |
| build, play the games again, and copy | 803, 868 | 356, 407 |
| **resume**, until the next generation can begin | 952, 1,038 | 486, 503 |
| one snapshot | 87.8 MiB | 43.9 MiB |
| one set of exports | 22.6 MiB | 11.3 MiB |
| up to four snapshots while one is written | 351 MiB | 176 MiB |
| peak of the process, with the measurement | 1,244 MiB | 774 MiB |

An earlier measurement of four agents, with ten repeats:

| Smoke population after 2 updates | median ms | p95 ms |
|---|---:|---:|
| capture | 93 | 145 |
| pack | 40 | 95 |
| write, hash, and synchronize 14 files | 419 | 500 |
| read back and hash | 20 | 23 |
| decode and compare | 162 | 189 |
| manifest, rename, event, commit, and `HEAD` | 55 | |
| **publish**, the last four rows with checks of the store | 670 | 794 |
| read and check a snapshot | 77 | 94 |
| build, play the games again, and copy | 438 | 542 |
| **resume**, until the next generation can begin | 518 | 640 |

One snapshot has 43.9 MiB, almost only the 4 x 10.6 MiB of networks and moments, and a set of exports
11.3 MiB. While one is written, there are up to four snapshots, 176 MiB. The process needed 771 MiB
at most, with the measurement. The networks of the pilot have the same size. Its memories were filled
with random games: 2,398 games in 1,000,000 slots are 13.0 MiB, packed in 6 ms and restored with all
rules in 0.15 s (three repeats).

### Disk for a long run

First four agents, and [below](#disk-for-eight-instances) eight.

The memory above was full after about ten generations, so 417 rows shared a game. **It does not show
what a long run needs.** The reservoir spreads the same 200,000 historical rows over more and more
games, and one row keeps its complete game. `benchmarks/checkpoint_sparse.py` repeats 1,920 real
random games of 276 plies under new names, and takes a uniform sample of all rows that left the
queues, which is the law of the reservoir:

| C | different games | `replay.bin` | snapshot |
|---:|---:|---:|---:|
| 10 | 2,400 | 13 MiB | 57 MiB |
| 100 | 23,458 | 44 MiB | 88 MiB |
| 400 | 78,881 | 134 MiB | 177 MiB |
| 1,000 | 130,452 | 224 MiB | 268 MiB |
| no limit, a game for each historical row | 200,000 | 338 MiB | 382 MiB |
| the same with the longest possible games | 200,000 | 631 MiB | 675 MiB |

The memory at C = 1,000 was really packed, read, and restored (three repeats, median). For the
memory alone, a publication packs it in 0.3 s, reads it in 0.8 s, and checks and compares it in 0.3 s,
besides writing five times as many bytes. A resumption reads it and plays all games again in 4.7 s.
The process needed 2.3 GiB at most, without any network. The other sizes are counted, and the last
two are calculated.

**A projection** for the pilot with games like these, no pins, and 70 kB for each report:

| C | snapshots | exports | kept | while writing |
|---:|---|---:|---:|---:|
| 100 | 3 latest, one of them the milestone | 10 | 384 MiB | 472 MiB |
| 1,000 | 3 latest and 10 milestones, one of them both | 100 | 3.6 GiB | 3.9 GiB |

If the history stayed as it is after ten generations, these would be 290 MiB and 1.8 GiB. Trained
agents can play shorter or longer games. After C = 1,000, each 100 generations add a milestone and
ten sets of exports, about 380 to 500 MiB.

### Disk for eight instances

```sh
uv run --locked python benchmarks/checkpoint_sparse.py --profile pilot8 --measured 100
```

This plays 4,480 real random games of 277 plies with the pairs and quotas of eight generations and
repeats them in the same way. It took 15 s and 1.2 GiB of memory; with `--measured 300`, it took 2.2 GiB.
**Without `--measured`, it packs C = 1,000, which needs about 4 GiB by extrapolation** and was not done.

| C | different games | `replay.bin` | snapshot | |
|---:|---:|---:|---:|---|
| 10 | 5,599 | 27 MiB | 115 MiB | counted |
| 100 | 54,018 | 100 MiB | 188 MiB | packed, read, and restored |
| 300 | 142,454 | 243 MiB | 331 MiB | packed, read, and restored |
| 1,000 | 275,669 | 478 MiB | 566 MiB | counted |
| no limit, a game for each historical row | 400,000 | 619 MiB | 707 MiB | calculated |
| the same with the longest possible games | 400,000 | 1,261 MiB | 1,349 MiB | calculated |

At C = 300, packing took 0.3 s, reading 0.8 s, and checking all rows and playing all games again 5.4 s
(three repeats, median), without any network.

**A projection** and no measurement, with games like these, no pins, and 330 kB for the report of a
generation. That is a little more than the 312 kB which one with short games left, with its copy:

| C | kept | while writing |
|---:|---:|---:|
| 100 | 821 MiB | 1,009 MiB |
| 1,000 | 7.7 GiB | 8.3 GiB |

This is a little more than twice as much as for four agents: twice as many memories, and 560 games in
a generation instead of 240, so fewer rows of a memory share a game. `checkpoint_run.py` estimates 437 MiB for five generations of `pilot8` at most, 1.4 GiB for 100, and
18.5 GiB for 1,000. With an evaluation, these are 437 MiB, 1.5 GiB, and 19.8 GiB.

## Limits

- Physical Macs, CUDA, and Linux are untested here.
- One process writes a run, on a local filesystem of macOS or Linux.
- A snapshot is complete, so each one contains all networks and memories again.
- Writing happens between two generations, and training waits for it.
- Recovered runs and forks without an evaluation have no earlier exports of their own.
