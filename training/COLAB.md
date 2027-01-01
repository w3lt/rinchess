# Training on Google Colab

[`notebooks/colab.ipynb`](notebooks/colab.ipynb) checks a runtime with an NVIDIA GPU, measures it, and
trains there in sessions that can end at any moment. The notebook only collects settings. All work is
done by programs in `examples/` and `benchmarks/`, which also run without Colab.

> **Nothing here has run on CUDA or on Colab yet.** The machine on which it was written has no NVIDIA
> GPU. [What is known](#what-is-known-and-what-is-not) says what was tested, what was simulated, and
> what only the first sessions can show.

## The first sessions

Do these steps in this order, and **stop when 20 units are used**. Look at the number of units
(**Runtime > View resources**) before and after each step and write both down: this is the only
measurement of what a runtime really costs.

| step | GPU | `MODE` | why |
|---|---|---|---|
| 1 | T4 | `validate` | the installation works, and the GPU computes with FP32 |
| 2 | T4 | `correctness` | everything agrees with the CPU. **Stop if anything fails** |
| 3 | L4 | `generation-benchmark` | the time of a whole generation, and a projection of the costs |
| 4 | L4 | `full-benchmark` | isolated updates, which can be compared with those of the M5 |
| 5 | A100 or G4 | `generation-benchmark` | only if enough of the 20 units are left |

Step 3 alone answers which runtime needs the fewest units for a generation, if it is repeated on each
GPU. A faster GPU is not automatically cheaper: games need the processor too, and it waits for them.
Repeat step 2 on the GPU that you choose for training, because every model has its own kernels.

### Before you begin

1. **Units.** The terms of Colab do not allow chess training on runtimes that are free of charge. You
   need a positive balance of compute units.
2. **Open the notebook**: in Colab, **File > Open notebook > GitHub**, `w3lt/rinchess`, and
   `training/notebooks/colab.ipynb`. The repository is public, so nothing asks for an account of GitHub.
   Do not save a copy with outputs into the repository.
3. **Choose the GPU**: **Runtime > Change runtime type**. Set `GPU`, for example to `L4`, and the
   notebook ends before it installs anything if Colab gave you another one. G4 is `RTX PRO 6000`.
4. **Read the rate** of the runtime in **View resources** and enter it as `UNITS_PER_HOUR`. Google
   documents no interface for it, so nothing here can look it up.
5. **Set `MODE`**, then **Runtime > Run all**.

The first run installs Rust and PyTorch for CUDA and compiles the extension. Run all again does this
only if something changed. Results go to `MyDrive/rinchess/results/`, each time into a new directory.

### Other places for the code

`REVISION` is a branch, a tag, or a hash. The notebook prints the hash that it got. If the repository
were private: create a token of GitHub that can only read this repository, save it under **Secrets** in
Colab with access for the notebook, and enter the **name** of that secret as `TOKEN_SECRET`. The token
is never in a cell, an output, or an address.

## Comparing devices

`update_bench.py --compare` is still only for two revisions on one machine. Reports of different
machines need [`device_compare.py`](benchmarks/device_compare.py):

```sh
# Isolated updates: the full reports of the M5, and those of the mode full-benchmark.
uv run --locked python benchmarks/device_compare.py m5.json l4/report.json a100/report.json \
    --states m5-states.json --markdown updates.md

# Whole generations: run the first line on the M5, with the revision that Colab used.
uv run --locked python benchmarks/generation_bench.py --quick --evaluate --device mps --json m5-gen.json
uv run --locked python benchmarks/device_compare.py m5-gen.json l4-gen/report.json --markdown generations.md

# What a runtime costs, also for a time that you only assume.
uv run --locked python benchmarks/costs.py --units-per-hour 2 --reports l4-gen/report.json
```

It refuses reports about other work, from other learners, of other code, with TF32, or with a failed
check. It never says which device is faster: one session shows how much its own rounds vary, and
nothing about other sessions or machines.

- **`--states`** is needed for reports that were made before this program existed. Processors round the
  random numbers of a new learner differently, so its hash can differ between a Mac and Linux. Newer
  reports have a sketch that tells rounding from a real difference. For the M5, write it once, on the
  M5: `uv run --locked python benchmarks/device_compare.py --describe-states m5-states.json`.
- **Isolated updates and generations are different questions**, and no comparison mixes them.
- The 21.69 min (M5) and 22.84 min (M4 Pro) for a generation were **observed** in real runs with games
  of different lengths. They are printed next to projections and never used in a comparison.
- `generation_bench.py` has the same games on every device, because agents without any update choose
  uniformly. `--quick` makes a sixteenth of the updates and projects the rest. `FULL_GENERATION`
  makes all of them.

## Genesis with seed 2

The run is `pilot8` with eight agents, the evaluation of `EVALUATION.md` with seed 1, and a limit of
1,000 generations, as in the other runs of Genesis. Its configuration is `cc579fab605952f9…`. The first
target is G200. Nothing about the algorithm is different, and only seed and device may be.

**Once, before the first session**: put the `run.json` of the original run into Drive, for example as
`MyDrive/rinchess/reference/run.json`. `start` compares it with the new run and refuses any other
difference.

| setting | first session | every later session |
|---|---|---|
| `MODE` | `start` | `resume` |
| `CONFIRM_TRAINING` | ticked | ticked |
| `REVISION` | the complete hash that `correctness` used | **the same hash** |
| `REFERENCE` | `reference/run.json` | ignored |
| `TARGET` | `200` | `200` |
| `SESSION_HOURS` | `8`, or less | as you like |
| `UNITS_PER_HOUR`, `MAX_UNITS` | the rate, and the most that this session may cost | |

Begin with `MORE_GENERATIONS` = 2, look at the backups with `status`, disconnect the runtime, and
`resume` on a new one. This costs little, and it shows that Drive really has the backups. Such a proven
backup is kept until a later one was restored, so **do not skip this step**.

What ends a session is in [`cloud_run.py`](examples/cloud_run.py): the target, `MORE_GENERATIONS`,
`SESSION_HOURS`, or `MAX_UNITS`, whichever comes first. Time counts from the first cell on this runtime. The
next generation only begins if it ends `MARGIN_MINUTES` earlier. **Units are an estimate** from this
time and your rate. Colab can count differently, and it counts until you disconnect.

Run all again is always safe. `start` refuses if there is a run or a backup, `resume` refuses if there
is none, and at the target nothing happens.

### After a disconnection

1. Connect a new runtime with a GPU. Another model is allowed and becomes a note in the log. Other
   kernels round differently, so the run does not repeat bit for bit, as always on a GPU.
2. Set `MODE` to `resume`, with the same `REVISION`, and **Run all**.

The newest complete backup is restored and the lost generation is played again. If the notebook says
that a session was active some minutes ago, the old runtime may still exist: see **Runtime > Manage
sessions**. If it is gone, wait for 15 minutes, or tick `TAKE_OVER`.

**What can be lost** is the generation that was running, with the evaluation games after the last
backup. With `BACKUP_EVERY` = N, up to N generations. Drive uploads in the background, so a runtime that
disappears right after a backup can also lose that backup. Then `resume` uses the one before.

### If a backup failed

- **During a session** a failure is a warning, and the next generation tries again. After three
  generations without a backup the session ends. The run is still on the runtime: **do not disconnect
  it**. Make room in Drive, or connect it again, and `resume` on the same runtime.
- **A backup that is damaged or incomplete** is skipped and named, and the one before is used. `status`
  reads all of them completely.
- **Two histories**: if two runtimes continued the same run, `resume` refuses to choose. `status` lists the
  backups. Enter the one to keep as `BACKUP`. The others are given up by later backups.
- **`the last backup was made with the revision …`**: enter that hash as `REVISION`.
- **On your own computer**: copy the directory of the run from Drive. `cloud_run.py resume` with
  `--device mps` or `cpu` restores it, but refuses to go on, because a run with an evaluation belongs to
  one kind of device. All tools that only read, such as `checkpoint_run.py verify`, work with what it
  restored.

### Drive

A run needs a local disk, because of its locks and its renames, so it is never on Drive. Drive gets
[backups](CHECKPOINTS.md#backups): one snapshot of 115 MiB at G10 to 190 MiB at G100 after each generation, and a
small pack with everything else, which stays. The latest three can be restored, and
the last one that a runtime was restored from. At G200, expect about 2 to 3 GiB.

- **The trash counts.** Drive moves removed files to its trash. Their content is emptied first, but
  whether Drive really counts them as empty is unknown. Look at the used storage after the first
  session, and empty the trash if it grows.
- A directory of Drive should not have more than 10,000 files. This run
  adds one or two for each generation, so G200 is far from that.
- Never edit, move, or rename anything in the directory of a run.
- `reports/` and `logs/` there are copies for people. Nothing reads them.

### Ending

- **Interrupt the cell once.** The generation is finished, saved, and uploaded. A second interruption
  ends at once and loses the generation.
- From another computer: create an empty file `STOP` in the directory of the run in Drive. It can take a
  minute until the runtime sees it.
- Wait for the last cell, which waits for Drive. **Then disconnect: Runtime > Disconnect and delete
  runtime.** A runtime without work costs as much as one that trains. `DISCONNECT_AFTER` does this by
  itself, but only if everything before it was successful.
- To let the agents play as engines, restore the run on your computer with `Backups.restore`, see
  [Backups](CHECKPOINTS.md#backups), and then [turn them into files](README.md#agents-as-engines).

## Numbers on CUDA

- **FP32 only.** Products of matrices with TF32 are switched off explicitly, for normal ones and for
  those of cuDNN, where they are on by default. This is looked at before every generation. There is no
  AMP, BF16, FP16, or `torch.compile`. All of these settings are in the records of the run and in every
  report.
- **What is compared.** The checks are those that a Mac has to pass, with the same tolerances: values,
  loss, and gradients against the CPU, whole updates against 64 bits, clipping, the target network,
  batches, snapshots, and numbers that are not finite. `numerics_check.py` adds products against 64 bits
  with a limit of 1e-5. FP32 is off by 7e-7 on the CPU, and factors rounded to the bits of TF32 by 3e-4, so
  the check would notice TF32 whatever a setting claims.
- **Not repeatable bit for bit.** Two equal updates can differ in the last bits on CUDA, as on `mps`,
  because sums are added in another order. Differences grow over a run. Games, batches, and all
  random choices depend on seeds only. The strict profile, which repeats every bit, remains for the CPU.
- **Different from `mps`.** CUDA has a counter for the largest memory in use, and its own kernels for
  attention: the reports say which are enabled. The defect of `nn.Linear` on virtual Macs is looked for
  here too.
- **Resuming** needs the same version of PyTorch with the same build, such as `2.16.0+cu132`. The lock file
  provides it. Another GPU or driver is only a note.

## What is known, and what is not

| tested here, on a Mac without an NVIDIA GPU | simulated here | only Colab can show it |
|---|---|---|
| all settings, limits, and commands | a full, slow, or broken storage | that the installation works there |
| backups and restored runs, equal bit for bit on the CPU | processes killed while they save | that CUDA passes the checks |
| that repeated commands change nothing | two sessions, also with late files | speed, memory, and costs |
| benchmarks and comparisons, on CPU | reports of NVIDIA GPUs | how Drive uploads, and what its trash counts |
| the cells that get the code | the interruption of a cell | the interruption in Colab, and mounting Drive |

Known limits:

- The lease prevents accidents. Two sessions that begin within the same seconds can both go on until
  one of them sees the backups of the other, and then it ends.
- What was written to Drive is read back at once, but Drive can answer from its cache. Only restoring
  on another runtime proves a backup.
- Colab ends sessions after 12 hours, or earlier. No setting here prevents that.
- The driver has to be 580 or later for this build of PyTorch. `cloud_setup.py` looks at it first.
