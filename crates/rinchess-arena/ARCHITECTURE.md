# Architecture of `rinchess-arena`

This document explains how the arena is built, which rules it applies, and what
its results mean. How to use it is described in
[experiments/README.md](../../experiments/README.md), API details in the
generated documentation (`cargo doc --no-deps --open`).

```text
experiment.toml ─┐
                 ├─> Experiment ──> Schedule ──> runner ──> workers ──> controller
opening suite ───┘    (config)     (schedule)      │                    (one game)
                                                   │                    │        │
                        report, PGN, CSV <── store + stats           Agent    Agent
                                             (coordinator)
```

| Module        | Responsibility                                                    |
|---------------|-------------------------------------------------------------------|
| `config`      | the experiment format, defaults, validation, path resolution      |
| `openings`    | opening suites                                                    |
| `schedule`    | the complete list of games, a pure function of the above          |
| `estimate`    | cores, memory, and time needed                                    |
| `agent`       | the interface of all participants                                 |
| `agents`      | native, UCI, and random participants, and their identities        |
| `clock`       | time control and lateness                                         |
| `controller`  | one game: legality, claims, failures, adjudication                |
| `record`      | game records and their verification                               |
| `runner`      | worker threads, isolation of failures, early stopping             |
| `store`       | durable results, recovery, compatibility                          |
| `stats`       | scores, Elo, pentanomial counts, bootstrap                        |
| `sprt`        | the sequential test                                               |
| `report`, `pgn` | everything derived from the records                             |
| `rng`, `digest`, `environment` | seeds, checksums, description of the machine     |

The crate contains no `unsafe` code, uses no network, and needed no change to
the other crates. Threads and blocking channels suffice, since the number of
concurrent games is bounded by the number of cores.

## Agents

A participant implements one trait. The arena calls `new_game` before each game
and `decide` for each move. An agent belongs to one thread, sees the whole
[`Game`](../rinchess-core/ARCHITECTURE.md) including its history, and only
*proposes* an action. Everything it reports besides the action is optional, and
what it does not report stays absent in the results.

```rust
use rinchess_arena::agent::{
    Action, Agent, AgentDecision, AgentError, GameContext, MoveInfo, MoveLimits,
};
use rinchess_core::Game;

/// Always plays the first legal move.
struct First;

impl Agent for First {
    fn name(&self) -> &str {
        "First"
    }

    fn new_game(&mut self, _context: &GameContext<'_>) -> Result<(), AgentError> {
        Ok(())
    }

    fn decide(&mut self, game: &Game, _limits: &MoveLimits) -> Result<AgentDecision, AgentError> {
        let mv = game.position().legal_moves()[0];
        Ok(AgentDecision { action: Action::Play(mv), info: MoveInfo::default() })
    }
}
```

A future learned or hybrid agent takes part by implementing `Agent` and getting
a variant in `EngineConfig` and `StandardFactory`, or by speaking UCI.

- **Native** agents run `rinchess-search` on the worker thread. The
  transposition table is cleared before each game and kept within it, as a UCI
  engine does after `ucinewgame`.
- **UCI** agents are described below.
- The **random** agent chooses uniformly among legal moves, from the seed of its
  game. It is a baseline and a test of the arena itself.

Before an experiment starts, every engine is started once. This proves that it
works and yields its *identity*: the name it gives itself, the SHA-256 of its
executable and of any `fingerprint_files`, its effective options, and its budget.
A hash of these is the *fingerprint* recorded with every game.

## UCI engines

Life of a process:

1. Start in its own process group, `uci`, wait for `uciok`.
2. Send options in the order they are written in the configuration. An option in
   `options` that the engine does not offer, or a value it does not allow, is an
   error. In `optional_options` it is skipped and mentioned.
3. `isready`, wait for `readyok`.
4. Per game: `ucinewgame`, `isready`. Per move: `position` with the initial
   position and **all** moves, opening included, so that the engine knows about
   repetitions; then `go`.
5. `quit`, then SIGKILL to the whole process group if it does not exit, and
   always `wait`, so that neither processes nor zombies remain.

By default each game gets a new process. With `keep_alive = true` a process plays
several games, which is faster but relies on `ucinewgame` forgetting everything.
A process that failed is never used again.

Engines are not trusted. Every wait has a deadline. Output is read continuously
into a bounded buffer: lines over 64 KiB are cut, and only the last 1024 unread
lines, the last 16 KiB of standard error, and the last 100 lines of conversation
are kept. If a search exceeds its watchdog, the engine gets `stop` and a short
time to answer. If it answers, it is a search timeout, otherwise it is
unresponsive. Moves are matched against the legal moves of the arena.

No engine gets special treatment. RinChess as a UCI engine goes through the same
code as any other.

Two cases escape the cleanup: a process that moves itself to another process group,
and the arena itself being killed by SIGKILL or SIGHUP. Engines then see the end of
their input, on which most of them exit.

## The course of a game

The controller owns the game. Before each move it looks for the end of the game,
then for a claimable draw, then at the length limit, and only then asks the
agent.

**Endings by rule** follow the core: checkmate, stalemate, dead positions (as far
as material shows them), fivefold repetition, and the seventy-five-move rule.

**Draw claims.** UCI has no message for claiming a draw. Two policies exist:

| `draw_policy` | Threefold repetition and fifty-move rule                     |
|---------------|--------------------------------------------------------------|
| `auto-claim` (default) | The arena claims as soon as a claim is possible, for both sides alike. If a native agent claims with an intended move, the move is played and the arena then claims, exactly as for a UCI engine playing the same move. |
| `strict`      | Only agents claim, under FIDE article 9: in the current position or with an intended move. An unjustified claim loses. Not available with UCI engines, which would be at a disadvantage. |

**No other adjudication.** The arena never resigns for an engine or declares
draws because of an evaluation.

**Cut-off games.** After `max_plies` plies, not counting the opening, a game ends
with the result `*`. It is always shown separately, never as a draw.
`statistics.max_plies` decides what it means for the statistics:

| `max_plies` | Meaning                                                      |
|-------------|--------------------------------------------------------------|
| `exclude` (default) | The result is unknown, so the game does not count. Its opening pair leaves the paired statistics, even if the other game was finished. |
| `draw`      | The game counts as half a point, for both sides. This is a guess, to be chosen deliberately. |

Neither is free of bias. Half a point pulls the score towards 50% if one side was
winning. Leaving pairs out favors results that are reached quickly. If more than a
few games are cut off, raise the limit instead of trusting either policy.

**Losses without checkmate:**

| Class          | Reasons                                                      | In the statistics        |
|----------------|--------------------------------------------------------------|--------------------------|
| Forfeit        | time forfeit, illegal move or unjustified claim, resignation | counted (default)        |
| Engine failure | crash, malformed answer, search timeout, unresponsive        | excluded by default      |

If a side forfeits on time against a bare king, the game is drawn (a
simplification of FIDE article 6.9, which asks whether any sequence of legal
moves leads to mate).

An illegal move is a forfeit, because it is a move that the engine chose. A crash
says something about the software but not about playing strength. Both classes can
be included or excluded, and all of them are counted per engine in the report. An
excluded game also excludes its opening pair from paired inference, so check these
counts first: excluding many failures would favor an engine that crashes in lost
positions.

**Void games.** If an engine cannot start or prepare for a game, or the arena
itself fails, the game has not been played. It is listed in `failures.jsonl`, has
no result, and is tried again by `resume`. After three failed starts in a row an
engine is given up for the session.

## Time

A decision is measured with a monotonic clock from just before the agent is asked
to just after it has answered. For UCI engines this includes sending the position
and receiving the answer. It excludes starting the process, `ucinewgame`, and the
arena's own bookkeeping.

| Setting                      | Default | Meaning                                      |
|------------------------------|--------:|----------------------------------------------|
| `communication_overhead_ms`  | 0       | deducted from each measured time              |
| `margin_ms`                  | 50      | tolerated excess before a move is late        |
| `native_move_overhead_ms`    | 10      | reserved by native agents, like the UCI option `Move Overhead` |

A late move loses even if it is checkmate. The increment is added after a valid
move. There is no pondering, so only one engine per game thinks at a time.

**Node budgets** make deterministic engines reproducible, but only compare
engines that count alike. A node of RinChess is a position visited, quiescence
included. Other engines count differently and spend different time per node. The
arena warns about this. Engine-specific budgets are possible, must be written
explicitly, and produce a warning too.

RinChess reports nodes over UCI after each completed iteration, not at the end of
an interrupted one, so its totals are lower as a UCI engine than as a native one,
although the searches are identical.

## Schedule and concurrency

The schedule is computed before the first game from the configuration, the seed,
and the opening suite. Each opening is played twice with colors reversed, as
games `p000001a` and `p000001b`, unless `openings.paired = false`. Openings are
drawn without replacement by default. In a round robin or comparison, all
pairings use the same openings.

Seeds are derived with SplitMix64 from the experiment's seed and the names of
their purposes. They do not depend on the platform or on library versions.

Workers take pairs from the schedule in order. A pair stays on one worker, so
that both games see similar conditions. Results go through a bounded channel to
the coordinator, the only writer. Neither the number of workers nor the timing
influences which games are played, or, with node or depth budgets, how.

Failures are isolated: an engine can only lose its own game, and a panic in the
arena's own code voids only the game in progress.

With timed budgets, workers compete for caches, memory bandwidth, and thermal
headroom, which changes the strength of all engines. Use one worker for strict
comparisons, and never more searching threads than physical cores. The arena
refuses more threads than logical cores unless told otherwise.

Memory is bounded by workers × 2 × (transposition table + engine), plus the
schedule and a few counters per opening pair. Games are not kept in memory.

## Storage

| File                  | Content                                                   |
|-----------------------|-----------------------------------------------------------|
| `manifest.json`       | checksums, engine identities, and one entry per session with the machine, compiler, revision, and number of workers |
| `config.toml`         | the resolved configuration with all defaults              |
| `schedule.json`       | all planned games and the openings themselves             |
| `games.jsonl`         | **the results**: one record per completed game            |
| `failures.jsonl`      | void games                                                |
| `logs/<game>.log`     | the last messages of engines in games that failed         |
| `report.md`, `summary.json`, `summary.csv`, `games.csv`, `games.pgn` | derived; `report` regenerates them |

A game counts once its line is on disk (`fsync`). Each line ends with a SHA-256
checksum of itself. After a crash there can only be an incomplete last line, which
is removed when resuming. Any other damage is an error that names the line, never
silently repaired.

On opening, every record is checked: its checksum, that it is in the schedule and
not there twice, and that the players, opening, seeds, and engine fingerprints
agree. When a record is stored, the game is replayed from the initial position
under the rules of the core, and its result must follow.

`resume` refuses to continue if the configuration, the schedule, the opening
suite, an engine's executable, its options, or a fingerprint file has changed.
For native agents the executable is the arena itself, so after rebuilding it with
any change an experiment must be started anew. The number of workers may change.
If an executable is replaced while an experiment runs, games that would need the
new one are void.

A lock prevents two processes from writing to one directory. Existing results are
never overwritten.

On SIGINT or SIGTERM, games in progress are abandoned, engines are ended, and
reports are written. Abandoned games are played from the start when resuming.

Files contain no user name, host name, or environment variables. Paths in
`config.toml` are relative to the result directory. They can still reveal
directory names if an engine is stored elsewhere, and logs contain whatever an
engine prints.

**Game records** contain the schedule's data for the game, the fingerprints, the
initial FEN, opening moves, moves in UCI notation, result, reason, claim or
failure, time per decision, and totals per side. `recording.analysis` chooses what
else is stored per decision: everything except principal variations (`compact`,
the default), everything (`full`), or nothing (`off`). Evaluations are from the point of view of the side to move.

**PGN** follows the export format, with the reason and budget in additional tags.
The players' tags contain only names.

## Statistics

**Raw results and inference.** Reports keep two things apart:

| | Games | Shown as |
|---|---|---|
| Raw results | all completed games as they ended, whatever the policies | *Games*, *Participants*, and *Raw results* of each pairing; `tally`, `as_white`, `as_black` in `summary.json` |
| Paired inference | only opening pairs in which both games were completed and count | *Paired inference* of each pairing; `inference_tally`, `complete_pairs`, `pentanomial`, `estimate`, and `sprt` |

Pairs that were begun but left out are counted as `incomplete_pairs`. They have no
influence at all on the pentanomial counts, the estimated score and Elo, the
bootstrap interval, or the SPRT, which passes over them. In between is the score per
participant: it averages all games that count, including those whose partner does
not, and is descriptive only. If openings are not paired, each game that counts
enters the inference on its own.

**Score and Elo.** For a score `p` per game, the *relative* Elo difference is
`400 log₁₀(p / (1 − p))`. It describes these two engines under these conditions.
It is not a rating. A score of 0 or 1 is reported as an infinite difference.

**Pentanomial counts.** For paired openings the independent observation is the
pair, with 0, ½, 1, 1½, or 2 points. The two games of a pair are correlated,
since an opening that favors White contributes one win to each side. Counting
games as independent would misstate the uncertainty.

**Confidence intervals** are 95% percentile bootstrap intervals that resample
opening pairs. If a pairing uses an opening more than once, all its games form one
cluster. The seed is derived from the experiment, so a report can be regenerated
exactly. No interval is given for fewer than 10 clusters, or if all have the same
score, which leaves the variance unknown. The method assumes that openings are a
sample of those of interest. Coverage is approximate for few clusters and for
scores near 0 or 1.

Multiple pairings mean multiple comparisons. The intervals are not adjusted for
this.

**Sequential test.** `[sprt]` enables a generalized sequential probability ratio
test on pentanomial counts, the method of
[Fishtest](https://github.com/official-stockfish/fishtest). H0 and H1 state
logistic Elo differences `elo0 < elo1` of the first engine. The module
documentation of `sprt` gives the formulas and references. The unit tests compare
the ratio with values computed by Fishtest's own code and measure both error
rates by simulation.

Pairs are evaluated in the order of the schedule, whatever order they finish in.
Otherwise short games would count first, and the decision would depend on the
number of workers. Pairs that finish after the decision are kept as games but do
not affect it.

After a sequential test, the ordinary score, Elo, and interval are biased away
from zero, because the test stops when the result is extreme. Report the decision
and not the estimate. Do not start a test on results already seen, and do not
extend a finished fixed-size experiment until it looks significant.

## Reproducibility

| Budget           | Native agents and deterministic UCI engines           |
|------------------|-------------------------------------------------------|
| depth, nodes     | identical games, evaluations, and node counts          |
| movetime, clock  | same schedule and openings; the games differ           |

The guarantee holds for the same executable on any number of workers, and has
been verified for repeated runs. It is expected but not verified across platforms:
the engine uses integer arithmetic only. UCI engines must be deterministic
themselves, which usually means one thread. Statistics use floating-point
functions whose last digits may differ between platforms.

The revision in the manifest is the one the arena was built from. If the working
tree had uncommitted changes, this is recorded, and only the checksum of the
executable identifies the code.

## Tests

| Subject                     | Where                                                 |
|-----------------------------|-------------------------------------------------------|
| scheduling, statistics, SPRT, configuration | unit tests; the SPRT against Fishtest's values |
| endings, claims, forfeits   | `tests/controller.rs`, with scripted agents            |
| misbehaving engines, cleanup | `tests/uci.rs`, with `tests/support/mock_engine.rs`  |
| raw results, excluded games, and pairs | `tests/statistics.rs`          |
| workers, isolation, native ↔ UCI equivalence | `tests/runner.rs`                    |
| recovery, corruption, modified files | `tests/persistence.rs`                       |
| notation and PGN            | `tests/pgn.rs`, against `shakmaty` and `pgn-reader`    |
| commands, signals, SIGKILL  | `tests/cli.rs`                                         |

The binary `arena-mock-engine` exists only for these tests.

## Limitations

- Dead positions are recognized by material only, and an engine must otherwise
  play on until another rule ends the game.
- No pondering, Chess960, or endgame tablebases.
- UCI engines cannot resign or offer draws. The arena has no substitute.
- One machine only. Unix only: process groups and signals are used.
- The number of threads of a UCI engine is known only if its `Threads` option is
  set. Actual CPU use is not measured.
- The margin hides overruns of up to 50 ms per move under a fixed time per move.
  Compare the measured times in the report.
- The default suite has 64 openings. Without repeating openings this bounds a
  match at 128 games, which only resolves differences of many Elo.
- The bootstrap needs at least 10 pairs and is approximate for small samples.
