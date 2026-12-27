"""Independent replay memories for some agents that play each other."""

import itertools
import math
import weakref
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rinchess_rl import _native
from rinchess_rl.env import END_REASONS
from rinchess_rl.learning.transitions import ChessTransitions
from rinchess_rl.replay import tiers
from rinchess_rl.replay.episodes import (
    TRAINING,
    Episode,
    EpisodeError,
    rebuild,
    verify,
    verify_lineage,
)
from rinchess_rl.replay.identity import (
    SCHEMA_VERSION,
    GameId,
    GameRules,
    Pair,
    Source,
    TransitionId,
    canonical_pair,
    stream,
)
from rinchess_rl.replay.state import (
    Membership,
    MemoryState,
    Origin,
    check_state,
    verify_games,
)
from rinchess_rl.replay.tiers import Tier
from rinchess_rl.strict import StateError


class StaleHandleError(RuntimeError):
    """A view or a draw was released, or belongs to another memory."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ReplayConfig:
    """What each agent retains, and how it samples. The defaults are those of the pilot."""

    recent_capacity: int = 200_000
    """The number of the latest transitions."""
    historical_capacity: int = 50_000
    """The size of the uniform sample of everything that is not recent any more. 0 for none."""
    recent_probability: float = 0.8
    """How likely a draw is from the recent tier, if both have rows."""
    alpha: float = 1.0
    """From 0, where all games of a tier are equally likely, to 1, where all rows are."""

    def __post_init__(self) -> None:
        """Reject what is out of range."""
        if self.recent_capacity < 1:
            raise ValueError(f"recent_capacity must be positive, not {self.recent_capacity}")
        if self.historical_capacity < 0:
            raise ValueError(
                f"historical_capacity must not be negative, not {self.historical_capacity}"
            )
        for name in ("recent_probability", "alpha"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0 <= value <= 1):
                raise ValueError(f"{name} must be from 0 to 1, not {value!r}")


@dataclass(slots=True)
class _Sampler:
    """How one agent draws. Commits do not touch it, and draws touch nothing else."""

    random: _native.Rng
    drawn: Counter[tuple[bool, Source]] = field(default_factory=Counter)
    """Draws by tier, true for the recent one, and by the realized source of the start."""


@dataclass(frozen=True, slots=True)
class Streams:
    """Copies of the random numbers of an agent. Using them changes nothing."""

    reservoir: _native.Rng
    draws: _native.Rng


@dataclass(frozen=True, slots=True, eq=False)
class _Committed:
    """Everything that a commit changes, so that it changes at once."""

    generation: int | None
    serial: int
    members: Mapping[str, Membership]


@dataclass(frozen=True, slots=True)
class CommitReport:
    """What a commit added."""

    generation: int
    games: int
    plies: int
    """Physical transitions."""
    insertions: int
    """Logical transitions of all agents, always twice as many."""
    endings: Mapping[str, int]
    """Games by the names in ``END_REASONS``. ``max-plies`` is a cutoff and no draw."""


@dataclass(frozen=True, slots=True)
class AgentStats:
    """Counts of one agent. All but the occupancy only grow."""

    insertions: int
    inserted: Mapping[Source, int]
    recent: int
    historical: int
    recent_episodes: int
    historical_episodes: int
    evictions: int
    replacements: int
    discards: int
    drawn_recent: int
    drawn_historical: int
    drawn: Mapping[Source, int]


@dataclass(frozen=True, slots=True)
class MemoryStats:
    """Counts of all agents, and the memory of all games that somebody needs.

    Bytes are those of packed moves and arrays, without the objects around them. A game or a
    prefix that several agents or games share counts once.
    """

    agents: Mapping[str, AgentStats]
    live_episodes: int
    """Games in any tier, view, or draw."""
    payload_bytes: int
    """Moves before the start and actions."""
    prefix_bytes: int
    """The first of these parts."""
    sparse_episodes: int
    """Games without a row in any recent tier."""
    sparse_bytes: int
    """Their payload: complete games that are kept for a few rows."""
    index_bytes: int
    """The arrays of all tiers."""


class Handle:
    """Keeps games alive until it is released."""

    def __init__(self) -> None:
        self._games: tuple[Episode, ...] | None = ()

    def _held(self) -> tuple[Episode, ...]:
        if self._games is None:
            raise StaleHandleError("this was already released")
        return self._games

    def release(self) -> None:
        """Stop keeping anything. Every later use is an error, except for another release."""
        self._games = None


class ParentView(Handle):
    """The games that starts of one generation can be derived from.

    These are the games of which both players still had every played ply in their recent
    tiers when the view was made. Derived starts, and starts that were meant to be derived,
    are not among them.
    """

    def __init__(
        self,
        generation: int,
        pools: Mapping[Pair, tuple[Episode, ...]],
        origin: tuple[str, int, GameRules] | None = None,
    ) -> None:
        super().__init__()
        self.origin = origin
        """The run, the seed, and the rules of the memory. None if the view was made by hand."""
        self._games = tuple(itertools.chain.from_iterable(pools.values()))
        self._pools = pools
        self.generation = generation

    def parents(self, pair: Pair) -> tuple[Episode, ...]:
        """Return the games of exactly this pair, in the order of their identities."""
        self._held()
        if pair not in self._pools:
            raise ValueError(f"{pair} is no pair of this memory")
        return self._pools[pair]

    def release(self) -> None:
        """Stop keeping the games."""
        super().release()
        self._pools = {}


class Draws(Handle):
    """Rows that were drawn, in order. They stay valid whatever is committed later."""

    def __init__(
        self,
        owner: "ReplayMemory",
        agent: str,
        rows: Sequence[tuple[Episode, int]],
        is_recent: NDArray[np.bool_],
    ) -> None:
        super().__init__()
        self._games = tuple(episode for episode, _ in rows)
        self._plies = tuple(ply for _, ply in rows)
        self.owner = weakref.ref(owner)
        self.agent = agent
        self.is_recent = is_recent
        """``[B]``: whether each row came from the recent tier."""

    def __len__(self) -> int:
        return len(self._plies)

    @property
    def rows(self) -> tuple[tuple[Episode, int], ...]:
        """The game and the ply of each row."""
        return tuple(zip(self._held(), self._plies, strict=True))

    @property
    def ids(self) -> tuple[TransitionId, ...]:
        """The identity of each row."""
        return tuple(TransitionId(episode.id, ply) for episode, ply in self.rows)


class ReplayMemory:
    """Recent and historical transitions for each agent of a run.

    A generation is ``freeze``, planning, playing, and ``commit``. In between, ``draw`` and
    ``materialize`` provide batches. Agents share the immutable games, but what they retain
    and what they draw is independent. Use a memory from one thread at a time.
    """

    def __init__(
        self,
        run: str,
        agents: Sequence[str],
        rules: GameRules,
        *,
        seed: int,
        config: ReplayConfig | None = None,
        workers: int | None = None,
    ) -> None:
        """Create empty memories. ``workers`` limits threads and never influences results."""
        if len(agents) < 2 or len(set(agents)) != len(agents) or "" in agents:
            raise ValueError(f"a run needs at least two agents with different names: {agents}")
        self.run = run
        self.agents = tuple(sorted(agents))
        self.rules = rules
        self.seed = seed
        self._config = config or ReplayConfig()
        self.workers = workers
        members = {
            agent: Membership(Tier.empty(), Tier.empty(), stream(seed, "reservoir", agent).state)
            for agent in self.agents
        }
        self._committed = _Committed(None, 0, members)
        self._samplers = {agent: _Sampler(stream(seed, "draws", agent)) for agent in self.agents}
        self._handles: weakref.WeakSet[Handle] = weakref.WeakSet()

    @property
    def config(self) -> ReplayConfig:
        """What is retained, and how it is sampled. It cannot change during a run."""
        return self._config

    @property
    def generation(self) -> int | None:
        """The last generation that was committed."""
        return self._committed.generation

    @property
    def pairs(self) -> tuple[Pair, ...]:
        """All pairs of agents, in order."""
        return tuple(itertools.combinations(self.agents, 2))

    def tiers(self, agent: str) -> Membership:
        """Return what an agent retains now. The result never changes."""
        if agent not in self._committed.members:
            raise ValueError(f"there is no agent {agent!r}")
        return self._committed.members[agent]

    def streams(self, agent: str) -> Streams:
        """Return copies of the random numbers that an agent will use next."""
        return Streams(
            reservoir=_native.Rng.from_state(self.tiers(agent).reservoir),
            draws=_native.Rng.from_state(self._samplers[agent].random.state),
        )

    def freeze(self, generation: int) -> ParentView:
        """Return the possible parents of the starts of a new generation."""
        self._require_new(generation)
        pools = {pair: self._parents(pair) for pair in self.pairs}
        view = ParentView(generation, pools, origin=(self.run, self.seed, self.rules))
        self._handles.add(view)
        return view

    def _parents(self, pair: Pair) -> tuple[Episode, ...]:
        complete = [
            {
                serial: episode
                for (serial, episode), count in zip(
                    tier.games.items(), tier.counts.tolist(), strict=True
                )
                if count == episode.plies
            }
            for tier in (self._committed.members[agent].recent for agent in pair)
        ]
        # Serial numbers ascend with the identities. Only games of this pair are in both.
        return tuple(
            episode
            for serial, episode in complete[0].items()
            if serial in complete[1] and not episode.start.requested.is_derived
        )

    def commit(self, generation: int, episodes: Sequence[Episode]) -> CommitReport:
        """Add all games of a generation, or none if anything is wrong with any of them.

        The order of the argument does not matter. Every game is replayed by the rules, and
        every derived start is derived again from its parent, which must still be a possible
        one. So nothing can be committed between ``freeze`` and the commit of its generation.

        A memory does not know what was planned. It accepts one game of a start without the
        one with exchanged colors, and whoever plays a generation has to compare the
        identities of all games with those of ``pair_games``.
        """
        ordered = self._validated(generation, episodes)
        old = self._committed
        numbered = list(enumerate(ordered, start=old.serial))
        members = {
            agent: self._extended(
                old.members[agent], [one for one in numbered if agent in one[1].start.pair]
            )
            for agent in self.agents
        }
        plies = sum(episode.plies for episode in ordered)
        insertions = sum(members[a].insertions - old.members[a].insertions for a in self.agents)
        if insertions != 2 * plies:
            raise RuntimeError(f"{insertions} insertions for {plies} plies")
        endings = Counter(END_REASONS[episode.end.reason] for episode in ordered)
        report = CommitReport(generation, len(ordered), plies, insertions, dict(endings))
        self._committed = _Committed(generation, old.serial + len(ordered), members)
        return report

    def _extended(self, old: Membership, games: Sequence[tuple[int, Episode]]) -> Membership:
        if not games:
            return old
        recent, evicted = old.recent.appended(games, self.config.recent_capacity)
        random = _native.Rng.from_state(old.reservoir)
        capacity = self.config.historical_capacity
        offered = tiers.offer(old.historical, evicted, old.evictions, capacity, random)
        inserted = Counter(old.inserted)
        for _, episode in games:
            inserted[episode.start.realized] += episode.plies
        return replace(
            old,
            recent=recent,
            historical=offered.tier,
            reservoir=random.state,
            evictions=offered.seen,
            insertions=old.insertions + sum(episode.plies for _, episode in games),
            replacements=old.replacements + offered.replaced,
            discards=old.discards + offered.discarded,
            inserted=dict(inserted),
        )

    def _require_new(self, generation: int) -> None:
        last = self._committed.generation
        if generation < 0 or (last is not None and generation <= last):
            raise EpisodeError(f"generation {generation} does not come after {last}")

    def _validated(self, generation: int, episodes: Sequence[Episode]) -> list[Episode]:
        self._require_new(generation)
        if not episodes:
            raise EpisodeError("there are no games to commit")
        found: dict[GameId, Episode] = {}
        for episode in episodes:
            name, start = episode.id, episode.start
            if name in found:
                raise EpisodeError(f"{name} occurs twice")
            if (start.run, start.seed) != (self.run, self.seed):
                raise EpisodeError(f"{name} belongs to another run or seed")
            if start.generation != generation:
                raise EpisodeError(f"{name} is not from generation {generation}")
            if canonical_pair(*start.pair) != start.pair or not set(start.pair) <= set(self.agents):
                raise EpisodeError(f"{name} was not played by two agents of this memory")
            if start.rules != self.rules:
                raise EpisodeError(f"{name} was played by other rules")
            if start.purpose != TRAINING:
                raise EpisodeError(f"{name} is for {start.purpose} and not for training")
            if start.schema != SCHEMA_VERSION:
                raise EpisodeError(f"{name} has the unknown schema {start.schema}")
            other = found.get(replace(name, leg=1 - name.leg))
            if other is not None and other.start != start:
                raise EpisodeError(f"both legs of {name} need the same start")
            found[name] = episode
        verify(episodes, self.workers)
        self._verify_lineages(episodes)
        return [found[name] for name in sorted(found)]

    def _verify_lineages(self, episodes: Sequence[Episode]) -> None:
        """Derive all derived starts again from the games that this memory has.

        Nothing was committed since these starts were planned, so the possible parents are
        still those of the view.
        """
        starts = {(e.start.pair, e.start.ordinal): e.start for e in episodes}
        pools: dict[Pair, dict[GameId, Episode]] = {}
        for (pair, ordinal), start in starts.items():
            if start.lineage is None:
                continue
            if pair not in pools:
                pools[pair] = {parent.id: parent for parent in self._parents(pair)}
            name = f"start {ordinal} of {pair[0]}+{pair[1]}"
            parent = pools[pair].get(start.lineage.parent)
            if parent is None:
                raise EpisodeError(f"{name}: {start.lineage.parent} is no possible parent")
            try:
                verify_lineage(start, parent)
            except EpisodeError as error:
                raise EpisodeError(f"{name}: {error}") from None

    def draw(self, agent: str, batch_size: int) -> Draws:
        """Draw rows independently and with replacement."""
        members = self.tiers(agent)
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, not {batch_size!r}")
        if not len(members.recent):
            raise ValueError(f"the memory of {agent!r} is empty")
        # Rows are always recent first, so only the historical tier can be empty.
        has_both = len(members.historical) > 0
        sampler, config = self._samplers[agent], self.config
        rows = []
        is_recent = np.ones(batch_size, np.bool_)
        for index in range(batch_size):
            if has_both:
                is_recent[index] = sampler.random.unit() < config.recent_probability
            tier = members.recent if is_recent[index] else members.historical
            row = tier.choose(sampler.random, config.alpha)
            episode = tier.games[int(tier.serials[row])]
            rows.append((episode, int(tier.plies[row])))
            sampler.drawn[bool(is_recent[index]), episode.start.realized] += 1
        draws = Draws(self, agent, rows, is_recent)
        self._handles.add(draws)
        return draws

    def materialize(self, draws: Draws) -> ChessTransitions:
        """Return the rows of a draw as they were when they were played.

        Encode them for an agent with ``ChessTransitions.encode``.
        """
        if draws.owner() is not self:
            raise StaleHandleError("this was drawn from another memory")
        return rebuild(draws.rows, self.workers)

    def stats(self) -> MemoryStats:
        """Count everything. Uses no random numbers and changes nothing."""
        members = self._committed.members
        recent = {id(e): e for m in members.values() for e in m.recent.games.values()}
        live = dict(recent)
        for member in members.values():
            live.update((id(episode), episode) for episode in member.historical.games.values())
        sparse = [episode for key, episode in live.items() if key not in recent]
        for handle in self._handles:
            live.update((id(episode), episode) for episode in handle._games or ())
        prefix = _prefix_bytes(live.values())
        return MemoryStats(
            agents={agent: self._agent_stats(agent) for agent in self.agents},
            live_episodes=len(live),
            payload_bytes=prefix + sum(len(episode.actions) for episode in live.values()),
            prefix_bytes=prefix,
            sparse_episodes=len(sparse),
            sparse_bytes=_prefix_bytes(sparse) + sum(len(one.actions) for one in sparse),
            index_bytes=sum(m.recent.nbytes() + m.historical.nbytes() for m in members.values()),
        )

    def _agent_stats(self, agent: str) -> AgentStats:
        members, drawn = self._committed.members[agent], self._samplers[agent].drawn
        by_tier: Counter[bool] = Counter()
        by_source: Counter[Source] = Counter()
        for (is_recent, source), count in drawn.items():
            by_tier[is_recent] += count
            by_source[source] += count
        return AgentStats(
            insertions=members.insertions,
            inserted=dict(members.inserted),
            recent=len(members.recent),
            historical=len(members.historical),
            recent_episodes=len(members.recent.games),
            historical_episodes=len(members.historical.games),
            evictions=members.evictions,
            replacements=members.replacements,
            discards=members.discards,
            drawn_recent=by_tier[True],
            drawn_historical=by_tier[False],
            drawn=dict(by_source),
        )

    def state(self) -> dict[str, Any]:
        """Return all counters and states of random numbers as plain data.

        ``Population`` compares it to notice other uses of the memory. It lacks the rows, the
        games, and the counts by source, so nothing can go on from it: see ``capture``.
        """
        return {
            "generation": self._committed.generation,
            "serial": self._committed.serial,
            "agents": {
                agent: {
                    "reservoir": members.reservoir,
                    "draws": self._samplers[agent].random.state,
                    "insertions": members.insertions,
                    "evictions": members.evictions,
                    "replacements": members.replacements,
                    "discards": members.discards,
                }
                for agent, members in self._committed.members.items()
            },
        }

    @property
    def origin(self) -> Origin:
        """What a state has to agree with."""
        return Origin(self.run, self.agents, self.rules, self.seed, self.config)

    def capture(self) -> MemoryState:
        """Return everything that later commits, views, and draws depend on.

        Raises ``StateError`` if a view or a draw was not released: whoever holds it has not
        finished, and it is no part of the state.
        """
        if open_ := sum(handle._games is not None for handle in self._handles):
            raise StateError(f"{open_} views or draws were not released")
        return MemoryState(
            generation=self._committed.generation,
            serial=self._committed.serial,
            members=dict(self._committed.members),
            draws={agent: one.random.state for agent, one in self._samplers.items()},
            drawn={agent: dict(one.drawn) for agent, one in self._samplers.items()},
        )

    def restore(self, state: MemoryState, *, has_verified_games: bool = False) -> None:
        """Continue from the result of ``capture``. Only a new memory can do that.

        Nothing is committed or drawn again. All games are played again by the rules, unless the
        caller has just done that. Raises ``StateError``, and then nothing has changed.
        """
        is_new = self._committed.generation is None and not any(
            one.drawn for one in self._samplers.values()
        )
        if not is_new or any(handle._games is not None for handle in self._handles):
            raise StateError("only a new memory can be restored")
        check_state(state, self.origin)
        if not has_verified_games:
            verify_games(state, self.workers)
        samplers = {
            agent: _Sampler(_native.Rng.from_state(state.draws[agent]), Counter(state.drawn[agent]))
            for agent in self.agents
        }
        members = {agent: state.members[agent] for agent in self.agents}
        self._samplers = samplers
        self._committed = _Committed(state.generation, state.serial, members)


def _prefix_bytes(episodes: Any) -> int:
    """Return the memory of the moves before the start. Both legs share theirs."""
    prefixes = {id(episode.start.moves): episode.start.moves for episode in episodes}
    return sum(map(len, prefixes.values()))
