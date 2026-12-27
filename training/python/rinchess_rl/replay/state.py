"""What a replay memory consists of, and what must be true of it at any boundary.

Tiers are immutable, so a state can share them with the memory that it was captured from. The
checks here use what the rules of the memory imply and need no history: a queue has no gaps, a
reservoir has the size that its evictions allow, and a stream of random numbers has advanced
exactly as often as something was drawn from it. So they also find changes that were made
together with a new checksum.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from rinchess_rl.replay.episodes import (
    TRAINING,
    Episode,
    EpisodeError,
    PlannedStart,
    verify,
    verify_lineage,
)
from rinchess_rl.replay.identity import SCHEMA_VERSION, GameId, GameRules, Source, advances, stream
from rinchess_rl.replay.tiers import Tier
from rinchess_rl.strict import StateError

if TYPE_CHECKING:
    from rinchess_rl.replay.memory import ReplayConfig

_REJECTIONS = 16
"""How many more numbers than draws a stream may have used. ``Rng.below`` rejects a number with a
probability below 2 ** -40 for every bound that occurs here."""


@dataclass(frozen=True, slots=True, eq=False)
class Membership:
    """What one agent retains at some moment."""

    recent: Tier
    historical: Tier
    reservoir: int
    """The state of the random numbers that decide what becomes history."""
    evictions: int = 0
    """The number of rows that ever left the recent tier."""
    insertions: int = 0
    replacements: int = 0
    discards: int = 0
    inserted: Mapping[Source, int] = field(default_factory=dict)
    """Insertions by the realized source of the start."""


@dataclass(frozen=True, slots=True, eq=False)
class MemoryState:
    """Everything that a replay memory needs to go on. It never changes."""

    generation: int | None
    serial: int
    """The number that the next game gets. The last games may not be retained any more."""
    members: Mapping[str, Membership]
    draws: Mapping[str, int]
    """The state of the random numbers of each agent's batches."""
    drawn: Mapping[str, Mapping[tuple[bool, Source], int]]
    """Draws by tier, true for the recent one, and by the realized source of the start."""

    def games(self) -> dict[int, Episode]:
        """Return every retained game once, by its serial number, in ascending order.

        Raises ``StateError`` if a number means two games.
        """
        found: dict[int, Episode] = {}
        for member in self.members.values():
            for tier in (member.recent, member.historical):
                for serial, episode in tier.games.items():
                    if found.setdefault(serial, episode) is not episode:
                        raise StateError(f"two games have the serial number {serial}")
        return dict(sorted(found.items()))


@dataclass(frozen=True, slots=True)
class Origin:
    """Which memory a state belongs to."""

    run: str
    agents: tuple[str, ...]
    rules: GameRules
    seed: int
    config: "ReplayConfig"


def check_state(state: MemoryState, origin: Origin) -> None:
    """Raise ``StateError`` if a state is impossible for a memory. Plays no games."""
    if not state.members.keys() == state.draws.keys() == state.drawn.keys() == set(origin.agents):
        raise StateError(f"the state is not that of the agents {origin.agents}")
    if type(state.serial) is not int or (state.generation is None) != (state.serial == 0):
        raise StateError(f"{state.serial} games cannot belong to generation {state.generation}")
    if state.serial < 0 or (state.generation or 0) < 0:
        raise StateError("generations and serial numbers are counted from 0")
    games = state.games()
    _check_games(games, state, origin)
    for agent in origin.agents:
        try:
            _check_member(state.members[agent], agent, games, origin)
            _check_draws(state, agent, origin)
        except StateError as error:
            raise StateError(f"the memory of {agent}: {error}") from None


def _check_games(games: Mapping[int, Episode], state: MemoryState, origin: Origin) -> None:
    starts: dict[tuple[int, tuple[str, str], int], PlannedStart] = {}
    last: tuple[int, GameId] | None = None
    for serial, episode in games.items():
        name, start = episode.id, episode.start
        if not 0 <= serial < state.serial:
            raise StateError(f"{name} has the serial number {serial} of {state.serial}")
        if (start.run, start.seed, start.rules) != (origin.run, origin.seed, origin.rules):
            raise StateError(f"{name} belongs to another run, seed, or rules")
        if (start.purpose, start.schema) != (TRAINING, SCHEMA_VERSION):
            raise StateError(f"{name} has another purpose or schema")
        if not set(start.pair) <= set(origin.agents):
            raise StateError(f"{name} was not played by agents of this memory")
        if state.generation is None or start.generation > state.generation:
            raise StateError(f"{name} is later than generation {state.generation}")
        if last is not None and last[1] >= name:
            raise StateError(f"{name} does not come after {last[1]}, but its serial number does")
        if starts.setdefault((start.generation, start.pair, start.ordinal), start) != start:
            raise StateError(f"both legs of {name} need the same start")
        last = serial, name


def _check_member(
    member: Membership, agent: str, games: Mapping[int, Episode], origin: Origin
) -> None:
    recent, historical, config = member.recent, member.historical, origin.config
    counts = {
        "insertions": member.insertions,
        "evictions": member.evictions,
        "replacements": member.replacements,
        "discards": member.discards,
        **{f"insertions from {source.value}": n for source, n in member.inserted.items()},
    }
    if wrong := [name for name, n in counts.items() if type(n) is not int or n < 0]:
        raise StateError(f"impossible counts: {wrong}")
    expected = min(member.insertions, config.recent_capacity)
    if len(recent) != expected:
        raise StateError(f"{len(recent)} recent rows after {member.insertions} insertions")
    if member.evictions != member.insertions - len(recent):
        raise StateError(f"{member.evictions} evictions after {member.insertions} insertions")
    if len(historical) != min(member.evictions, config.historical_capacity):
        raise StateError(f"{len(historical)} historical rows after {member.evictions} evictions")
    if member.evictions != member.replacements + member.discards + len(historical):
        raise StateError("evictions, replacements, and discards do not add up")
    if not config.historical_capacity and member.replacements:
        raise StateError("there are replacements without a historical tier")
    if sum(member.inserted.values()) != member.insertions:
        raise StateError("the insertions by source do not add up")
    for tier in (recent, historical):
        _check_rows(tier, agent)
    _check_queue(recent, agent, games)
    _check_history(historical, recent)
    present = np.zeros(len(Source), np.int64)
    sources = list(Source)
    for episode, count in zip(recent.games.values(), recent.counts.tolist(), strict=True):
        present[sources.index(episode.start.realized)] += count
    for source, count in zip(sources, present.tolist(), strict=True):
        if count > member.inserted.get(source, 0):
            raise StateError(f"more rows from {source.value} than were inserted")
    # The first rows fill the reservoir, and each later one draws its place.
    choices = max(0, member.evictions - config.historical_capacity)
    choices = choices if config.historical_capacity else 0
    first = stream(origin.seed, "reservoir", agent).state
    used = advances(first, member.reservoir)
    if not choices <= used <= choices + _REJECTIONS * bool(choices):
        raise StateError(f"the random numbers of the reservoir do not fit {choices} choices")


def _check_rows(tier: Tier, agent: str) -> None:
    if tier.serials.dtype != np.int64 or tier.plies.dtype != np.uint16:
        raise StateError("the rows have another type")
    if tier.serials.shape != tier.plies.shape or tier.serials.ndim != 1:
        raise StateError("the rows have another shape")
    if any(agent not in episode.start.pair for episode in tier.games.values()):
        raise StateError("there is a row of a game that this agent did not play")
    if not len(tier):
        return
    serials = np.fromiter(tier.games, np.int64, len(tier.games))
    lengths = np.fromiter((one.plies for one in tier.games.values()), np.int64, len(serials))
    if (tier.plies >= lengths[np.searchsorted(serials, tier.serials)]).any():
        raise StateError("there is a row after the end of its game")


def _check_queue(recent: Tier, agent: str, games: Mapping[int, Episode]) -> None:
    """Require the last plies of the first game, and all plies of all later games of the agent."""
    if not len(recent):
        return
    first = int(recent.serials[0])
    played = [
        (serial, episode.plies)
        for serial, episode in games.items()
        if serial >= first and agent in episode.start.pair
    ]
    lengths = [plies for _, plies in played]
    serials = np.repeat(np.array([serial for serial, _ in played], np.int64), lengths)
    plies = np.concatenate([np.arange(length, dtype=np.uint16) for length in lengths])
    count = len(recent)
    if len(serials) < count or not (
        np.array_equal(serials[-count:], recent.serials)
        and np.array_equal(plies[-count:], recent.plies)
    ):
        raise StateError("the recent rows are no queue: some are missing, doubled, or moved")


def _check_history(historical: Tier, recent: Tier) -> None:
    if not len(historical):
        return
    keys = (historical.serials << 16) | historical.plies
    if len(np.unique(keys)) != len(keys):
        raise StateError("a historical row occurs twice")
    if int(keys.max()) >= (int(recent.serials[0]) << 16 | int(recent.plies[0])):
        raise StateError("a historical row was never evicted from the recent tier")


def _check_draws(state: MemoryState, agent: str, origin: Origin) -> None:
    member, drawn = state.members[agent], state.drawn[agent]
    if any(type(count) is not int or count < 0 for count in drawn.values()):
        raise StateError("impossible counts of draws")
    if unknown := {source for (_, source), count in drawn.items() if count} - {
        source for source, count in member.inserted.items() if count
    }:
        raise StateError(f"draws from sources without insertions: {sorted(unknown)}")
    total = sum(drawn.values())
    historical = sum(count for (is_recent, _), count in drawn.items() if not is_recent)
    if historical and not len(member.historical):
        raise StateError("there are draws from an empty historical tier")
    each = 1 if origin.config.alpha == 1 else 2
    low = total * each + historical
    # Before anything was evicted, no number was needed to choose a tier.
    high = total * (each + bool(len(member.historical))) + _REJECTIONS * bool(total)
    used = advances(stream(origin.seed, "draws", agent).state, state.draws[agent])
    if not low <= used <= high:
        raise StateError(f"the random numbers of the batches do not fit {total} draws")


def renamed(state: MemoryState, run: str) -> MemoryState:
    """Return an independent state in which all games belong to another run.

    Only the field ``run`` of starts and of their parents changes, also of parents that are not
    retained. Games keep their serial numbers and all of their bytes, tiers their order, and
    streams their states, because no key of a stream contains the run. So a game of the old run
    and the renamed one have the same name apart from the run.
    """
    starts: dict[PlannedStart, PlannedStart] = {}

    def start_of(old: PlannedStart) -> PlannedStart:
        if old not in starts:
            lineage = old.lineage
            if lineage is not None:
                lineage = replace(lineage, parent=replace(lineage.parent, run=run))
            starts[old] = replace(old, run=run, lineage=lineage)
        return starts[old]

    games = {
        serial: replace(episode, start=start_of(episode.start))
        for serial, episode in state.games().items()
    }

    def tier_of(old: Tier) -> Tier:
        return Tier(old.serials.copy(), old.plies.copy(), games)

    members = {
        agent: replace(member, recent=tier_of(member.recent), historical=tier_of(member.historical))
        for agent, member in state.members.items()
    }
    return replace(state, members=members)


def verify_games(state: MemoryState, workers: int | None = None) -> None:
    """Play all retained games again, and derive starts again whose parents are retained.

    Whether a parent may still be one is not asked, because it can have lost rows since. Raises
    ``StateError``.
    """
    games = list(state.games().values())
    try:
        verify(games, workers)
        _verify_lineages(games)
    except EpisodeError as error:
        raise StateError(f"a retained game is wrong: {error}") from None


def _verify_lineages(games: Sequence[Episode]) -> None:
    parents = {episode.id: episode for episode in games}
    starts = [one.start for one in games]
    for start, _ in itertools.groupby(starts):  # Both legs of a start are neighbors.
        parent = None if start.lineage is None else parents.get(start.lineage.parent)
        if parent is None:
            continue
        if parent.start.requested.is_derived:
            raise EpisodeError(f"{parent.id} was derived itself and is no possible parent")
        verify_lineage(start, parent)
