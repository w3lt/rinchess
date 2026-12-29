"""Copies of a run on storage that promises little, such as a mounted Google Drive.

    receipts/r<sequence>-<random>.json   what a backup consists of, written last
    packs/p<sequence>-<random>.log.tgz   new commits, events, exports, and reports. Kept forever
    packs/p<sequence>-<random>.state.tar one snapshot. Removed when no receipt needs it
    lease.json                           who writes, see ``lease``

A run needs a local filesystem, because its locks and its renames do. This is another place that is
only written between two generations and only read to go on elsewhere. Nothing here relies on a
lock, on renaming, or on the order in which files arrive:

- **Nothing is overwritten.** Every attempt uses new names, so a copy that was interrupted cannot
  damage an earlier one.
- **A backup exists when its receipt does.** The receipt has a checksum of itself and those of all
  packs. A pack that did not arrive completely, or not at all, is noticed whatever the file system
  claims, and then the backup before it is used.
- **A backup is incremental.** Everything in the directory of a run is immutable, so a pack
  contains what no earlier one has. Every receipt names all packs that it needs.

What was written is read back at once. That finds a full or a broken storage, but Google Drive can
answer from its cache on the same machine before anything was uploaded. So only ``restore`` on
another machine shows what really arrived. If one pack never did, all later backups lack it, and
the session that made them cannot know. So the last backup that was restored is **proven**, and it
stays, whatever comes after it, until a later one was restored.
"""

import gzip
import hashlib
import io
import os
import re
import secrets
import shutil
import tarfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Self

from rinchess_rl.checkpoint.bundle import check_bundle
from rinchess_rl.checkpoint.evaluations import REPORTS
from rinchess_rl.checkpoint.files import names_in, read_file, sync_directory, write_new
from rinchess_rl.checkpoint.records import Commit, Reference, head_bytes
from rinchess_rl.checkpoint.store import HEAD, IDENTITY, RunStore, read_history
from rinchess_rl.strict import StateError, dumps, items, loads, record, table, versions

FORMAT, VERSION = "rinchess-run-backup", 1
KEEP = 3
"""How many of the latest backups can be restored. Damage of one never leaves nothing."""
RECEIPTS, PACKS = "receipts", "packs"
RECEIPT_LIMIT = 16 << 20
CHUNK = 4 << 20

_RECEIPT = re.compile(r"r\d{8}-[0-9a-f]{12}")
_PACK = re.compile(r"p(\d{8})-[0-9a-f]{12}\.(log\.tgz|state\.tar)")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,199}")
_PLACES = ("commits", "events", "exports", "snapshots", REPORTS)


class BackupError(RuntimeError):
    """A backup was not made. All earlier ones are as before, and so is the run."""


class ForeignBackupError(BackupError):
    """Somebody else has continued the same run, so there would be two histories."""


@dataclass(frozen=True, slots=True)
class Pack:
    """A file with a part of a run."""

    name: str
    bytes: int
    sha256: str
    snapshot: str | None = None
    """The snapshot that is all of its content, or ``None`` for a pack that is kept forever."""

    def __post_init__(self) -> None:
        """Reject names that could be paths."""
        if not _PACK.fullmatch(self.name) or not _DIGEST.fullmatch(self.sha256) or self.bytes < 0:
            raise StateError(f"{self.name!r} is no pack"[:200])

    @property
    def sequence(self) -> int:
        """The number of the commit for whose backup this was written."""
        return int(self.name[1:9])


@dataclass(frozen=True, slots=True)
class Receipt:
    """A complete backup."""

    id: str
    run: str
    branch: str
    identity: str
    """The hash of ``run.json``."""
    head: Reference
    sequence: int
    completed: int
    packs: tuple[Pack, ...]
    """Everything that is needed, from the oldest one on."""
    exports: tuple[str, ...]
    """Those in the packs."""
    reports: Mapping[str, str]
    """The hash of the manifest of each report in the packs."""
    ancestors: tuple[str, ...]
    """The names of the commits that earlier backups of this history ended with."""
    superseded: tuple[str, ...]
    """Receipts that somebody has decided against, or that were damaged."""
    proven: str | None
    """The last receipt from which a run was restored. It is not removed."""
    created: str
    about: Mapping[str, Any] = field(default_factory=dict)
    """With what the run was made, for people."""

    def follows(self, other: "Receipt") -> bool:
        """Return whether this is the same history as another one, and at least as long."""
        return other.head.id == self.head.id or other.head.id in self.ancestors

    def to_bytes(self) -> bytes:
        """Return the content of the file, which says itself whether it is complete."""
        content = {
            "format": FORMAT,
            "version": VERSION,
            "id": self.id,
            "run": self.run,
            "branch": self.branch,
            "identity": self.identity,
            "head": self.head.to_record(),
            "sequence": self.sequence,
            "completed": self.completed,
            "packs": [
                {
                    "name": one.name,
                    "bytes": one.bytes,
                    "sha256": one.sha256,
                    "snapshot": one.snapshot,
                }
                for one in self.packs
            ],
            "exports": list(self.exports),
            "reports": dict(self.reports),
            "ancestors": list(self.ancestors),
            "superseded": list(self.superseded),
            "proven": self.proven,
            "created": self.created,
            "about": dict(self.about),
        }
        return dumps({"receipt": content, "sha256": _digest(dumps(content))})

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Read the result of ``to_bytes``. Raises ``StateError`` for anything else."""
        label = "a receipt"
        whole = record(loads(data, label), label, receipt=dict, sha256=str)
        if _digest(dumps(whole["receipt"])) != whole["sha256"]:
            raise StateError("the checksum of the receipt is wrong")
        found = record(
            whole["receipt"],
            label,
            **dict.fromkeys(("format", "id", "run", "branch", "identity", "created"), str),
            **dict.fromkeys(("version", "sequence", "completed"), int),
            **dict.fromkeys(("packs", "exports", "ancestors", "superseded"), list),
            **dict.fromkeys(("head", "reports", "about"), dict),
            proven=(str, type(None)),
        )
        versions(found, label, format=FORMAT, version=VERSION)
        packs = tuple(
            Pack(
                **record(one, "a pack", name=str, bytes=int, sha256=str, snapshot=(str, type(None)))
            )
            for one in items(found["packs"], label, dict)
        )
        names: dict[str, Any] = {name: tuple(items(found[name], label, str)) for name in _NAMES}
        plain: dict[str, Any] = {name: found[name] for name in _PLAIN}
        return cls(
            **plain,
            **names,
            head=Reference.from_record(found["head"]),
            packs=packs,
            reports=table(found["reports"], label, str),
            about=table(found["about"], label, (str, int, bool, float, type(None))),
        )


_PLAIN = ("id", "run", "branch", "identity", "sequence", "completed", "proven", "created")
_NAMES = ("exports", "ancestors", "superseded")


@dataclass(frozen=True, slots=True)
class Saved:
    """A backup that was written and read back."""

    receipt: Receipt
    bytes: int
    """What was written for it."""
    warnings: tuple[str, ...]
    """What could not be removed. That is tried again after the next one."""


@dataclass(frozen=True, slots=True)
class Restored:
    """What a directory was made from."""

    receipt: Receipt
    skipped: Mapping[str, str]
    """Newer or unreadable backups, with the reason why none of them was used."""


class Backups:
    """The backups of one run in a directory. Only one process may write at a time."""

    def __init__(self, directory: Path, *, step: Callable[[str], None] = lambda _: None) -> None:
        """Use a directory, which is made by the first backup."""
        self.directory = directory
        self._step = step
        """Called with a name after each step. Tests fail or end here."""
        self._base: Receipt | None = None
        """What the next backup adds to: verified, and a part of the history of the run."""
        self._superseded: set[str] = set()
        self._proven: str | None = None

    # Looking

    def scan(self) -> tuple[list[Receipt], dict[str, str]]:
        """Return all receipts from the newest one on, and what is wrong with unreadable ones.

        Nothing is said about their packs. The newest one has the longest history.
        """
        place = self.directory / RECEIPTS
        if not place.is_dir():
            return [], {}
        found, damaged = [], {}
        for file in sorted(names_in(place)):
            name = file.removesuffix(".json")
            if not _RECEIPT.fullmatch(name) or file == name:
                continue  # Such as what a file manager leaves.
            try:
                receipt = Receipt.from_bytes(read_file(place / file, RECEIPT_LIMIT))
                if receipt.id != name:
                    raise StateError(f"it contains {receipt.id}")
            except StateError as error:
                damaged[name] = str(error)
            else:
                found.append(receipt)
        # Two backups can end with the same commit if only a report was missing in the first one.
        found.sort(key=lambda one: (one.sequence, len(one.ancestors), one.id), reverse=True)
        return found, damaged

    def is_empty(self) -> bool:
        """Return whether there is no trace of any backup, also of a damaged one."""
        places = (self.directory / name for name in (RECEIPTS, PACKS))
        return not any(one.is_dir() and names_in(one) for one in places)

    def check(self, receipt: Receipt) -> str | None:
        """Read all packs of a backup, and return what is wrong, if anything is."""
        for pack in receipt.packs:
            try:
                _copy(self.directory / PACKS / pack.name, pack, None)
            except (OSError, StateError) as error:
                return f"{pack.name}: {error}"
        return None

    def size(self) -> int:
        """Return the bytes in all packs."""
        place = self.directory / PACKS
        return sum(one.stat().st_size for one in place.iterdir()) if place.is_dir() else 0

    # Going on

    def attach(self, store: RunStore) -> Mapping[str, str]:
        """Continue the backups of a run that is already here, and return what was not used.

        The newest backup must belong to the history of the run. It is read completely, because
        the next one will need its packs. Raises ``ForeignBackupError`` if a backup knows steps that
        this directory does not.
        """
        receipts, skipped = self.scan()
        known = {one.id for one in store.history}
        for receipt in receipts:
            if receipt.identity != store.digest:
                raise ForeignBackupError(f"{self.directory} has backups of another run")
        for receipt in receipts:
            problem = self.check(receipt)
            if problem is not None:
                skipped[receipt.id] = problem
                continue
            self._require_only(receipt, receipts, skipped)
            if receipt.head.id not in known:
                raise ForeignBackupError(
                    f"the backup {receipt.id} with C = {receipt.completed} is not a part of the "
                    f"history of {store.directory}, which has C = {store.head.completed}. Move "
                    "that directory away to restore the backup, or use another place for backups"
                )
            self._base, self._proven = receipt, receipt.proven
            break
        self._superseded |= {*skipped, *(self._base.superseded if self._base else ())}
        return skipped

    @staticmethod
    def _require_only(
        chosen: Receipt, receipts: Iterable[Receipt], skipped: Mapping[str, str]
    ) -> None:
        """Raise ``ForeignBackupError`` if there is a second history that nobody has given up."""
        others = [
            one
            for one in receipts
            if one.id not in skipped and one.id not in chosen.superseded and not chosen.follows(one)
        ]
        if others:
            names = [f"{one.id} (C = {one.completed}, {one.created})" for one in (chosen, *others)]
            raise ForeignBackupError(
                "two sessions have continued the same run, so there are two histories: "
                f"{', '.join(names)}. Choose one by its name; nothing decides that for you"
            )

    def save(self, store: RunStore, about: Mapping[str, Any] | None = None) -> Saved | None:
        """Write everything new, or return ``None`` if there is nothing.

        The run must not be written meanwhile. Raises ``BackupError`` if this fails, and then all
        earlier backups are as before.
        """
        try:
            return self._save(store, about or {})
        except BackupError:
            raise
        except (OSError, StateError) as error:
            raise BackupError(
                f"the backup was not made: {type(error).__name__}: {error}"
            ) from error

    def _save(self, store: RunStore, about: Mapping[str, Any]) -> Saved | None:
        base, history, head = self._base, store.history, store.head
        self._require_mine(store)
        first = 0 if base is None else base.sequence + 1
        references = {one.id: one for one in store.exported().values()}
        exports = [one for one in references if base is None or one not in base.exports]
        reports = _reports(store.directory)
        new_reports = [
            name
            for name, digest in reports.items()
            if base is None or base.reports.get(name) != digest
        ]
        if base is not None and base.head == head.reference() and not new_reports:
            return None
        for name in (RECEIPTS, PACKS):
            (self.directory / name).mkdir(parents=True, exist_ok=True)

        kept = {one.snapshot: one for one in (base.packs if base else ()) if one.snapshot}
        packs = [one for one in (base.packs if base else ()) if one.snapshot is None]
        written = []
        for name in store.retained():
            if name not in kept:
                members = _files_in(store.directory, f"snapshots/{name}")
                kept[name] = self._write_pack(head, "state.tar", store.directory, members, name)
                written.append(kept[name])
                self._step("state")
        members = [IDENTITY] if base is None else []
        for commit in history[first:]:
            members += [f"commits/{commit.id}.json", f"events/{commit.id}.json"]
        for name in exports:
            members += _files_in(store.directory, f"exports/{name}")
        for name in new_reports:
            members += _files_in(store.directory, f"{REPORTS}/{name}")
        packs.append(self._write_pack(head, "log.tgz", store.directory, members))
        written.append(packs[-1])
        self._step("log")

        ancestors = () if base is None else (*base.ancestors, base.head.id)
        receipt = Receipt(
            id=f"r{head.sequence:08d}-{secrets.token_hex(6)}",
            run=store.identity["run"],
            branch=store.branch,
            identity=store.digest,
            head=head.reference(),
            sequence=head.sequence,
            completed=head.completed,
            packs=(*packs, *(kept[name] for name in store.retained())),
            exports=(*(base.exports if base else ()), *exports),
            reports={**(base.reports if base else {}), **reports},
            ancestors=ancestors,
            superseded=tuple(sorted(self._superseded)),
            proven=self._proven,
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            about=about,
        )
        path = self.directory / RECEIPTS / f"{receipt.id}.json"
        # The last chance to notice another session, because the packs may have taken minutes.
        self._require_mine(store)
        info = write_new(path, [receipt.to_bytes()])
        self._step("receipt")
        read_file(path, RECEIPT_LIMIT, info)
        self._base = receipt
        return Saved(receipt, sum(one.bytes for one in written) + info.bytes, self._prune(store))

    def _require_mine(self, store: RunStore) -> None:
        """Raise ``ForeignBackupError`` if there is a backup that this run did not make."""
        known = {one.id for one in store.history}
        if self._base is not None and self._base.head.id not in known:
            raise ForeignBackupError("the run is not the one that these backups belong to")
        for receipt in self.scan()[0]:
            if receipt.id in self._superseded or (
                receipt.identity == store.digest
                and receipt.head.id in known
                and self._base is not None
            ):
                continue
            raise ForeignBackupError(
                f"{receipt.id} with C = {receipt.completed} was written by somebody else since "
                f"{receipt.created}. This session must not go on"
            )

    def _write_pack(
        self,
        head: Commit,
        kind: str,
        root: Path,
        members: Sequence[str],
        snapshot: str | None = None,
    ) -> Pack:
        """Write files into a new pack, and read it back."""
        name = f"p{head.sequence:08d}-{secrets.token_hex(6)}.{kind}"
        path = self.directory / PACKS / name
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(descriptor, "wb") as file:
            sink = _Hashed(file)
            if kind == "log.tgz":  # Commits and events are text, and there are many of them.
                with gzip.GzipFile("", "wb", 1, sink, mtime=0) as packed:
                    _archive(packed, root, members, self._step)
            else:
                _archive(sink, root, members, self._step)
            file.flush()
            os.fsync(file.fileno())
        pack = Pack(name, sink.bytes, sink.digest.hexdigest(), snapshot)
        _copy(path, pack, None)
        return pack

    def _prune(self, store: RunStore) -> tuple[str, ...]:
        """Remove what the latest backups and the proven one do not need. Failures are warnings.

        A backup that somebody has decided against stays until ``KEEP`` later ones exist.
        """
        assert self._base is not None
        warnings = []
        receipts, _ = self.scan()
        own = [one for one in receipts if self._base.follows(one)]
        kept, old = own[:KEEP], own[KEEP:]
        doomed = {one.id for one in old} - {self._proven}
        if len(kept) == KEEP:
            doomed |= set(kept[-1].superseded)
        for name in sorted(doomed):
            try:
                (self.directory / RECEIPTS / f"{name}.json").unlink(missing_ok=True)
            except OSError as error:
                warnings.append(f"{name} cannot be removed: {error}")
        self._step("receipts pruned")
        needed = {pack.name for one in self.scan()[0] for pack in one.packs}
        for name in sorted(names_in(self.directory / PACKS) - needed):
            match = _PACK.fullmatch(name)
            # Later ones are of a session that has gone further, whatever it was.
            if match is None or int(match[1]) > self._base.sequence:
                continue
            try:
                # Google Drive moves files to its trash, where they count until it is emptied. No
                # receipt names this pack any more, so its content can go first.
                os.truncate(self.directory / PACKS / name, 0)
                (self.directory / PACKS / name).unlink()
            except OSError as error:
                warnings.append(f"{name} cannot be removed: {error}")
        self._step("packs pruned")
        return tuple(warnings)

    # Going back

    def restore(self, target: Path, choice: str | None = None) -> Restored:
        """Make the directory of a run from the newest backup that is complete.

        ``target`` must not exist, and appears when everything in it was checked. ``choice`` names a
        receipt, for example because two sessions have continued the same run. The others are
        given up by the next backup. Raises ``BackupError`` if nothing can be used.
        """
        if os.path.lexists(target):
            raise BackupError(f"{target} exists already, and a backup never replaces anything")
        receipts, skipped = self.scan()
        if choice is not None:
            chosen = [one for one in receipts if one.id == choice]
            if not chosen:
                raise BackupError(f"there is no backup {choice!r}, only {_names(receipts)}")
            skipped |= {one.id: f"{choice} was chosen" for one in receipts if one.id != choice}
        else:
            chosen = receipts
        target.parent.mkdir(parents=True, exist_ok=True)
        staged = target.parent / f".{target.name}.restoring-{secrets.token_hex(6)}"
        fetched = staged / "packs"
        fetched.mkdir(parents=True)
        try:
            for receipt in chosen:
                place = staged / receipt.id
                try:
                    for pack in receipt.packs:
                        if not (fetched / pack.name).exists():
                            _copy(self.directory / PACKS / pack.name, pack, fetched / pack.name)
                    if choice is None:
                        self._require_only(receipt, receipts, skipped)
                    _build(place, receipt, fetched)
                except (OSError, StateError) as error:
                    skipped[receipt.id] = f"{type(error).__name__}: {error}"
                    shutil.rmtree(place, ignore_errors=True)
                    continue
                self._step("built")
                os.sync()  # Once, because a long run has thousands of small files.
                os.rename(place, target)
                sync_directory(target.parent)
                self._base, self._superseded = receipt, {*skipped, *receipt.superseded}
                self._proven = receipt.id
                return Restored(receipt, skipped)
        finally:
            shutil.rmtree(staged, ignore_errors=True)
        texts = "; ".join(f"{name}: {why}" for name, why in skipped.items())
        raise BackupError(f"no backup in {self.directory} can be used: {texts or 'there is none'}")


def _names(receipts: Iterable[Receipt]) -> list[str]:
    return [f"{one.id} (C = {one.completed})" for one in receipts]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reports(directory: Path) -> dict[str, str]:
    """Return the hash of the manifest of each report, which names those of its files."""
    place = directory / REPORTS
    found = {}
    for name in sorted(names_in(place)) if place.is_dir() else []:
        path = place / name / "manifest.json"
        if path.is_file():
            found[name] = _digest(path.read_bytes())
    return found


def _files_in(root: Path, place: str) -> list[str]:
    """Return the regular files below a directory of a run."""
    return sorted(
        str(one.relative_to(root))
        for one in (root / place).rglob("*")
        if one.is_file() and not one.is_symlink() and not one.name.startswith(".")
    )


class _Hashed(io.RawIOBase):
    """A file that is only written, with the hash and the size of everything so far."""

    def __init__(self, file: IO[bytes]) -> None:
        self._file = file
        self.digest = hashlib.sha256()
        self.bytes = 0

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        """Write everything."""
        self._file.write(data)
        self.digest.update(data)
        self.bytes += len(data)
        return len(data)


def _archive(
    sink: io.RawIOBase | gzip.GzipFile,
    root: Path,
    members: Iterable[str],
    step: Callable[[str], None],
) -> None:
    """Write files as an archive that names neither a user nor a time."""
    with tarfile.open(fileobj=sink, mode="w|", format=tarfile.PAX_FORMAT) as archive:
        for name in members:
            _require_member(name)
            with (root / name).open("rb") as file:
                info = tarfile.TarInfo(name)
                info.size = os.fstat(file.fileno()).st_size
                archive.addfile(info, file)
            step("member")


def _require_member(name: str) -> None:
    """Raise ``StateError`` unless this is the name of a file that a run can have."""
    parts = name.split("/")
    is_known = name == IDENTITY or (parts[0] in _PLACES and 2 <= len(parts) <= 4)
    if not is_known or not all(_PART.fullmatch(one) for one in parts):
        raise StateError(f"a pack cannot contain {name!r}"[:300])


def _chunks(file: IO[bytes]) -> Iterator[bytes]:
    while data := file.read(CHUNK):
        yield data


def _copy(source: Path, pack: Pack, target: Path | None) -> None:
    """Read a pack, copy it if there is a target, and raise ``StateError`` if it is damaged."""
    size = source.stat().st_size if source.is_file() else -1
    if size != pack.bytes:
        what = f"has {size:,} of {pack.bytes:,} bytes" if size >= 0 else "is missing"
        raise StateError(f"the pack {pack.name} {what}")
    digest = hashlib.sha256()
    with source.open("rb") as file:
        if target is None:
            for data in _chunks(file):
                digest.update(data)
        else:
            with target.open("xb") as copy:
                for data in _chunks(file):
                    digest.update(data)
                    copy.write(data)
    if digest.hexdigest() != pack.sha256:
        if target is not None:
            target.unlink()
        raise StateError(f"the checksum of the pack {pack.name} is wrong")


def _build(place: Path, receipt: Receipt, packs: Path) -> None:
    """Make the directory of a run from packs that are known to be right, and check all of it."""
    for name in ("commits", "events", "snapshots", "exports", "staging"):
        (place / name).mkdir(parents=True)
    for pack in receipt.packs:
        with tarfile.open(packs / pack.name, "r:gz" if pack.snapshot is None else "r:") as archive:
            for member in archive:
                _require_member(member.name)
                file = archive.extractfile(member) if member.isreg() else None
                if file is None:
                    raise StateError(f"{pack.name} contains {member.name}, which is no file")
                target = place / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                # A report can be made again with other results. The latest one counts.
                if member.name.startswith(f"{REPORTS}/"):
                    target.unlink(missing_ok=True)
                with target.open("xb") as copy:
                    shutil.copyfileobj(file, copy, CHUNK)
    write_new(place / HEAD, [head_bytes(receipt.head)])
    identity, digest, history = read_history(place)
    head = history[-1]
    if (digest, identity["run"], identity["branch"]) != (
        receipt.identity,
        receipt.run,
        receipt.branch,
    ) or (head.sequence, head.completed) != (receipt.sequence, receipt.completed):
        raise StateError(f"the packs of {receipt.id} contain another run")
    with RunStore.read(place) as store:
        references = {one.snapshot.id: one.snapshot for one in history}
        for name in store.retained():
            check_bundle(store.snapshot(references[name]), references[name])
        for one in store.exported().values():
            check_bundle(store.export(one), one)
        for commit in history:
            store.event(commit)
