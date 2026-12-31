"""Files that are complete or absent, on local filesystems of macOS and Linux.

A file is written under a new name, synchronized, and closed before anything refers to it. A
name appears by renaming on the same filesystem, and then its directory is synchronized too.

**What this cannot promise.** ``fsync`` hands data to the drive. On macOS that is not enough to
empty the cache of the drive, so ``F_FULLFSYNC`` is used where the filesystem has it. A drive can
still lie about it. Reading a file back shows what the system believes, not what is on the
medium. Network filesystems are not supported, because locks and renames can differ there.
"""

import errno
import fcntl
import hashlib
import os
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from rinchess_rl.strict import StateError

_UNSUPPORTED = {errno.ENOTSUP, errno.EINVAL, errno.ENOTTY, errno.ENOSYS}


class BusyError(RuntimeError):
    """Another process uses the run now. Trying again later can work."""


@dataclass(frozen=True, slots=True)
class FileInfo:
    """What a manifest says about a file."""

    path: str
    bytes: int
    sha256: str


def sha256_of(data: bytes) -> str:
    """Return the hash of some bytes, as manifests and references contain it."""
    return hashlib.sha256(data).hexdigest()


def sync(descriptor: int) -> None:
    """Wait until the system has given everything to the drive, and the drive has stored it."""
    if hasattr(fcntl, "F_FULLFSYNC"):
        try:
            fcntl.fcntl(descriptor, fcntl.F_FULLFSYNC)
            return
        except OSError as error:
            if error.errno not in _UNSUPPORTED:
                raise
    os.fsync(descriptor)


def sync_directory(path: Path) -> None:
    """Make the names in a directory durable."""
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        sync(descriptor)
    finally:
        os.close(descriptor)


def write_new(path: Path, parts: Iterable[bytes | memoryview]) -> FileInfo:
    """Write a file that must not exist yet, and return only after it is synchronized."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    digest, size = hashlib.sha256(), 0
    try:
        for part in parts:
            digest.update(part)
            size += len(part)
            rest = memoryview(part)
            while rest:
                rest = rest[os.write(descriptor, rest) :]
        sync(descriptor)
    finally:
        os.close(descriptor)
    return FileInfo(path.name, size, digest.hexdigest())


def read_file(path: Path, limit: int, expected: FileInfo | None = None) -> bytes:
    """Return the content of a regular file, which is no link and not larger than ``limit``.

    The size is compared before anything is read, and the hash before anybody sees the bytes.
    Raises ``StateError``.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as error:
        raise StateError(f"{path.name} cannot be read: {error.strerror}") from None
    found = os.fstat(descriptor)
    if not stat.S_ISREG(found.st_mode):
        os.close(descriptor)
        raise StateError(f"{path.name} is no regular file")
    with os.fdopen(descriptor, "rb") as file:
        if found.st_size > limit:
            raise StateError(f"{path.name} has {found.st_size} bytes, more than {limit}")
        if expected is not None and found.st_size != expected.bytes:
            raise StateError(f"{path.name} has {found.st_size} bytes, not {expected.bytes}")
        try:
            data = file.read(found.st_size + 1)
        except OSError as error:
            raise StateError(f"{path.name} cannot be read: {error.strerror}") from None
    if len(data) != found.st_size:
        raise StateError(f"{path.name} changed while it was read")
    if expected is not None and sha256_of(data) != expected.sha256:
        raise StateError(f"the checksum of {path.name} is wrong")
    return data


def names_in(directory: Path) -> set[str]:
    """Return the names in a directory, which must not be a link. Raises ``StateError``."""
    try:
        if not stat.S_ISDIR(os.lstat(directory).st_mode):
            raise StateError(f"{directory.name} is no directory")
        return set(os.listdir(directory))
    except OSError as error:
        raise StateError(f"{directory.name} cannot be read: {error.strerror}") from None


class Lock:
    """A lock on a directory, which ends with the process at the latest.

    Nothing is written, so a reader needs no permission to change the run, and no file of a
    process that was killed has to be removed.
    """

    def __init__(self, directory: Path, *, shared: bool, message: str) -> None:
        """Take the lock at once or raise ``BusyError``."""
        self._descriptor: int | None = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        kind = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(self._descriptor, kind | fcntl.LOCK_NB)
        except OSError as error:
            self.release()
            if error.errno in (errno.EWOULDBLOCK, errno.EACCES, errno.EAGAIN):
                raise BusyError(message) from None
            raise

    def release(self) -> None:
        """Give the lock back. More than once is allowed."""
        descriptor, self._descriptor = self._descriptor, None
        if descriptor is not None:
            os.close(descriptor)

    def __enter__(self) -> "Lock":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
