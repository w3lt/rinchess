"""Who may write the backups of a run, as far as storage without locks can say it.

The lock of a run ends at its machine. Two machines that restore the same backup would both go on,
and the run would have two histories. So a session writes its name into a file next to the backups
and the time again and again. Another session does not begin while that is recent.

**It prevents accidents and no races.** Google Drive shows a change to other machines after some
seconds or minutes, so two sessions that begin at nearly the same time can both believe that they
are alone. ``Backups`` notices the second history then and refuses to choose.
"""

import os
import secrets
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Self

from rinchess_rl.checkpoint.files import BusyError, read_file
from rinchess_rl.strict import StateError, dumps, loads, record

NAME = "lease.json"
EVERY = 60.0
"""Seconds between two signs of life."""
STALE = 15 * 60.0
"""Seconds without any after which a session counts as gone."""
SETTLE = 3.0
"""Seconds between writing the name and looking whether it is still there."""
UNKNOWN = "unknown"
"""The session of a file that nobody can read."""


class LeaseLostError(RuntimeError):
    """Another session has taken over. This one must not write any more."""


class Lease:
    """The right to write backups, until it is released or taken. Use it as a context manager."""

    def __init__(
        self,
        directory: Path,
        *,
        clock: Callable[[], float] = time.time,
        every: float = EVERY,
        stale: float = STALE,
    ) -> None:
        """Name a new session. Nothing is written before ``acquire``."""
        self.session = secrets.token_hex(6)
        self._path = directory / NAME
        self._clock = clock
        self._every = every
        self._stale = stale
        self._end = threading.Event()
        self._thread: threading.Thread | None = None
        self._writing = threading.Lock()
        self.problem: str | None = None
        """Why the last sign of life was not written. That alone is no reason to stop."""

    def holder(self) -> tuple[str, float] | None:
        """Return the active session and the seconds since its last sign, or ``None``."""
        if not os.path.lexists(self._path):
            return None
        try:
            found = record(
                loads(read_file(self._path, 1 << 12), NAME),
                NAME,
                session=str,
                beat=float,
                is_active=bool,
            )
        except StateError:  # A session ended while it was writing.
            try:
                return UNKNOWN, self._clock() - self._path.stat().st_mtime
            except FileNotFoundError:
                return None
        if not found["is_active"]:
            return None
        return found["session"], self._clock() - found["beat"]

    def acquire(self, *, take_over: bool = False, settle: float = SETTLE) -> None:
        """Become the only writer, or raise ``BusyError``.

        ``take_over`` ignores a recent session. Only somebody who knows that it has ended may do so.
        """
        found = self.holder()
        if found is not None and not take_over:
            session, age = found
            if age < self._stale:
                raise BusyError(
                    f"the session {session} wrote backups here {max(age, 0):.0f} s ago. If it has "
                    f"ended, wait {self._stale - age:.0f} s or take over; if it has not, stop it "
                    "first, or the run gets two histories"
                )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._write(is_active=True)
        time.sleep(settle)
        self.require()
        self._thread = threading.Thread(target=self._beat, name="lease", daemon=True)
        self._thread.start()

    def require(self) -> None:
        """Raise ``LeaseLostError`` if this session is not the writer any more.

        Raises ``OSError`` if nobody can say it now, which can be over soon.
        """
        with self._writing:
            found = self.holder()
        if found is not None and found[0] == UNKNOWN:
            raise OSError(f"{self._path} cannot be read")
        if found is None or found[0] != self.session:
            who = "nobody" if found is None else found[0]
            raise LeaseLostError(
                f"this session is {self.session}, but the writer is {who}. Nothing more is written"
            )

    def release(self) -> None:
        """Let others write at once. More than once is allowed."""
        self._end.set()
        if self._thread is None:
            return
        self._thread.join()
        self._thread = None
        try:
            self.require()
            self._write(is_active=False)
        except (OSError, LeaseLostError) as error:
            self.problem = str(error)

    def _write(self, *, is_active: bool) -> None:
        content = {"session": self.session, "beat": float(self._clock()), "is_active": is_active}
        with self._writing:
            self._path.write_bytes(dumps(content))

    def _beat(self) -> None:
        while not self._end.wait(self._every):
            try:
                self.require()
                self._write(is_active=True)
                self.problem = None
            except LeaseLostError as error:
                self.problem = str(error)
                return  # Whoever has taken over keeps it.
            except OSError as error:
                self.problem = f"no sign of life could be written: {error}"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
