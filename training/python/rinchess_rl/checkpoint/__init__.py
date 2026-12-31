"""Runs that survive the end of a process. Needs PyTorch, and macOS or Linux.

``ManagedRun`` publishes every completed generation before the next one begins. ``recover``
and ``fork`` begin new directories with an earlier boundary. ``Backups`` keeps copies on storage
that promises little. ``CHECKPOINTS.md`` defines what is stored and what is guaranteed.
"""

from rinchess_rl.checkpoint.backup import (
    BackupError,
    Backups,
    ForeignBackupError,
    Receipt,
    Restored,
    Saved,
)
from rinchess_rl.checkpoint.branches import (
    Verified,
    fork,
    inspect,
    recover,
    verify,
    verify_snapshot,
)
from rinchess_rl.checkpoint.candidates import Candidate, Survey, survey
from rinchess_rl.checkpoint.control import ConflictError, Control, ControlError, Fixture
from rinchess_rl.checkpoint.environment import use_strict_profile
from rinchess_rl.checkpoint.evaluations import Progress
from rinchess_rl.checkpoint.exhibitions import exhibit
from rinchess_rl.checkpoint.files import BusyError
from rinchess_rl.checkpoint.lease import Lease, LeaseLostError
from rinchess_rl.checkpoint.randomness import UnsupportedError
from rinchess_rl.checkpoint.reports import report_files
from rinchess_rl.checkpoint.rounds import LimitError
from rinchess_rl.checkpoint.session import Completed, ManagedRun
from rinchess_rl.checkpoint.store import (
    NoSpaceError,
    PublicationError,
    Published,
    RunStore,
    UncertainPublicationError,
)
from rinchess_rl.strict import StateError

__all__ = [
    "BackupError",
    "Backups",
    "BusyError",
    "Candidate",
    "Completed",
    "ConflictError",
    "Control",
    "ControlError",
    "Fixture",
    "ForeignBackupError",
    "Lease",
    "LeaseLostError",
    "LimitError",
    "ManagedRun",
    "NoSpaceError",
    "Progress",
    "PublicationError",
    "Published",
    "Receipt",
    "Restored",
    "RunStore",
    "Saved",
    "StateError",
    "Survey",
    "UncertainPublicationError",
    "UnsupportedError",
    "Verified",
    "exhibit",
    "fork",
    "inspect",
    "recover",
    "report_files",
    "survey",
    "use_strict_profile",
    "verify",
    "verify_snapshot",
]
