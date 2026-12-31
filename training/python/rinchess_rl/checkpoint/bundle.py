"""A directory of files that belong together, with a manifest that is written last.

Snapshots and exports are bundles. A bundle is flat, so no name in a manifest can lead anywhere
else, and it contains exactly the files of its manifest.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rinchess_rl.checkpoint.files import (
    FileInfo,
    names_in,
    read_file,
    sha256_of,
    sync_directory,
    write_new,
)
from rinchess_rl.checkpoint.records import Reference
from rinchess_rl.strict import StateError, dumps, items, loads, record

MANIFEST = "manifest.json"
MANIFEST_LIMIT = 4 << 20
DOCUMENT_LIMIT = 64 << 20
"""For JSON files."""
PAYLOAD_LIMIT = 8 << 30
"""For all other files. A declared size must be that of the file before anything is read."""
FILES_LIMIT = 64
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\.(json|bin|pt)")

type Files = Mapping[str, Sequence[bytes]]
"""The parts of each file by its name."""


@dataclass(frozen=True, slots=True, eq=False)
class Draft:
    """A bundle that is not written yet."""

    id: str
    head: Mapping[str, Any]
    """Everything in the manifest apart from the files."""
    files: Files
    check: Callable[[Path, Reference], None] | None = None
    """Reads the written directory and raises an exception if its content is not right."""

    def bytes(self) -> int:
        """Return how much has to be written, apart from the manifest."""
        return sum(len(part) for parts in self.files.values() for part in parts)


def _limit(name: str) -> int:
    return DOCUMENT_LIMIT if name.endswith(".json") else PAYLOAD_LIMIT


def write_bundle(directory: Path, draft: Draft, step: Callable[[str], None]) -> Reference:
    """Write a bundle into a new directory, and return the reference of its manifest.

    Every file is synchronized, closed, and read again before the manifest is written.
    """
    if wrong := [name for name in draft.files if not _NAME.fullmatch(name) or name == MANIFEST]:
        raise StateError(f"a bundle cannot contain {wrong}")
    directory.mkdir()
    written = []
    for name, parts in draft.files.items():
        written.append(write_new(directory / name, parts))
        step(f"payload {name}")
    step("payloads written")
    for info in written:
        read_file(directory / info.path, _limit(info.path), info)
    step("payloads verified")
    rows = [{"path": one.path, "bytes": one.bytes, "sha256": one.sha256} for one in written]
    content = dumps({**draft.head, "files": rows})
    info = write_new(directory / MANIFEST, [content])
    sync_directory(directory)
    step("manifest")
    return Reference(draft.id, info.sha256)


def read_manifest(directory: Path, reference: Reference) -> dict[str, Any]:
    """Return a manifest whose hash is known. Raises ``StateError``."""
    if directory.name != reference.id:
        raise StateError(f"{directory.name} is not {reference.id}")
    names_in(directory)
    data = read_file(directory / MANIFEST, MANIFEST_LIMIT)
    if sha256_of(data) != reference.sha256:
        raise StateError(f"the checksum of the manifest of {reference.id} is wrong")
    found = loads(data, "the manifest")
    if type(found) is not dict or found.get("id") != reference.id:
        raise StateError(f"the manifest is not that of {reference.id}")
    return found


def file_infos(manifest: Mapping[str, Any]) -> list[FileInfo]:
    """Return the files of a manifest. Raises ``StateError`` for impossible ones."""
    found = []
    for row in items(manifest.get("files"), "the files", dict):
        info = FileInfo(**record(row, "a file", path=str, bytes=int, sha256=str))
        if not _NAME.fullmatch(info.path) or info.path == MANIFEST:
            raise StateError(f"{info.path!r} is no name of a file in a bundle"[:200])
        if not 0 <= info.bytes <= _limit(info.path):
            raise StateError(f"{info.path} cannot have {info.bytes} bytes")
        found.append(info)
    if len({one.path for one in found}) != len(found) or len(found) > FILES_LIMIT:
        raise StateError("a file occurs twice, or there are too many")
    return found


def _listed(directory: Path, reference: Reference) -> tuple[dict[str, Any], list[FileInfo]]:
    """Return a manifest and its files, which must be all files that are there."""
    manifest = read_manifest(directory, reference)
    infos = file_infos(manifest)
    expected = {MANIFEST, *(one.path for one in infos)}
    if (found := names_in(directory)) != expected:
        raise StateError(
            f"{reference.id} has unknown or missing files: {sorted(found ^ expected)[:4]}"
        )
    return manifest, infos


def read_bundle(directory: Path, reference: Reference) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Return the manifest and the verified content of all files. Raises ``StateError``."""
    manifest, infos = _listed(directory, reference)
    return manifest, {
        one.path: read_file(directory / one.path, _limit(one.path), one) for one in infos
    }


def check_bundle(directory: Path, reference: Reference) -> dict[str, Any]:
    """Verify all checksums, and return the manifest. Keeps one file in memory at a time."""
    manifest, infos = _listed(directory, reference)
    for one in infos:
        read_file(directory / one.path, _limit(one.path), one)
    return manifest
