"""Files, arrays, random numbers, environments, and records."""

import copy
import fcntl
import json
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rinchess_rl import machine  # noqa: E402
from rinchess_rl.checkpoint import environment, randomness  # noqa: E402
from rinchess_rl.checkpoint.arrays import chunks, contents, parse  # noqa: E402
from rinchess_rl.checkpoint.bundle import (  # noqa: E402
    Draft,
    check_bundle,
    read_bundle,
    write_bundle,
)
from rinchess_rl.checkpoint.environment import (  # noqa: E402
    compare_environments,
    describe_environment,
)
from rinchess_rl.checkpoint.files import FileInfo, read_file, write_new  # noqa: E402
from rinchess_rl.checkpoint.randomness import (  # noqa: E402
    RandomState,
    UnsupportedError,
    capture_random,
    restore_random,
)
from rinchess_rl.checkpoint.records import Reference  # noqa: E402
from rinchess_rl.strict import StateError, dumps, loads  # noqa: E402

CPU = torch.device("cpu")
NAME = "s00000001-0123456789ab"


def quiet(_: str) -> None:
    pass


# Files


def test_a_file_is_new_and_read_as_a_whole(tmp_path: Path) -> None:
    path = tmp_path / "a"
    info = write_new(path, [b"one", memoryview(b"two")])
    assert (info.path, info.bytes) == ("a", 6)
    assert read_file(path, 6, info) == b"onetwo"
    with pytest.raises(FileExistsError):
        write_new(path, [b"x"])
    for limit, expected, message in (
        (5, info, "more than 5"),
        (9, FileInfo("a", 5, info.sha256), "not 5"),
        (9, FileInfo("a", 6, "0" * 64), "checksum"),
    ):
        with pytest.raises(StateError, match=message):
            read_file(path, limit, expected)


def test_only_regular_files_are_read(tmp_path: Path) -> None:
    write_new(tmp_path / "a", [b"x"])
    (tmp_path / "link").symlink_to(tmp_path / "a")
    os.mkfifo(tmp_path / "pipe")
    for name in ("link", "pipe", "absent", "."):
        with pytest.raises(StateError):
            read_file(tmp_path / name, 10)


def test_synchronizing_uses_the_strongest_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    fallback = os.fsync

    def remember(descriptor: int) -> None:
        calls.append("fsync")
        fallback(descriptor)

    monkeypatch.setattr(os, "fsync", remember)

    def refuse(*_: Any) -> None:
        calls.append("full")
        raise OSError(45, "not supported")

    if not hasattr(fcntl, "F_FULLFSYNC"):
        write_new(tmp_path / "a", [b"x"])
        assert calls == ["fsync"]
        return
    write_new(tmp_path / "a", [b"x"])
    assert calls == []
    monkeypatch.setattr(fcntl, "fcntl", refuse)
    write_new(tmp_path / "b", [b"x"])
    assert calls == ["full", "fsync"]


# Arrays

ARRAYS = {
    "a/b": np.arange(6, dtype="<i4").reshape(2, 3),
    "empty": np.zeros((0, 4), "<f4"),
    "scalar": np.array(1.5, "<f8"),
    "flags": np.array([True, False]),
    "big": np.arange(3, dtype=">i8"),
}


def test_arrays_survive(tmp_path: Path) -> None:
    table = json.loads(json.dumps(contents(ARRAYS)))
    found = parse(table, b"".join(chunks(ARRAYS)), "x")
    assert list(found) == list(ARRAYS)
    for name, array in ARRAYS.items():
        assert np.array_equal(found[name], array)
        assert found[name].shape == array.shape
        assert not found[name].flags.writeable
    with pytest.raises(StateError, match="no file can contain"):
        contents({"x": np.array([None])})


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.pop(),
        lambda t: t.reverse(),
        lambda t: t[0].update(kind="|O"),
        lambda t: t[0].update(kind=">i4"),
        lambda t: t[0].update(shape=[-1, -6]),
        lambda t: t[0].update(shape=[2**62, 2**62]),
        lambda t: t[0].update(shape=[True, 6]),
        lambda t: t[0].update(offset=4),
        lambda t: t[1].update(name="a/b"),
        lambda t: t[0].pop("offset"),
        lambda t: t.append(3),
    ],
)
def test_a_wrong_table_is_an_error(change: Callable[[list[Any]], Any]) -> None:
    table = copy.deepcopy(contents(ARRAYS))
    change(table)
    with pytest.raises(StateError):
        parse(table, b"".join(chunks(ARRAYS)), "x")


# Bundles


def bundle(tmp_path: Path) -> tuple[Path, Reference]:
    draft = Draft(NAME, {"id": NAME}, {"a.bin": [b"12", b"3"], "b.json": [b"{}"]})
    return tmp_path / NAME, write_bundle(tmp_path / NAME, draft, quiet)


def test_a_bundle_survives(tmp_path: Path) -> None:
    place, reference = bundle(tmp_path)
    manifest, found = read_bundle(place, reference)
    assert found == {"a.bin": b"123", "b.json": b"{}"}
    assert check_bundle(place, reference) == manifest


@pytest.mark.parametrize(
    "path", ["../a.bin", "/etc/a.bin", "x/a.bin", "a.txt", ".a.bin", "manifest.json", "A.bin", ""]
)
def test_paths_cannot_leave_a_bundle(tmp_path: Path, path: str) -> None:
    with pytest.raises(StateError, match="cannot contain"):
        write_bundle(tmp_path / "x", Draft(NAME, {}, {path: [b""]}), quiet)
    place, _ = bundle(tmp_path)
    manifest = json.loads((place / "manifest.json").read_bytes())
    manifest["files"][0]["path"] = path
    with pytest.raises(StateError, match="no name of a file"):
        read_bundle(place, sign(place, manifest))


def sign(place: Path, manifest: Any) -> Reference:
    """Write another manifest, and return the reference that fits it."""
    (place / "manifest.json").unlink()
    return Reference(NAME, write_new(place / "manifest.json", [dumps(manifest)]).sha256)


@pytest.mark.parametrize("size", [-1, 2**40, 4])
def test_sizes_are_checked_first(tmp_path: Path, size: int) -> None:
    place, _ = bundle(tmp_path)
    manifest = json.loads((place / "manifest.json").read_bytes())
    manifest["files"][0]["bytes"] = size
    reference = sign(place, manifest)
    for use in (read_bundle, check_bundle):
        with pytest.raises(StateError, match="bytes"):
            use(place, reference)


def test_a_bundle_has_exactly_its_files(tmp_path: Path) -> None:
    place, reference = bundle(tmp_path)
    (place / "more.bin").touch()
    for use in (read_bundle, check_bundle):
        with pytest.raises(StateError, match="unknown or missing"):
            use(place, reference)
    (place / "more.bin").unlink()
    (place / "a.bin").rename(tmp_path / "a.bin")
    (place / "a.bin").symlink_to(tmp_path / "a.bin")
    with pytest.raises(StateError, match="cannot be read"):
        read_bundle(place, reference)
    with pytest.raises(StateError, match="is not"):
        read_bundle(place, Reference("s00000001-000000000000", reference.sha256))
    for wrong in ("../x", "s1", NAME.upper()):
        with pytest.raises(StateError, match="no reference"):
            Reference(wrong, "0" * 64)


# Random numbers


def numbers() -> list[Any]:
    return [
        random.random(),
        random.gauss(0, 1),
        np.random.rand(),  # noqa: NPY002
        np.random.randn(),  # noqa: NPY002
        torch.rand(3).tolist(),
        torch.randn(3).tolist(),
    ]


def through_a_file(state: RandomState) -> RandomState:
    document, arrays = state.to_parts()
    text = dumps({"d": document, "t": contents(arrays)})
    found = loads(text)
    return RandomState.from_parts(found["d"], parse(found["t"], b"".join(chunks(arrays)), "x"))


def test_all_generators_go_on() -> None:
    numbers()  # Leaves half a pair of normal numbers in two generators.
    state = capture_random(CPU)
    expected = [numbers(), numbers()]
    saved = through_a_file(state)
    assert saved.differences(state) == []
    restore_random(saved, CPU)
    assert [numbers(), numbers()] == expected


def test_a_failure_leaves_the_generators_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    state = capture_random(CPU)
    random.random()
    before = capture_random(CPU)
    document, arrays = state.to_parts()
    broken = RandomState.from_parts(document, {**arrays, "torch": np.zeros(3, np.uint8)})
    with pytest.raises(StateError, match="damaged"):
        restore_random(broken, CPU)
    assert capture_random(CPU).differences(before) == []
    with pytest.raises(UnsupportedError, match="those of cpu, not mps"):
        restore_random(state, torch.device("mps"))
    put = randomness._put

    def forget(one: RandomState, device: Any) -> None:
        put(one, device)
        if one is state:
            random.random()

    monkeypatch.setattr(randomness, "_put", forget)
    with pytest.raises(UnsupportedError, match=r"do not keep their state: \['Python'\]"):
        restore_random(state, CPU)
    assert capture_random(CPU).differences(before) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda d, a: d.update(accelerator="mps"),
        lambda d, a: d.update(accelerator="tpu"),
        lambda d, a: d["python"].pop(),
        lambda d, a: d["numpy"].pop("gauss"),
        lambda d, a: a.pop("torch"),
        lambda d, a: a.update(numpy=np.zeros(624, "<f4")),
    ],
)
def test_incomplete_random_numbers_are_errors(change: Callable[[Any, Any], Any]) -> None:
    document, arrays = capture_random(CPU).to_parts()
    document = json.loads(json.dumps(document))
    change(document, arrays)
    with pytest.raises(StateError):
        RandomState.from_parts(document, arrays)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS here")
def test_the_generator_of_the_device_goes_on() -> None:
    device = torch.device("mps")
    torch.rand(5, device=device)
    state = through_a_file(capture_random(device))
    expected = torch.rand(100, device=device).cpu()
    restore_random(state, device)
    assert torch.equal(torch.rand(100, device=device).cpu(), expected)
    with pytest.raises(UnsupportedError, match="those of mps, not cpu"):
        restore_random(state, CPU)


# Environments


def test_what_forbids_to_go_on() -> None:
    saved = describe_environment(CPU, 1, has_probes=True, is_strict=False)
    text = json.dumps(saved)
    assert os.path.expanduser("~") not in text
    assert os.uname().nodename not in text
    assert compare_environments(saved, dict(saved), is_strict=False) == ([], [])
    for name in ("device", "torch", "numpy", "python", "default_dtype", "machine"):
        problems, _ = compare_environments(saved, saved | {name: "x"}, is_strict=False)
        assert len(problems) == 1
    for name in ("threads", "workers", "revision", "processor", "is_deterministic"):
        problems, notes = compare_environments(saved, saved | {name: "x"}, is_strict=False)
        assert (len(problems), len(notes)) == (0, 1)
    pinned = saved | {
        "threads": 1, "interop_threads": 1, "workers": 1, "is_deterministic": True,
    }  # fmt: skip
    assert compare_environments(pinned, dict(pinned), is_strict=True) == ([], [])
    assert compare_environments(pinned, pinned | {"revision": "x"}, is_strict=True)[0] == []
    for name in ("threads", "workers", "is_deterministic", "processor", "is_release_build"):
        assert compare_environments(pinned, pinned | {name: 7}, is_strict=True)[0]


def test_the_environment_can_be_described_without_a_path(monkeypatch: pytest.MonkeyPatch) -> None:
    usual = describe_environment(CPU, 1, has_probes=False, is_strict=False)
    monkeypatch.setenv("PATH", "")
    caches = (machine.processor, machine.is_virtual_mac, environment._source)
    for one in caches:
        one.cache_clear()
    found = describe_environment(CPU, 1, has_probes=False, is_strict=False)
    for one in caches:
        one.cache_clear()
    assert found["revision"] is None  # Without a path, there is no git either.
    for name in ("processor", "is_virtual_mac"):
        assert found[name] == usual[name]
