r"""Prepare a Linux machine with an NVIDIA GPU, such as a runtime of Google Colab.

    python3 examples/cloud_setup.py            # install what is missing, and build
    python3 examples/cloud_setup.py --check    # only say whether this machine can be used

It needs nothing but Python, because it runs before anything is installed. It looks for a GPU, a
driver that is new enough, and space on the disk before it downloads anything. Then it installs
uv and Rust if they are missing, the locked packages of the group ``cuda``, and the extension as
a release build. A second call does nothing if nothing has changed.

Everything but uv and Rust stays in ``training/.venv``.
"""

from __future__ import annotations  # So that an old Python can say what is wrong, too.

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TRAINING = Path(__file__).resolve().parent.parent
UV = "0.13.5"
RUST = "1.98.0"
"""The versions with which this was tested."""
DRIVER = 580
"""The oldest major version of the driver that runs programs for CUDA 13."""
GIB = 1 << 30
SPACE = 20 * GIB
"""For PyTorch with CUDA, the build, and a run until G200."""
STAMP = TRAINING / ".venv" / "rinchess-setup.json"
"""What the last successful setup was made from."""


class SetupError(RuntimeError):
    """A machine cannot be used. The message says what to do."""


def say(text: str) -> None:
    """Print at once, also if the output is no terminal."""
    print(text, flush=True)


def query_gpu() -> dict[str, str] | None:
    """Return the name, memory in MiB, and driver of the first GPU, or ``None`` without one."""
    names = ("name", "memory.total", "driver_version")
    command = ["nvidia-smi", "--id=0", f"--query-gpu={','.join(names)}"]
    command.append("--format=csv,noheader,nounits")
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    values = [one.strip() for one in done.stdout.strip().split(",")]
    return dict(zip(names, values, strict=True)) if len(values) == len(names) else None


def problems(gpu: Mapping[str, str] | None, system: str, machine: str, free: int) -> list[str]:
    """Return why this machine cannot be used, and what to do about each reason."""
    if (system, machine) != ("Linux", "x86_64"):
        return [f"this is for Linux on x86_64, not {system} on {machine}; see README.md"]
    found = []
    if gpu is None:
        found.append(
            "there is no NVIDIA GPU; in Colab, choose Runtime > Change runtime type > a GPU"
        )
    else:
        version = gpu["driver_version"]
        major = version.partition(".")[0]
        if not major.isdecimal() or int(major) < DRIVER:
            found.append(
                f"the NVIDIA driver is {version}, and CUDA 13 needs {DRIVER} or later; get "
                "another machine, because nothing in here can replace the driver"
            )
    if not STAMP.exists() and free < SPACE:
        found.append(
            f"only {free / GIB:.0f} GiB are free, and {SPACE // GIB} are needed; delete files, or "
            "get another machine"
        )
    return found


def run(command: Sequence[str], **options: Any) -> None:
    """Run a command and show its output. Raises ``SetupError`` if it fails."""
    say(f"$ {' '.join(command)}")
    try:
        done = subprocess.run(command, cwd=TRAINING, check=False, **options)
    except OSError as error:
        raise SetupError(f"{command[0]} cannot be started: {error}") from None
    if done.returncode:
        raise SetupError(f"{command[0]} failed with status {done.returncode}, see above")


def tool_path() -> str:
    """Return the search path with the places where uv and Rust install themselves."""
    home = Path.home()
    places = [home / ".cargo/bin", home / ".local/bin", Path(sys.executable).parent]
    return os.pathsep.join([*map(str, places), os.environ.get("PATH", "")])


def output_of(command: Sequence[str]) -> str:
    """Return what a command prints, or nothing if it fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def install_uv() -> None:
    """Install uv with pip, unless there is one."""
    if shutil.which("uv") is None:
        run([sys.executable, "-m", "pip", "install", "--quiet", f"uv=={UV}"])


def install_rust() -> None:
    """Install the compiler with rustup, unless exactly this version is in use."""
    if output_of(["rustc", "--version"]).startswith(f"rustc {RUST} "):
        return
    if shutil.which("rustup") is None:
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "rustup.sh"
            try:
                urllib.request.urlretrieve("https://sh.rustup.rs", script)
            except OSError as error:
                raise SetupError(f"rustup cannot be downloaded: {error}; try again") from None
            options = ["-y", "--profile", "minimal", "--default-toolchain", RUST]
            run(["sh", str(script), *options])
    else:
        run(["rustup", "toolchain", "install", RUST, "--profile", "minimal"])
    os.environ["RUSTUP_TOOLCHAIN"] = RUST


def sources() -> dict[str, str]:
    """Return the hashes of everything that the installation depends on."""
    root = TRAINING.parent
    crates = [
        one
        for one in sorted((root / "crates").rglob("*"))
        if one.is_file() and "target" not in one.relative_to(root).parts
    ]
    groups = {
        "packages": [TRAINING / "pyproject.toml", TRAINING / "uv.lock"],
        "extension": [root / "Cargo.toml", root / "Cargo.lock", *crates],
    }
    found = {"rust": RUST}
    for name, paths in groups.items():
        digest = hashlib.sha256()
        for path in paths:
            digest.update(f"{path.relative_to(root)}\0".encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        found[name] = digest.hexdigest()
    return found


def is_ready(expected: Mapping[str, str]) -> bool:
    """Return whether the last setup was made from the same sources and still works."""
    try:
        found = json.loads(STAMP.read_text())
    except (OSError, ValueError):
        return False
    test = "from rinchess_rl import _native; import torch; print(_native.IS_RELEASE_BUILD)"
    python = str(TRAINING / ".venv/bin/python")
    return found == expected and output_of([python, "-c", test]) == "True"


def setup() -> None:
    """Install and build everything that is missing."""
    os.environ["PATH"] = tool_path()
    expected = sources()
    if is_ready(expected):
        say("everything is installed already, and nothing has changed")
        return
    STAMP.unlink(missing_ok=True)
    begin = time.monotonic()
    install_uv()
    install_rust()
    # Without --no-default-groups, uv would also install the version of PyTorch without CUDA.
    run(["uv", "sync", "--locked", "--no-default-groups", "--group", "cuda"])
    # A usual `uv run` would go back to the packages for development.
    run(["uv", "run", "--no-sync", "maturin", "develop", "--release", "--uv", "--locked"])
    STAMP.write_text(json.dumps(expected) + "\n")
    if not is_ready(expected):
        STAMP.unlink()
        raise SetupError("the extension or PyTorch cannot be imported, see above")
    say(f"installed and built in {(time.monotonic() - begin) / 60:.1f} min")


def main() -> None:
    """Run the program."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gpu", default="", help="end unless this is a part of its name")
    parser.add_argument("--check", action="store_true", help="install nothing")
    options = parser.parse_args()
    gpu, free = query_gpu(), shutil.disk_usage(TRAINING).free
    if gpu is not None:
        memory = int(gpu["memory.total"]) / 1024
        say(f"{gpu['name']}, {memory:.0f} GiB, driver {gpu['driver_version']}")
    found = problems(gpu, platform.system(), platform.machine(), free)
    if gpu is not None and options.gpu.lower() not in gpu["name"].lower():
        found.append(
            f"it has a {gpu['name']}, and you asked for {options.gpu}: choose it in Runtime > "
            "Change runtime type, or disconnect this runtime so that it costs nothing"
        )
    if found:
        raise SystemExit(
            "\n".join(["this machine cannot be used:", *(f"- {one}" for one in found)])
        )
    if options.check:
        say("this machine can be used")
        return
    try:
        setup()
    except SetupError as error:
        raise SystemExit(f"the setup is not complete: {error}") from None


if __name__ == "__main__":
    main()
