"""What this computer is, as far as numbers and times depend on it. Nothing names it or a person."""

import platform
import subprocess
import sys
from functools import cache


def _sysctl(name: str) -> str | None:
    """Ask macOS for a value. ``None`` if it does not answer."""
    # The complete path, because not every session has /usr/sbin in its PATH.
    command = ["/usr/sbin/sysctl", "-n", name]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


@cache
def processor() -> str:
    """Return the name of the processor. On a Mac, it says whether it is virtual."""
    name = _sysctl("machdep.cpu.brand_string") if sys.platform == "darwin" else None
    return name or platform.processor() or platform.machine()


@cache
def is_virtual_mac() -> bool | None:
    """Return whether this is a macOS guest in a virtual machine, or ``None`` if it is no Mac."""
    if sys.platform != "darwin":
        return None
    return _sysctl("kern.hv_vmm_present") == "1"
