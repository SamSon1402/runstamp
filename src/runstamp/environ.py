"""Environment capture.

The lockfile hash answers "was this the same environment?". The key package
versions answer "what changed?" without making anyone go and diff two
lockfiles. Both are cheap; only one of them is readable at 6pm.
"""

from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .hashing import hash_file
from .models import EnvInfo

#: Packages whose version can change a numerical result. Not an inventory
#: of the environment -- that is the lockfile's job -- just the ones worth
#: seeing at a glance when a number moves.
KEY_PACKAGES = ("numpy", "scipy", "xarray", "dask", "netCDF4", "pandas")

#: Checked in order; first hit wins.
LOCK_FILES = ("uv.lock", "poetry.lock", "pdm.lock", "requirements.txt")


def _find_lock(root: Path) -> Path | None:
    for name in LOCK_FILES:
        p = root / name
        if p.is_file():
            return p
    return None


def collect(root: Path | None = None) -> EnvInfo:
    root = root or Path.cwd()
    lock = _find_lock(root)

    packages: dict[str, str] = {}
    for name in KEY_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            # Not installed is a fact worth recording; scipy may genuinely
            # not be in the environment of a given analysis.
            continue

    return EnvInfo(
        python=sys.version.split()[0],
        platform=f"{platform.system()}-{platform.machine()}",
        lock_sha=hash_file(lock) if lock else None,
        lock_file=lock.name if lock else None,
        key_packages=packages,
    )


def drift(recorded: EnvInfo, current: EnvInfo) -> list[str]:
    """Human-readable differences between two environments.

    Returns warnings, not errors. A numpy bump does not mean the result is
    wrong; it means that if the result *did* move, this is the first place
    to look.
    """
    out: list[str] = []
    if recorded.python != current.python:
        out.append(f"python {recorded.python} -> {current.python}")
    if (
        recorded.lock_sha
        and current.lock_sha
        and recorded.lock_sha != current.lock_sha
    ):
        out.append(f"{recorded.lock_file} changed since the run")
    for name, was in recorded.key_packages.items():
        now = current.key_packages.get(name)
        if now is None:
            out.append(f"{name} {was} -> not installed")
        elif now != was:
            out.append(f"{name} {was} -> {now}")
    return out
