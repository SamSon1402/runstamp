"""Verification: does this number still hold?

The check is ordered cheapest-first and stops at the first thing that makes
re-running pointless. If an input file changed, re-running proves nothing
-- the answer *should* be different, and burning four hours of compute to
discover that is not a useful way to find out.

Statuses are deliberately few. A report that needs a legend has failed at
its job.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from . import environ, gitinfo
from .hashing import hash_dataset, hash_path
from .models import Stamp, sidecar_path_for


class Status(StrEnum):
    REPRODUCED = "reproduced"
    #: The output on disk is not what the stamp says it was: someone edited
    #: or overwrote it after the run.
    OUTPUT_MODIFIED = "output_modified"
    #: Re-ran the code and got a different answer. This is the one that
    #: should stop a release.
    NOT_REPRODUCED = "not_reproduced"
    #: An input changed, so reproduction is not even defined. Not a failure
    #: of the code -- a failure of the question.
    INPUT_CHANGED = "input_changed"
    OUTPUT_MISSING = "output_missing"
    #: Could not re-run (function moved or was renamed). Hashes still
    #: checked; the code path could not be.
    UNRESOLVABLE = "unresolvable"


@dataclass
class Report:
    status: Status
    stamp: Stamp
    #: Non-fatal observations: dirty worktree at stamp time, numpy bumped,
    #: python changed. These do not fail a check but they are the first
    #: things to look at when something else does.
    warnings: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status is Status.REPRODUCED

    def __str__(self) -> str:
        head = f"{self.status.value.upper():<16} {self.stamp.output.path}"
        lines = [head]
        lines += [f"  ! {w}" for w in self.warnings]
        lines += [f"    {d}" for d in self.details]
        return "\n".join(lines)


def _load_module_from_file(path: Path) -> Any | None:
    """Import a module from a file path, under a private name.

    The private name matters: loading it as ``__main__`` would fire the
    module's ``if __name__ == "__main__":`` block and re-run the script as a
    side effect of verifying it. Under any other name that guard stays shut,
    which is exactly what the idiom is for.
    """
    spec = importlib.util.spec_from_file_location(f"_runstamp_src_{path.stem}", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        return None
    return module


def _import_callable(
    dotted: str, source_file: Path | None = None
) -> Callable[..., Any] | None:
    """Resolve "pkg.module.func", "pkg.module.Class.method", or a script.

    Tries the dotted path first, since that is the cheap and normal case.
    Falls back to the recorded source file, which is what rescues analyses
    run as scripts -- their module is ``__main__``, a name that means
    "whatever is running now" and so can never resolve back to them.
    """
    attr = dotted.rsplit(".", 1)[-1]

    if not dotted.startswith("__main__."):
        parts = dotted.split(".")
        for i in range(len(parts) - 1, 0, -1):
            module_name, attrs = ".".join(parts[:i]), parts[i:]
            try:
                obj: Any = importlib.import_module(module_name)
            except ImportError:
                continue
            for a in attrs:
                obj = getattr(obj, a, None)
                if obj is None:
                    break
            if callable(obj):
                return obj

    if source_file and source_file.is_file():
        module = _load_module_from_file(source_file)
        found = getattr(module, attr, None) if module else None
        if callable(found):
            return found

    return None


def verify(
    sidecar: str | Path,
    *,
    rerun: bool = True,
    root: Path | None = None,
) -> Report:
    """Check a stamp against reality.

    ``rerun=False`` does hashes only: fast enough for a pre-commit hook or a
    nightly sweep over every artifact. ``rerun=True`` actually re-executes
    the analysis, which is the only way to prove the *code* still produces
    the number.
    """
    stamp = Stamp.load(sidecar)
    base = root or gitinfo.repo_root() or Path(sidecar).parent
    warnings: list[str] = []
    details: list[str] = []

    # -- context that colours everything below -------------------------
    if stamp.code.dirty:
        warnings.append(
            "worktree was dirty when stamped: the exact code that produced "
            f"this cannot be recovered from git alone (diff {stamp.code.diff_sha})"
        )
    drifts = environ.drift(stamp.environment, environ.collect(base))
    warnings += [f"environment drift: {d}" for d in drifts]

    # -- 1. inputs -----------------------------------------------------
    for ref in stamp.inputs:
        p = base / ref.path
        if not p.exists():
            details.append(f"input missing: {ref.path}")
            return Report(Status.INPUT_CHANGED, stamp, warnings, details)
        sha, _ = hash_path(p)
        if sha != ref.content_sha:
            details.append(
                f"input changed: {ref.path}\n"
                f"      stamped {ref.content_sha}\n"
                f"      on disk {sha}"
            )
            return Report(Status.INPUT_CHANGED, stamp, warnings, details)

    # -- 2. the output as it sits on disk ------------------------------
    out = base / stamp.output.path
    if not out.exists():
        details.append(f"output missing: {stamp.output.path}")
        return Report(Status.OUTPUT_MISSING, stamp, warnings, details)

    on_disk, _ = hash_path(out)
    if on_disk != stamp.output.content_sha:
        details.append(
            "the file on disk is not the one that was stamped "
            "(edited or overwritten since the run)"
        )
        return Report(Status.OUTPUT_MODIFIED, stamp, warnings, details)

    if not rerun:
        return Report(Status.REPRODUCED, stamp, warnings, details)

    # -- 3. re-run the analysis ----------------------------------------
    hint = (base / stamp.function_file) if stamp.function_file else None
    fn = _import_callable(stamp.function, hint)
    if fn is None:
        details.append(
            f"cannot import {stamp.function}"
            + (f" (tried {stamp.function_file})" if stamp.function_file else "")
            + "; hashes check out but the code path could not be re-executed"
        )
        return Report(Status.UNRESOLVABLE, stamp, warnings, details)

    # Unwrap so the re-run does not itself write a stamp and clobber the
    # sidecar we are in the middle of verifying.
    raw = inspect.unwrap(fn)
    result = raw(**_callable_params(raw, stamp.params))

    fresh = (
        hash_dataset(result)
        if hasattr(result, "to_netcdf")
        else hash_path(base / stamp.output.path)[0]
    )
    if fresh != stamp.output.content_sha:
        details.append(
            f"re-run produced a different result\n"
            f"      stamped {stamp.output.content_sha}\n"
            f"      re-run  {fresh}"
        )
        return Report(Status.NOT_REPRODUCED, stamp, warnings, details)

    return Report(Status.REPRODUCED, stamp, warnings, details)


def _callable_params(fn: Callable[..., Any], params: dict[str, Any]) -> dict[str, Any]:
    """Drop params the function no longer accepts, and say so.

    Signatures drift. Passing a removed argument would raise a TypeError
    that looks like a bug in runstamp rather than what it is: the code has
    moved on from the stamp.
    """
    sig = inspect.signature(fn)
    accepted = set(sig.parameters)
    usable = {k: v for k, v in params.items() if k in accepted}
    # Values recorded as "<Dataset>" are placeholders, not real arguments;
    # a function needing one cannot be re-run from a stamp alone.
    return {k: v for k, v in usable.items() if not _is_placeholder(v)}


def _is_placeholder(v: Any) -> bool:
    return isinstance(v, str) and v.startswith("<") and v.endswith(">")


def scan(directory: str | Path) -> list[Report]:
    """Hash-only sweep of every sidecar under a directory.

    Intended for CI: run nightly, open an issue when a published artifact
    stops reproducing. Deliberately does not re-run anything.
    """
    root = Path(directory)
    return [
        verify(p, rerun=False)
        for p in sorted(root.rglob("*.runstamp.json"))
    ]


def unstamped(
    directory: str | Path,
    suffixes: tuple[str, ...] = (".nc", ".json", ".parquet"),
) -> list[Path]:
    """Outputs with no provenance at all.

    An artifact without a stamp is a number nobody can defend. Finding them
    is the cheapest win this tool offers.
    """
    root = Path(directory)
    out: list[Path] = []
    for p in sorted(root.rglob("*")):
        if p.suffix in suffixes and not str(p).endswith(".runstamp.json"):
            if not sidecar_path_for(p).exists():
                out.append(p)
    return out
