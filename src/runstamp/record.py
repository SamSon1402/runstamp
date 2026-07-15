"""The ``@record`` decorator.

Design constraint that drove everything here: **the science team must not
have to change how they work.** They will accept one line above a function.
They will not accept restructuring an analysis into tasks, learning a DSL,
or running their work through a wrapper CLI. So this decorator takes a
function that already exists, changes nothing about how it is called, and
writes a JSON file next to whatever it produced.

If the tool is annoying, it gets removed, and then we have no provenance at
all. Being unobtrusive is not a nicety here; it is the whole strategy.
"""

from __future__ import annotations

import functools
import inspect
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import xarray as xr

from . import environ, gitinfo
from .hashing import hash_dataset, hash_path
from .models import (
    SCHEMA_VERSION,
    InputRef,
    OutputRef,
    Stamp,
    Timing,
    sidecar_path_for,
)

__version__ = "0.3.1"

F = TypeVar("F", bound=Callable[..., Any])


class StampError(RuntimeError):
    pass


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------


def _peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS reports bytes. This has caught
    # everyone at least once; the numbers are 1024x apart and both look
    # plausible.
    return ru / 1024 if sys.platform != "darwin" else ru / (1024 * 1024)


def _resolve_inputs(patterns: Sequence[str], root: Path) -> list[Path]:
    """Expand globs to a sorted, deterministic list of real files.

    A pattern matching nothing is an error, not a warning. The alternative
    is a stamp that cheerfully claims an analysis had no inputs, which is
    worse than no stamp: it is a confident lie in a file whose entire
    purpose is to be trusted.
    """
    found: list[Path] = []
    for pattern in patterns:
        matches = (
            sorted(root.glob(pattern)) if _is_glob(pattern) else [root / pattern]
        )
        matches = [m for m in matches if m.is_file()]
        if not matches:
            raise StampError(
                f"input pattern {pattern!r} matched no files under {root}. "
                "Refusing to write a stamp that under-reports its inputs."
            )
        found.extend(matches)
    # dedupe while preserving the sorted order
    return sorted(set(found))


def _is_glob(p: str) -> bool:
    return any(c in p for c in "*?[")


def _source_file(fn: Callable[..., Any], base: Path) -> str | None:
    """Where the function is defined, relative to the repo root."""
    try:
        src = inspect.getsourcefile(inspect.unwrap(fn))
    except TypeError:
        return None
    if not src:
        return None
    p = Path(src).resolve()
    try:
        return str(p.relative_to(base.resolve()))
    except ValueError:
        # Defined outside the repo (site-packages, a notebook temp file).
        # Absolute is less portable but better than nothing.
        return str(p)


def _dotted_name(fn: Callable[..., Any]) -> str:
    mod = getattr(fn, "__module__", "__main__")
    return f"{mod}.{fn.__qualname__}"


def _bind_params(fn: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    """Record the arguments as actually resolved, defaults included.

    Recording only what the caller passed would mean a stamp that changes
    meaning when a default changes -- the exact silent drift this tool
    exists to catch.
    """
    sig = inspect.signature(fn)
    bound = sig.bind(*args, **kwargs)
    bound.apply_defaults()
    out: dict[str, Any] = {}
    for k, v in bound.arguments.items():
        out[k] = _jsonable(v)
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    # Datasets, arrays, open file handles: record the type, not the object.
    # A params block is a description of a call, not a serialisation of it.
    return f"<{type(v).__name__}>"


def _write_atomic(path: Path, text: str) -> None:
    """Write via temp file + rename.

    A half-written sidecar is worse than none: it looks like provenance
    until someone tries to parse it. os.replace is atomic on POSIX and on
    Windows for same-volume moves.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _hash_output(returned: Any, out_path: Path) -> OutputRef:
    """Hash whatever the analysis produced.

    Two shapes are supported because both are common: the function returns
    a Dataset (hash it directly, no round-trip through disk), or the
    function wrote a file and returned something else (hash the file).
    """
    if isinstance(returned, (xr.Dataset, xr.DataArray)):
        sha = hash_dataset(returned)
        size = out_path.stat().st_size if out_path.exists() else 0
        return OutputRef(
            path=str(out_path), content_sha=sha, bytes=size, kind="dataset"
        )

    if not out_path.exists():
        raise StampError(
            f"declared output {out_path} does not exist after the call, and the "
            "function did not return a Dataset. Nothing to stamp."
        )
    sha, kind = hash_path(out_path)
    return OutputRef(
        path=str(out_path), content_sha=sha, bytes=out_path.stat().st_size, kind=kind
    )


# ---------------------------------------------------------------------
# the decorator
# ---------------------------------------------------------------------


def record(
    *,
    inputs: Sequence[str] = (),
    output: str,
    root: str | Path | None = None,
) -> Callable[[F], F]:
    """Stamp a function's run with everything needed to re-derive it.

    Parameters
    ----------
    inputs:
        Paths or globs, relative to ``root``. Hashed *before* the call, so
        that a run which mutates its own inputs still records what actually
        went in.
    output:
        Path the analysis writes, relative to ``root``. May contain
        ``{param}`` placeholders filled from the bound arguments, so one
        decorated function can serve many parameterised runs::

            @record(inputs=["data/era5/*.nc"], output="results/ef_{level_hpa}.nc")
            def energy_forcing(level_hpa: int = 250): ...
    root:
        Defaults to the git repo root, falling back to the cwd. Making
        paths repo-relative is what lets a sidecar mean the same thing on
        someone else's laptop.

    The wrapped function keeps its signature and return value. Failures in
    stamping raise; failures in *the analysis* propagate untouched, and no
    sidecar is written -- there is nothing to record about a run that did
    not finish.
    """

    def decorate(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            base = Path(root) if root else (gitinfo.repo_root() or Path.cwd())
            params = _bind_params(fn, args, kwargs)

            out_path = base / str(output).format(**params)

            # Hash inputs BEFORE the call. An analysis that overwrites one
            # of its own inputs is rare but real, and hashing afterwards
            # would record the wrong thing with total confidence.
            in_paths = _resolve_inputs(list(inputs), base)
            in_refs: list[InputRef] = []
            for p in in_paths:
                sha, kind = hash_path(p)
                in_refs.append(
                    InputRef(
                        path=str(p.relative_to(base)),
                        content_sha=sha,
                        bytes=p.stat().st_size,
                        kind=kind,
                    )
                )

            code = gitinfo.collect(base)
            env = environ.collect(base)

            t0 = time.perf_counter()
            result = fn(*args, **kwargs)  # analysis errors propagate as-is
            wall = time.perf_counter() - t0

            out_ref = _hash_output(result, out_path)
            out_ref = OutputRef(
                path=str(Path(out_ref.path).relative_to(base))
                if Path(out_ref.path).is_absolute()
                else out_ref.path,
                content_sha=out_ref.content_sha,
                bytes=out_ref.bytes,
                kind=out_ref.kind,
            )

            stamp = Stamp(
                schema=SCHEMA_VERSION,
                runstamp_version=__version__,
                run_id="rs-" + uuid.uuid4().hex[:6],
                created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                function=_dotted_name(fn),
                function_file=_source_file(fn, base),
                code=code,
                inputs=in_refs,
                params=params,
                environment=env,
                output=out_ref,
                timing=Timing(wall_s=round(wall, 3), peak_rss_mb=_peak_rss_mb()),
            )
            _write_atomic(sidecar_path_for(out_path), stamp.to_json())
            return result

        # Verification needs to call the analysis without triggering another
        # stamp (which would overwrite the sidecar it is checking).
        # functools.wraps sets __wrapped__, so inspect.unwrap gets the raw
        # function back. Recording the spec here lets verify re-run it with
        # the right output path.
        wrapper.__runstamp_spec__ = {  # type: ignore[attr-defined]
            "inputs": list(inputs),
            "output": output,
            "root": str(root) if root else None,
        }
        return wrapper  # type: ignore[return-value]

    return decorate
