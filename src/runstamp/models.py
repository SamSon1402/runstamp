"""Schema for the provenance sidecar.

The sidecar *is* the product. Everything else in this package exists to
write one or to check one. It is plain JSON on purpose: if runstamp is
abandoned in two years, every sidecar ever written is still readable by
anyone with a text editor. A provenance format that needs its own tool to
be read has not solved the problem it claims to solve.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1"
SIDECAR_SUFFIX = ".runstamp.json"


@dataclass(frozen=True)
class CodeInfo:
    """Which code produced the output."""

    git_sha: str | None
    git_branch: str | None
    dirty: bool
    #: Hash of `git diff HEAD` when the worktree was dirty. It does not make
    #: the run reproducible -- nothing can, the code was never committed --
    #: but it does let us say "the same uncommitted state" versus "some other
    #: uncommitted state", which is the difference between a warning and a
    #: shrug.
    diff_sha: str | None = None


@dataclass(frozen=True)
class InputRef:
    """A file that went into the analysis, hashed before the call."""

    path: str
    content_sha: str
    bytes: int
    #: "file" for opaque bytes, "dataset" when we hashed xarray content
    #: rather than the container. See hashing.py for why that distinction
    #: exists.
    kind: str = "file"


@dataclass(frozen=True)
class OutputRef:
    path: str
    content_sha: str
    bytes: int
    kind: str = "file"


@dataclass(frozen=True)
class EnvInfo:
    python: str
    platform: str
    #: Hash of uv.lock / poetry.lock / requirements.txt, whichever we found.
    lock_sha: str | None
    lock_file: str | None
    #: Versions of the packages that actually change numerical results.
    #: Pinning the whole environment is the lockfile's job; this is the
    #: at-a-glance answer to "did numpy change under us?".
    key_packages: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Timing:
    wall_s: float
    peak_rss_mb: float | None


@dataclass(frozen=True)
class Stamp:
    """One recorded run. Serialised next to its output."""

    schema: str
    runstamp_version: str
    run_id: str
    created_utc: str
    function: str  # dotted path, e.g. "klima.contrail.energy_forcing"
    #: Repo-relative file defining the function. Needed because a script
    #: run directly records its module as "__main__", which can never be
    #: re-imported later -- and running analyses as scripts is the norm,
    #: not an edge case. With the file we can load it under a private name
    #: and re-run anyway.
    function_file: str | None
    code: CodeInfo
    inputs: list[InputRef]
    params: dict[str, Any]
    environment: EnvInfo
    output: OutputRef
    timing: Timing

    # -- serialisation -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Stamp:
        if d.get("schema") != SCHEMA_VERSION:
            # One schema version so far, so there is nothing to migrate yet.
            # Fail loudly rather than silently misreading a future sidecar.
            raise ValueError(
                f"unsupported sidecar schema {d.get('schema')!r}; "
                f"this runstamp reads schema {SCHEMA_VERSION!r}"
            )
        return cls(
            schema=d["schema"],
            runstamp_version=d["runstamp_version"],
            run_id=d["run_id"],
            created_utc=d["created_utc"],
            function=d["function"],
            function_file=d.get("function_file"),
            code=CodeInfo(**d["code"]),
            inputs=[InputRef(**i) for i in d["inputs"]],
            params=d["params"],
            environment=EnvInfo(**d["environment"]),
            output=OutputRef(**d["output"]),
            timing=Timing(**d["timing"]),
        )

    @classmethod
    def load(cls, path: str | Path) -> Stamp:
        return cls.from_dict(json.loads(Path(path).read_text()))


def sidecar_path_for(output: str | Path) -> Path:
    """`results/ef.nc` -> `results/ef.nc.runstamp.json`.

    Suffixed rather than a parallel `.runstamp/` tree so that moving or
    copying the output without its provenance takes deliberate effort.
    """
    return Path(str(output) + SIDECAR_SUFFIX)
