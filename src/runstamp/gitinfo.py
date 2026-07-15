"""Git state capture.

Shells out to ``git`` rather than depending on GitPython. One less
dependency, and the commands here are the ones a human would type, so
anyone reading this can check the behaviour by running them.

Every failure mode is non-fatal: an analysis run outside a repo, or on a
machine without git, still gets a stamp. It just records that the code
provenance is unknown, which is honest and useful. Refusing to stamp would
only teach people to bypass the tool.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from .hashing import _hash_text
from .models import CodeInfo


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None


def repo_root(start: Path | None = None) -> Path | None:
    top = _git(["rev-parse", "--show-toplevel"], start or Path.cwd())
    return Path(top) if top else None


def collect(cwd: Path | None = None) -> CodeInfo:
    """Record which commit produced this run, and whether we can trust it."""
    cwd = cwd or Path.cwd()
    sha = _git(["rev-parse", "HEAD"], cwd)
    if sha is None:
        # Not a repo, or git is missing. Say so rather than guessing.
        return CodeInfo(git_sha=None, git_branch=None, dirty=False)

    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd)

    # --porcelain is the stable, machine-readable form; `git status` output
    # is for humans and changes between versions. Untracked files are
    # excluded (-uno): a stray notebook in the working directory does not
    # mean the analysis code was modified.
    status = _git(["status", "--porcelain", "-uno"], cwd)
    dirty = bool(status)

    diff_sha = None
    if dirty:
        diff = _git(["diff", "HEAD"], cwd)
        if diff:
            # Does not make the run reproducible -- that code was never
            # committed and may no longer exist anywhere. It does let a
            # later check distinguish "the same uncommitted state" from
            # "some other uncommitted state".
            diff_sha = _hash_text(diff)

    return CodeInfo(git_sha=sha, git_branch=branch, dirty=dirty, diff_sha=diff_sha)


def current_diff_sha(cwd: Path | None = None) -> str | None:
    diff = _git(["diff", "HEAD"], cwd or Path.cwd())
    return _hash_text(diff) if diff else None
