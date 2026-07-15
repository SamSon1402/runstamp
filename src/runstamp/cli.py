"""Command line interface.

Exit codes matter more than output here, because the main consumer is CI:

    0  everything reproduced
    1  something did not reproduce
    2  bad usage

Warnings (dirty worktree, numpy bumped) deliberately do not fail the build.
A tool that blocks merges over a numpy patch bump gets switched off within
a week, and then it catches nothing at all.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import Stamp, sidecar_path_for
from .verify import Status, scan, unstamped, verify

GREEN, RED, YELLOW, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[0m"


def _c(text: str, colour: str) -> str:
    return text if not sys.stdout.isatty() else f"{colour}{text}{RESET}"


def _resolve_sidecar(target: str) -> Path:
    """Accept either the artifact or its sidecar; people will type both."""
    p = Path(target)
    if p.name.endswith(".runstamp.json"):
        return p
    side = sidecar_path_for(p)
    if not side.exists():
        raise SystemExit(f"no stamp found for {p} (looked for {side})")
    return side


def cmd_verify(args: argparse.Namespace) -> int:
    report = verify(_resolve_sidecar(args.target), rerun=not args.no_rerun)
    colour = GREEN if report.ok else RED
    print(_c(str(report), colour))
    return 0 if report.ok else 1


def cmd_show(args: argparse.Namespace) -> int:
    stamp = Stamp.load(_resolve_sidecar(args.target))
    if args.json:
        print(stamp.to_json(), end="")
        return 0

    c = stamp.code
    print(f"{stamp.run_id}  {stamp.function}")
    print(f"  created   {stamp.created_utc}")
    print(f"  commit    {(c.git_sha or 'unknown')[:12]} ({c.git_branch or '-'})"
          + (_c("  DIRTY", YELLOW) if c.dirty else ""))
    pkgs = "  ".join(f"{k}={v}" for k, v in stamp.environment.key_packages.items())
    print(f"  python    {stamp.environment.python}  {pkgs}")
    print(f"  params    {json.dumps(stamp.params, sort_keys=True)}")
    print("  inputs")
    for i in stamp.inputs:
        print(f"    {i.content_sha[:12]}  {i.bytes/1e6:8.1f} MB  {i.path}")
    o = stamp.output
    print(f"  output    {o.content_sha[:12]}  {o.bytes/1e6:8.1f} MB  {o.path}")
    peak = stamp.timing.peak_rss_mb
    peak_txt = f", peak {peak:.0f} MB" if peak else ""
    print(f"  timing    {stamp.timing.wall_s}s{peak_txt}")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    reports = scan(args.directory)
    if not reports:
        print(f"no stamps found under {args.directory}")
        return 0

    failed = 0
    for r in reports:
        ok = r.status is Status.REPRODUCED
        mark = _c("ok  ", GREEN) if ok else _c("FAIL", RED)
        print(f"{mark} {r.status.value:<16} {r.stamp.output.path}")
        for w in r.warnings:
            print(_c(f"       ! {w}", YELLOW))
        failed += 0 if ok else 1

    orphans = unstamped(args.directory)
    for p in orphans:
        print(_c(f"     no stamp: {p}", YELLOW))

    print()
    print(f"{len(reports) - failed}/{len(reports)} reproduced, "
          f"{len(orphans)} unstamped artifact(s)")
    # Hash-only sweep, so a failure here means an input or an output moved
    # on disk. That is worth failing CI over.
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="runstamp",
        description="Record how a number was made; prove it still holds.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify", help="re-check one artifact")
    v.add_argument("target", help="artifact path or its .runstamp.json")
    v.add_argument(
        "--no-rerun",
        action="store_true",
        help="hashes only; do not re-execute the analysis",
    )
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser("show", help="print a stamp in human form")
    s.add_argument("target")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_show)

    sc = sub.add_parser("scan", help="hash-only sweep of a directory (for CI)")
    sc.add_argument("directory", nargs="?", default="results")
    sc.set_defaults(func=cmd_scan)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
