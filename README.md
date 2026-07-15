# runstamp

Record how a number was made. Prove it still holds.

```python
from runstamp import record

@record(inputs=["data/era5/*.nc"], output="results/ef_{level_hpa}.nc")
def energy_forcing(level_hpa: int = 250) -> xr.Dataset:
    ...          # unchanged
```

```console
$ runstamp verify results/ef_250.nc
REPRODUCED       results/ef_250.nc
```

---

## What it does

Add one line above an analysis. It records what code ran, which data files
went in, what settings were used and what came out — into a small JSON file
saved next to the result. Later, one command re-runs it and checks the
answer still comes out the same.

## The problem it solves

Klima sells a number an airline is willing to trust. When someone asks in
six months how you got to 2,000 tonnes, the answer can't be hunting for the
right notebook and hoping the data file hasn't changed since. That trail
usually lives in people's heads.

This turns it into a command anyone can run — you next week, a new hire next
year, or a partner checking your work.

## Install

```console
$ uv pip install -e ".[dev]"
$ pytest
$ python examples/energy_forcing.py
$ runstamp show examples/results/ef_250.nc
```

## The sidecar

Plain JSON, written next to the output as `<output>.runstamp.json`:

```json
{
  "schema": "1",
  "runstamp_version": "0.3.1",
  "run_id": "rs-8f2a1c",
  "created_utc": "2026-07-14T06:12:44Z",
  "function": "klima.contrail.energy_forcing",
  "code": {
    "git_sha": "a1f9c2e4b8d7...",
    "git_branch": "main",
    "dirty": false,
    "diff_sha": null
  },
  "inputs": [
    { "path": "data/era5/2026-01_250hPa.nc",
      "content_sha": "9c1f4ab2...", "bytes": 412334912, "kind": "dataset" }
  ],
  "params": { "level_hpa": 250, "rhi_threshold": 1.0 },
  "environment": {
    "python": "3.12.4",
    "platform": "Linux-x86_64",
    "lock_sha": "e7d1a9f4...",
    "lock_file": "uv.lock",
    "key_packages": { "numpy": "2.0.1", "xarray": "2024.6.0", "dask": "2024.6.2" }
  },
  "output": {
    "path": "results/ef_250.nc",
    "content_sha": "b7e0c391...", "bytes": 88129536, "kind": "dataset"
  },
  "timing": { "wall_s": 412.8, "peak_rss_mb": 3820.0 }
}
```

It's JSON on purpose. If this tool is abandoned in two years, every sidecar
ever written is still readable in a text editor. A provenance format that
needs its own tool to be read hasn't solved the problem it claims to.

## CLI

```console
$ runstamp show   results/ef_250.nc      # human-readable stamp
$ runstamp verify results/ef_250.nc      # re-run and compare
$ runstamp verify results/ef_250.nc --no-rerun   # hashes only, fast
$ runstamp scan   results/               # sweep a directory, for CI
```

Exit codes: `0` reproduced, `1` did not, `2` bad usage. Warnings (dirty
worktree, numpy bumped) don't fail the build — a tool that blocks merges
over a patch bump gets switched off in a week, and then it catches nothing.

---

## Design notes

The parts that were actually hard.

**Hashing dataset content, not file bytes.** NetCDF/HDF5 containers aren't
byte-stable: HDF5 embeds creation timestamps, and CF conventions encourage a
`history` attribute recording when the file was written. Write the same array
twice, get two different files. Byte-hashing would report "changed" on every
rewrite, the team would learn the tool cries wolf, and they'd stop reading
it. So `hash_dataset` hashes coords, values, dtypes, shapes and the
non-volatile attrs. `VOLATILE_ATTRS` is the ignore list.

**Dask and numpy must agree.** Analyses hand us lazy arrays; verification may
load eagerly. If the hash depended on chunking, verification would fail for
reasons unrelated to the science — in exactly the situation the tool exists
for. Blocks are streamed in a deterministic C order so peak memory stays at
one chunk and the result doesn't depend on the scheduler.
`test_dask_and_numpy_agree` is the most important test here.

**xxhash3-128, not SHA-256.** This is an integrity check against accident,
not an adversary — nobody is crafting a colliding ERA5 field to smuggle a
wrong number past us. xxhash is ~an order of magnitude faster, and on
400 MB fields that's the difference between hashing being free and hashing
being the reason someone disables it.

**Inputs hashed before the call.** An analysis that overwrites one of its own
inputs is rare but real. Hashing afterwards would record the wrong thing with
total confidence.

**A glob matching nothing raises.** The alternative is a stamp that
cheerfully claims an analysis had no inputs — worse than no stamp, because
it's a confident lie in a file whose whole purpose is to be trusted.

**Verify unwraps before re-running.** Re-running a decorated function would
write a new stamp over the one being verified. `inspect.unwrap` gets the raw
function back.

**A dirty worktree warns, it doesn't fail.** The run still happened and the
output is still real. We record a hash of `git diff HEAD` so a later check
can tell "the same uncommitted state" from "some other uncommitted state".
It doesn't make the run reproducible — nothing can, that code was never
committed — but it's the honest thing to record.

**Stamping never blocks the analysis.** Missing git, no repo, unknown
platform: you still get a stamp, it just says the code provenance is unknown.
Refusing to stamp would only teach people to bypass the tool.

## Why not DVC / MLflow?

They do far more, and that's the problem. Their value is in adoption by a
team that restructures work around them. This is ~700 lines that a science
team adopts without changing how they work, understands what a NetCDF file
and a pressure level are, and can be read end to end in one sitting. If the
team later wants full pipeline versioning, DVC is the right answer and the
sidecars are trivially convertible.

## Not built yet

Honest list, roughly in priority order:

- **Remote inputs** (`s3://`, CDS request objects). Currently local paths
  only. The `InputRef.kind` field exists so this can be added without a
  schema break.
- **Concurrency.** Two processes stamping the same output will race on the
  sidecar. Needs a `filelock` around the atomic write.
- **Zarr stores** are routed to `hash_dataset` by suffix, but the directory
  case isn't covered by tests.
- **`runstamp diff a.nc b.nc`** — show where two runs of the same function
  diverged. This is the obvious next command and the one people would ask for
  first.
- **Sidecar chaining.** When an input is itself a stamped output, the graph
  is implicit; walking it would give full lineage for free.

---

Built as a work sample for the Klima Backend Software Engineer role.
Sameer Mohammad · samson1402.github.io
