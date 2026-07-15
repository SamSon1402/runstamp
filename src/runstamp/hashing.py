"""Content hashing for provenance stamps.

Two things matter here, and both are easy to get wrong in a way that
quietly destroys the tool's usefulness.

1.  **NetCDF/HDF5 containers are not byte-stable.** Write the same array
    twice and you get different bytes: HDF5 embeds creation timestamps in
    the superblock, and CF conventions encourage a ``history`` attribute
    recording when and how the file was written. Hashing the file bytes
    therefore reports "changed" on every rewrite, the team learns the tool
    cries wolf, and they stop reading it. So for datasets we hash the
    *content* -- coordinates, variable values, dtypes, shapes and the
    non-volatile attributes -- and not the container.

2.  **The fields are large and often lazy.** A month of ERA5 at 0.25 deg
    is ~400 MB, and analyses hand us dask-backed arrays. We never call
    ``.values`` on a whole array: we stream it block by block so peak
    memory stays at roughly one chunk. A numpy-backed array and its
    dask-backed twin must produce the same hash, or verification would
    depend on how the data happened to be loaded. There is a test for
    exactly that.

Algorithm choice: xxhash3-128, not SHA-256. This is an integrity check
against accident, not against an adversary -- nobody is crafting a
colliding ERA5 field to smuggle a wrong number past us. xxhash is roughly
an order of magnitude faster, and on multi-hundred-MB fields that is the
difference between hashing being free and hashing being the reason people
disable it.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import xxhash

#: Attributes that change on every write and say nothing about the data.
#: Including them would make every rewrite look like a data change.
VOLATILE_ATTRS = frozenset(
    {
        "history",
        "date_created",
        "date_modified",
        "creation_date",
        "uuid",
        "tracking_id",
        "NCO",
        "CDO",
        "nco_openmp_thread_number",
    }
)

_CHUNK = 8 * 1024 * 1024  # 8 MB reads; large enough to keep the disk busy


def _new() -> xxhash.xxh3_128:
    return xxhash.xxh3_128()


# ---------------------------------------------------------------------
# files
# ---------------------------------------------------------------------


def hash_file(path: str | Path) -> str:
    """Hash opaque bytes. Used for anything that isn't an xarray object."""
    h = _new()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------
# arrays
# ---------------------------------------------------------------------


def _is_dask(arr: Any) -> bool:
    # Duck-typed rather than importing dask: dask is an optional dependency
    # and importing it here would make it a hard one.
    return hasattr(arr, "dask") and hasattr(arr, "numblocks")


def _iter_slabs(arr: Any) -> Iterator[np.ndarray]:
    """Yield a dask array as contiguous C-order slabs.

    Subtle and worth spelling out, because the obvious implementation is
    wrong. You *cannot* walk the block grid and concatenate each block's
    bytes: a block spanning only part of a trailing axis holds its own rows
    contiguously, which is a different byte order from the same region of
    the full array. Only chunking along the **leading** axis yields blocks
    that are contiguous slabs of the whole.

    So rechunk to a single chunk on every axis but the first, then walk the
    first axis in order. Peak memory is one slab: for a month of ERA5 at
    0.25 deg that is one level's lat/lon grid, not the whole 400 MB field.

    The unit test that pins this down is ``test_dask_and_numpy_agree``,
    parameterised over leading-, trailing- and multi-axis chunking. It found
    this bug.
    """
    if arr.ndim == 0:
        yield np.asarray(arr.compute())
        return

    if arr.ndim > 1:
        arr = arr.rechunk({0: arr.chunks[0], **{i: -1 for i in range(1, arr.ndim)}})

    for i in range(arr.numblocks[0]):
        yield np.asarray(arr.blocks[i].compute())


def _update_with_array(h: xxhash.xxh3_128, arr: Any) -> None:
    """Feed an array's dtype, shape and values into the hash.

    dtype and shape are included because ``float32`` and ``float64``
    versions of the same numbers are not the same result, and a reshape is
    not a no-op for anyone downstream.
    """
    h.update(str(np.dtype(arr.dtype)).encode())
    h.update(str(tuple(arr.shape)).encode())

    if _is_dask(arr):
        for slab in _iter_slabs(arr):
            h.update(np.ascontiguousarray(slab).tobytes())
        return

    values = np.asarray(arr)
    # ascontiguousarray because a transposed view and its copy hold the same
    # numbers but different byte order, and we are hashing meaning, not
    # memory layout.
    h.update(np.ascontiguousarray(values).tobytes())


# ---------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------


def _normalise(v: Any) -> Any:
    """Collapse numpy scalar types to their Python equivalents.

    Necessary, and the reason is not obvious. A NetCDF round-trip changes
    the *type* of an attribute without changing its value: you write
    ``level_hpa=250`` as a Python ``int`` and read it back as
    ``np.int64(250)``. Canonicalising those two to different JSON would mean
    a dataset hashed in memory and the very same dataset hashed after being
    written and read back produce different hashes -- which would break the
    one property the whole tool rests on.

    Found by the example, not by a unit test. ``test_attrs_survive_a_type
    _changing_roundtrip`` now pins it.
    """
    if isinstance(v, np.generic):  # np.int64, np.float64, np.bool_, ...
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_normalise(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _normalise(x) for k, x in v.items()}
    return v


def _canonical(obj: Any) -> str:
    """Stable JSON for attrs and params.

    sort_keys because dict order must not change a hash; default=str so an
    exotic object in someone's params does not raise at the worst possible
    moment (the end of a four-hour run).
    """
    return json.dumps(
        _normalise(obj), sort_keys=True, separators=(",", ":"), default=str
    )


def _update_with_attrs(h: xxhash.xxh3_128, attrs: dict[str, Any]) -> None:
    kept = {k: v for k, v in sorted(attrs.items()) if k not in VOLATILE_ATTRS}
    h.update(_canonical(kept).encode())


def hash_dataset(ds: xr.Dataset | xr.DataArray) -> str:
    """Hash the content of an xarray object, ignoring container noise.

    Deterministic over: variable names, dims, dtypes, shapes, values,
    coordinate values, and non-volatile attributes. Not sensitive to: file
    format, compression, chunking, write timestamp, or whether the data was
    loaded eagerly or lazily.

    Known limitation: ``0.0`` and ``-0.0`` compare equal but hash
    differently, as do two NaNs with different payloads. Both are rare in
    reanalysis fields and the failure mode is a false "changed" rather than
    a missed change, which is the right way round for this tool.
    """
    if isinstance(ds, xr.DataArray):
        ds = ds.to_dataset(name=ds.name or "__unnamed__")

    h = _new()

    # Sorted so that variable insertion order -- which xarray does not
    # promise to preserve across round-trips -- cannot change the hash.
    for name in sorted(ds.coords):
        h.update(f"coord:{name}".encode())
        _update_with_array(h, ds.coords[name].variable.data)
        _update_with_attrs(h, dict(ds.coords[name].attrs))

    for name in sorted(ds.data_vars):
        var = ds[name].variable
        h.update(f"var:{name}".encode())
        h.update(_canonical(list(var.dims)).encode())
        _update_with_array(h, var.data)
        _update_with_attrs(h, dict(var.attrs))

    _update_with_attrs(h, dict(ds.attrs))
    return h.hexdigest()


def hash_path(path: str | Path) -> tuple[str, str]:
    """Hash a path, choosing the right strategy for what it is.

    Returns ``(content_sha, kind)`` where kind is "dataset" or "file".
    NetCDF and Zarr go through :func:`hash_dataset`; everything else is
    hashed as bytes.
    """
    p = Path(path)
    if p.suffix.lower() in {".nc", ".nc4", ".cdf"} or p.suffix.lower() == ".zarr":
        try:
            with xr.open_dataset(p) as ds:
                return hash_dataset(ds), "dataset"
        except Exception:
            # A file with a .nc suffix that xarray cannot open is still a
            # file. Hash the bytes rather than refusing to stamp the run.
            return hash_file(p), "file"
    return hash_file(p), "file"


def hash_params(params: dict[str, Any]) -> str:
    """Hash the bound arguments of a call."""
    return _new().hexdigest() if not params else _hash_text(_canonical(params))


def _hash_text(text: str) -> str:
    h = _new()
    h.update(text.encode())
    return h.hexdigest()
