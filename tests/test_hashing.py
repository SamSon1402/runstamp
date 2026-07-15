"""Tests for the part that has to be right.

If hashing is wrong, every stamp is wrong and the tool is worse than
nothing -- it is confidently wrong. These are the properties that matter.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from runstamp.hashing import hash_dataset, hash_file, hash_path


def _field(seed: int = 0, value: float | None = None) -> xr.Dataset:
    rng = np.random.default_rng(seed)
    data = rng.random((3, 8, 12)) if value is None else np.full((3, 8, 12), value)
    return xr.Dataset(
        {"rhi": (("level", "lat", "lon"), data)},
        coords={
            "level": [200, 250, 300],
            "lat": np.linspace(40, 60, 8),
            "lon": np.linspace(-10, 20, 12),
        },
        attrs={"title": "test field", "Conventions": "CF-1.8"},
    )


def test_identical_content_hashes_identically():
    assert hash_dataset(_field(1)) == hash_dataset(_field(1))


def test_different_values_hash_differently():
    assert hash_dataset(_field(1)) != hash_dataset(_field(2))


def test_volatile_attrs_are_ignored():
    """A rewrite must not look like a data change.

    NetCDF writers stamp `history` and `date_created` on every write. If
    those changed the hash, the tool would report a change every time
    anyone touched a file, and people would stop believing it.
    """
    a = _field(1)
    b = _field(1)
    b.attrs["history"] = "2026-07-15 12:00:00 written by nco"
    b.attrs["date_created"] = "2026-07-15T12:00:00Z"
    assert hash_dataset(a) == hash_dataset(b)


def test_meaningful_attrs_are_not_ignored():
    a = _field(1)
    b = _field(1)
    b.attrs["Conventions"] = "CF-1.10"
    assert hash_dataset(a) != hash_dataset(b)


def test_dtype_is_part_of_the_hash():
    a = _field(1, value=1.0)
    b = a.astype("float32")
    assert hash_dataset(a) != hash_dataset(b)


def test_coords_are_part_of_the_hash():
    a = _field(1)
    b = _field(1).assign_coords(level=[201, 250, 300])
    assert hash_dataset(a) != hash_dataset(b)


def test_variable_order_does_not_matter():
    """xarray does not promise to preserve insertion order across a
    round-trip, so the hash must not depend on it."""
    base = _field(1)
    a = base.assign(temp=base.rhi * 2)
    b = xr.Dataset(
        {"temp": a.temp, "rhi": a.rhi}, coords=a.coords, attrs=a.attrs
    )
    assert hash_dataset(a) == hash_dataset(b)


@pytest.mark.parametrize("chunks", [{"level": 1}, {"lat": 4, "lon": 6}, {"lon": 3}])
def test_dask_and_numpy_agree(chunks):
    """The single most important test in the package.

    Analyses hand us dask-backed arrays; verification may load the same data
    eagerly. If the hash depended on chunking, verification would fail for
    reasons that have nothing to do with the science, and the tool would be
    untrustworthy in exactly the situation it exists for.
    """
    pytest.importorskip("dask")
    eager = _field(3)
    lazy = eager.chunk(chunks)
    assert lazy.rhi.chunks is not None  # guard: we really are testing dask
    assert hash_dataset(lazy) == hash_dataset(eager)


def test_transposed_view_hashes_as_its_own_content():
    """We hash meaning, not memory layout -- but a transpose changes the
    shape, and that IS a different result for anyone downstream."""
    a = _field(1)
    b = a.transpose("lon", "lat", "level")
    assert hash_dataset(a) != hash_dataset(b)


def test_netcdf_roundtrip_is_stable(tmp_path):
    """Write, read, hash -- must match the in-memory hash.

    This is the property that byte-hashing the file would fail: HDF5 embeds
    a creation timestamp, so the same Dataset written twice produces two
    different files.
    """
    pytest.importorskip("netCDF4")
    ds = _field(5)
    p1, p2 = tmp_path / "a.nc", tmp_path / "b.nc"
    ds.to_netcdf(p1)
    ds.to_netcdf(p2)

    assert hash_path(p1)[0] == hash_path(p2)[0] == hash_dataset(ds)
    # ... and the demonstration of why we do not hash bytes:
    if hash_file(p1) == hash_file(p2):
        pytest.skip("this HDF5 build happens to be byte-stable; the point stands")


def test_hash_path_reports_kind(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("not a dataset")
    assert hash_path(p)[1] == "file"


def test_attrs_survive_a_type_changing_roundtrip(tmp_path):
    """Regression: a NetCDF round-trip changes attribute *types*.

    Write `level_hpa=250` as a Python int, read it back as np.int64. The
    value is identical and the hash must be too, or every stamp written
    from an in-memory Dataset would fail to verify against its own file on
    disk. This escaped the original tests because the fixture's attrs were
    all strings; the example caught it.
    """
    pytest.importorskip("netCDF4")
    ds = _field(7)
    ds.attrs.update(level_hpa=250, rhi_threshold=1.0, aircraft=["A319", "A320"])

    p = tmp_path / "attrs.nc"
    ds.to_netcdf(p)
    with xr.open_dataset(p) as back:
        assert isinstance(back.attrs["level_hpa"], np.integer)  # the trap
        assert hash_dataset(back) == hash_dataset(ds)


def test_numpy_scalars_in_params_hash_as_their_values():
    from runstamp.hashing import hash_params

    assert hash_params({"level": np.int64(250)}) == hash_params({"level": 250})
    assert hash_params({"t": np.float64(1.0)}) == hash_params({"t": 1.0})
