"""End-to-end: stamp a run, then verify it.

These use a real temp git repo, because the interesting behaviour -- dirty
worktree detection, repo-relative paths, re-import for the re-run -- only
exists inside one.

The analysis under test is defined at module level on purpose. Verification
re-imports the function by dotted path, so a closure defined inside a
fixture could never be re-run; ``test_closure_cannot_be_reverified`` pins
that limitation down rather than hiding it.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import xarray as xr

from runstamp import Stamp, StampError, record, sidecar_path_for
from runstamp.verify import Status, verify

pytest.importorskip("netCDF4")


# --- the analysis, written the way a real one would be ----------------
# No `root=`: paths resolve against the git repo root, which is the
# decorator's fallback. The fixture chdirs into a temp repo.


@record(inputs=["data/era5_250.nc"], output="results/issr_{threshold}.nc")
def issr_mask(threshold: float = 1.0) -> xr.Dataset:
    with xr.open_dataset("data/era5_250.nc") as ds:
        out = (ds.rhi >= threshold).astype("int8").to_dataset(name="issr").load()
    out.to_netcdf(f"results/issr_{threshold}.nc")
    return out


def _write_nc(ds: xr.Dataset, path) -> None:
    """Write, leaving no handle open on the target.

    netCDF4 refuses to reopen a path it already holds. This bites every test
    that reads a file and then tries to tamper with it.
    """
    ds.to_netcdf(path)
    ds.close()


def _read_detached(path) -> xr.Dataset:
    with xr.open_dataset(path) as ds:
        return ds.load().copy(deep=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.io"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "results").mkdir()

    ds = xr.Dataset(
        {"rhi": (("lat", "lon"), np.linspace(0.6, 1.3, 24).reshape(4, 6))},
        coords={"lat": [40, 45, 50, 55], "lon": [-5, 0, 5, 10, 15, 20]},
    )
    _write_nc(ds, tmp_path / "data" / "era5_250.nc")

    (tmp_path / "README.md").write_text("test repo\n")
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --- stamping ---------------------------------------------------------


def test_stamp_is_written_with_the_expected_shape(repo):
    issr_mask(threshold=1.0)

    side = sidecar_path_for(repo / "results" / "issr_1.0.nc")
    assert side.exists()

    stamp = Stamp.load(side)
    assert stamp.function.endswith("issr_mask")
    assert stamp.params == {"threshold": 1.0}  # defaults applied
    assert [i.path for i in stamp.inputs] == ["data/era5_250.nc"]
    assert stamp.inputs[0].kind == "dataset"
    assert stamp.output.kind == "dataset"
    assert stamp.code.dirty is False
    assert stamp.code.git_sha is not None
    assert stamp.timing.wall_s >= 0
    assert "numpy" in stamp.environment.key_packages


def test_output_path_template_uses_bound_params(repo):
    issr_mask(threshold=0.95)
    assert (repo / "results" / "issr_0.95.nc").exists()
    assert sidecar_path_for(repo / "results" / "issr_0.95.nc").exists()


def test_defaults_are_recorded_not_just_what_was_passed(repo):
    """A stamp recording only explicit args would change meaning when a
    default changes -- the silent drift this tool exists to catch."""
    issr_mask()
    stamp = Stamp.load(sidecar_path_for(repo / "results" / "issr_1.0.nc"))
    assert stamp.params == {"threshold": 1.0}


# --- verification -----------------------------------------------------


def test_verify_reproduces(repo):
    issr_mask(threshold=1.0)
    report = verify(sidecar_path_for(repo / "results" / "issr_1.0.nc"), root=repo)
    assert report.status is Status.REPRODUCED
    assert report.ok


def test_changed_input_short_circuits_before_rerunning(repo):
    """An input changed, so 'did it reproduce' is not a well-formed
    question. Say so rather than burn four hours of compute to find out."""
    issr_mask(threshold=1.0)

    ds = _read_detached(repo / "data" / "era5_250.nc")
    ds["rhi"] += 0.05
    _write_nc(ds, repo / "data" / "era5_250.nc")

    report = verify(sidecar_path_for(repo / "results" / "issr_1.0.nc"), root=repo)
    assert report.status is Status.INPUT_CHANGED
    assert not report.ok
    assert "input changed" in "\n".join(report.details)


def test_modified_output_is_detected(repo):
    issr_mask(threshold=1.0)
    out = repo / "results" / "issr_1.0.nc"

    tampered = _read_detached(out)
    tampered["issr"] += 1
    _write_nc(tampered, out)

    report = verify(sidecar_path_for(out), root=repo, rerun=False)
    assert report.status is Status.OUTPUT_MODIFIED


def test_missing_output_is_detected(repo):
    issr_mask(threshold=1.0)
    out = repo / "results" / "issr_1.0.nc"
    side = sidecar_path_for(out)
    out.unlink()

    report = verify(side, root=repo, rerun=False)
    assert report.status is Status.OUTPUT_MISSING


def test_dirty_worktree_is_recorded_as_a_warning_not_a_failure(repo):
    (repo / "README.md").write_text("edited, not committed\n")
    issr_mask(threshold=1.0)

    side = sidecar_path_for(repo / "results" / "issr_1.0.nc")
    stamp = Stamp.load(side)
    assert stamp.code.dirty is True
    assert stamp.code.diff_sha is not None

    report = verify(side, root=repo)
    # It still reproduces -- the code just cannot be recovered from git.
    assert report.status is Status.REPRODUCED
    assert any("dirty" in w for w in report.warnings)


def test_closure_cannot_be_reverified(repo):
    """A deliberate limitation, pinned down so it cannot regress silently.

    Verification re-imports by dotted path, so an analysis defined inside
    another function has no importable name. Hashes are still checked; only
    the re-run is impossible, and the report says exactly that instead of
    claiming success.
    """

    @record(inputs=["data/era5_250.nc"], output="results/local.nc")
    def local_analysis() -> xr.Dataset:
        with xr.open_dataset("data/era5_250.nc") as ds:
            out = (ds.rhi * 2).to_dataset(name="x").load()
        out.to_netcdf("results/local.nc")
        return out

    local_analysis()
    report = verify(sidecar_path_for(repo / "results" / "local.nc"), root=repo)
    assert report.status is Status.UNRESOLVABLE
    assert "cannot import" in "\n".join(report.details)


# --- refusing to lie --------------------------------------------------


def test_input_glob_matching_nothing_is_an_error(repo):
    """Better to refuse than to write a stamp claiming no inputs."""

    @record(inputs=["data/does_not_exist_*.nc"], output="results/x.nc")
    def bad() -> xr.Dataset:  # pragma: no cover - must not be reached
        raise AssertionError("should never run")

    with pytest.raises(StampError, match="matched no files"):
        bad()


def test_analysis_errors_are_not_swallowed(repo):
    @record(inputs=["data/era5_250.nc"], output="results/x.nc")
    def boom() -> xr.Dataset:
        raise ValueError("physics went wrong")

    with pytest.raises(ValueError, match="physics went wrong"):
        boom()
    # No sidecar for a run that never finished.
    assert not sidecar_path_for(repo / "results" / "x.nc").exists()
