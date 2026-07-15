"""What adopting this actually looks like.

The only change to an existing analysis is the decorator. Same function,
same signature, same way of running it. That is the entire adoption cost,
and it is deliberate: a tool the science team has to work around is a tool
that records nothing.

    $ python examples/energy_forcing.py
    $ runstamp show results/ef_250.nc
    $ runstamp verify results/ef_250.nc
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from runstamp import record

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "examples" / "data"
RESULTS = ROOT / "examples" / "results"


def _synthetic_era5(path: Path) -> None:
    """Stand-in for a real ERA5 slice, so the example runs anywhere.

    Same shape as the real thing (level, lat, lon), just small and fake.
    """
    rng = np.random.default_rng(42)
    lat = np.arange(30, 72.25, 1.0)
    lon = np.arange(-25, 45.25, 1.0)
    level = np.array([200, 250, 300])
    rhi = 0.65 + rng.random((level.size, lat.size, lon.size)) * 0.55
    temp = 210 + rng.random((level.size, lat.size, lon.size)) * 25

    ds = xr.Dataset(
        {
            "rhi": (("level", "latitude", "longitude"), rhi),
            "t": (("level", "latitude", "longitude"), temp),
        },
        coords={"level": level, "latitude": lat, "longitude": lon},
        attrs={"Conventions": "CF-1.8", "source": "synthetic, for the example"},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path)


@record(
    inputs=["examples/data/era5_*.nc"],
    output="examples/results/ef_{level_hpa}.nc",
    root=ROOT,
)
def energy_forcing(level_hpa: int = 250, rhi_threshold: float = 1.0) -> xr.Dataset:
    """Toy stand-in for a contrail energy-forcing calculation.

    The physics here is nonsense on purpose -- what matters is the shape of
    the thing: open a big lazy field, do gridded work, write a NetCDF.
    """
    ds = xr.open_mfdataset(str(DATA / "era5_*.nc"), combine="by_coords")

    at_level = ds.sel(level=level_hpa)
    issr = at_level.rhi >= rhi_threshold           # ice-supersaturated regions
    ef = (issr * (233.0 - at_level.t).clip(min=0) * 1.7e11).rename("ef")

    out = ef.to_dataset()
    out.attrs.update(
        Conventions="CF-1.8",
        level_hpa=level_hpa,
        rhi_threshold=rhi_threshold,
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(RESULTS / f"ef_{level_hpa}.nc")
    return out


if __name__ == "__main__":
    src = DATA / "era5_2026-01.nc"
    if not src.exists():
        _synthetic_era5(src)

    ds = energy_forcing(level_hpa=250)
    print(f"wrote {RESULTS / 'ef_250.nc'}  total EF = {float(ds.ef.sum()):.3e}")
    print(f"stamp: {RESULTS / 'ef_250.nc'}.runstamp.json")
    print("\nnow try:  runstamp verify examples/results/ef_250.nc")
