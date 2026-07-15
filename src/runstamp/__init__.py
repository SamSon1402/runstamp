"""runstamp -- provenance sidecars for scientific analyses.

Add one line above an analysis. It records what code ran, which data went
in, what settings were used and what came out, into a JSON file next to the
result. Later, one command re-runs it and checks the answer still holds.

    from runstamp import record

    @record(inputs=["data/era5/*.nc"], output="results/ef_{level_hpa}.nc")
    def energy_forcing(level_hpa: int = 250) -> xr.Dataset:
        ...

    $ runstamp verify results/ef_250.nc
"""

from .models import SIDECAR_SUFFIX, Stamp, sidecar_path_for
from .record import StampError, __version__, record
from .verify import Report, Status, scan, unstamped, verify

__all__ = [
    "record",
    "verify",
    "scan",
    "unstamped",
    "Stamp",
    "Report",
    "Status",
    "StampError",
    "sidecar_path_for",
    "SIDECAR_SUFFIX",
    "__version__",
]
