"""Where the shared data and run output live.

The devcontainer bind-mounts the NFS stores at ``<project>/dataset`` and
``<project>/logs``. The project root is found by walking up from the working
directory to the first folder holding ``dataset/``, so scripts and notebooks
work from any subfolder. ``GEMS_DATA_ROOT`` / ``GEMS_LOGS_ROOT`` override
either location outright.
"""

from __future__ import annotations

import os
from pathlib import Path


def _project_root() -> Path:
    cwd = Path.cwd().resolve()
    for d in (cwd, *cwd.parents):
        if (d / "dataset").is_dir():
            return d
    return cwd


DATA_ROOT = Path(os.environ.get("GEMS_DATA_ROOT") or _project_root() / "dataset")
LOGS_ROOT = Path(os.environ.get("GEMS_LOGS_ROOT") or _project_root() / "logs")

# --- per-source roots, each with dynamic/ and static/ ----------------------
DK_ROOT = DATA_ROOT / "denmark_data"
GER_ROOT = DATA_ROOT / "GEMS-GER_data"
GROUNDWATER = DATA_ROOT / "groundwater"
HUS_ROOT = GROUNDWATER / "husum"
ODENSE_ROOT = GROUNDWATER / "odense"

# --- DK static tables -------------------------------------------------------
DK_STATIC_CSV = DK_ROOT / "static" / "static_features_dk.csv"
DK_LOCATIONS_CSV = DK_ROOT / "static" / "watsonc_locations.csv"

# --- weather ----------------------------------------------------------------
ERA5_DIR = DK_ROOT / "era5_dk"                  # yearly CDS daily statistics
ERA5_MONTHLY_DIR = DK_ROOT / "era5_dk_monthly"  # ARCO top-ups
ERA5_ZARR = DK_ROOT / "era5_dk.zarr"            # both, merged
ECMWF_FORECAST_DIR = DK_ROOT / "ecmwf_forecast"
