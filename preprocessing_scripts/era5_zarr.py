"""One appendable Zarr store of the Danish ERA5 daily statistics.

    python preprocessing_scripts/era5_zarr.py build     # once, from the netcdf files
    python preprocessing_scripts/era5_zarr.py sync      # after new downloads

A DERIVED copy of the netcdf files in ``era5_dk/`` (CDS, yearly) and
``era5_dk_monthly/`` (ARCO, monthly) -- those stay the source and are what the
training pipeline reads. The store holds exactly what ``load_era5`` returns for
the two directories, as one dataset with one variable per file stem
(``total_precipitation_sum``, ``2m_temperature_mean``, ...), dims
(valid_time, latitude, longitude).

Why: ``load_era5`` opens ~380 files on every call (~3.5 s) before reading
anything; the store opens once. The whole grid is small (15 x 31 cells,
~250 MB uncompressed for 2005-2026), so chunks span the full grid and 730
days: one point's full history is 11 chunk reads per variable, and a sync
rewrites at most two chunks per variable.

``sync`` re-reads only the netcdf files covering the last ``revise_days``
before the store's end (ERA5T is replaced by final ERA5 ~2-3 months later),
rewrites that stretch in place and appends the new days. Single writer only:
nothing in the store is transactional.

``open_era5`` returns the same ``{name: DataArray}`` dict as ``load_era5``,
so readers switch with one line.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import xarray as xr

try:  # script is run both as a module and directly from the repo root
    from .era5_arco import MONTHLY_DIR
    from .extract_era5_to_stations import ERA5_DIR, load_era5
except ImportError:
    from era5_arco import MONTHLY_DIR
    from extract_era5_to_stations import ERA5_DIR, load_era5

ZARR_PATH = Path("dataset/denmark_data/era5_dk.zarr")
DIRS = (ERA5_DIR, MONTHLY_DIR)
TIME_CHUNK = 730
REVISE_DAYS = 100


def _dataset(era5: dict[str, xr.DataArray]) -> xr.Dataset:
    ds = xr.Dataset({name: da.drop_vars([c for c in da.coords if c not in da.dims])
                     for name, da in era5.items()})
    ds = ds.assign_coords(latitude=ds.latitude.astype("float64"),
                          longitude=ds.longitude.astype("float64"))
    return ds.sortby("valid_time")


def _encoding(ds: xr.Dataset) -> dict:
    return {v: {"chunks": (TIME_CHUNK, ds.sizes["latitude"], ds.sizes["longitude"]),
                "dtype": "float32"} for v in ds.data_vars}


def build(path: Path = ZARR_PATH, dirs=DIRS) -> str:
    """Write the store from scratch (to a temporary path, swapped in at the
    end, so a failed build leaves the old store usable)."""
    ds = _dataset(load_era5(*dirs)).load()
    tmp = path.with_name(path.name + ".building")
    shutil.rmtree(tmp, ignore_errors=True)
    ds.to_zarr(tmp, mode="w", encoding=_encoding(ds), consolidated=True)
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)
    t = pd.DatetimeIndex(ds.valid_time.values)
    return f"built: {len(ds.data_vars)} variables, {t.min().date()} .. {t.max().date()}"


def sync(path: Path = ZARR_PATH, dirs=DIRS, revise_days: int = REVISE_DAYS) -> str:
    """Bring the store up to the netcdf files: rewrite the last *revise_days*
    in place, append what is new. Builds the store if it does not exist."""
    if not path.exists():
        return build(path, dirs)
    with xr.open_zarr(path, chunks=None) as store:
        times = pd.DatetimeIndex(store.valid_time.values)
        names = set(store.data_vars)
    since = times.max() - pd.Timedelta(days=revise_days)
    new = _dataset(load_era5(*dirs, since=since)).sel(valid_time=slice(since, None)).load()
    if set(new.data_vars) != names:
        return build(path, dirs)          # a variable was added or removed: start over
    overlap = new.sel(valid_time=slice(None, times.max()))
    fresh = new.sel(valid_time=slice(times.max() + pd.Timedelta(days=1), None))
    if len(overlap.valid_time):
        i0 = times.get_loc(pd.Timestamp(overlap.valid_time.values[0]))
        i1 = i0 + len(overlap.valid_time)
        if not (times[i0:i1] == pd.DatetimeIndex(overlap.valid_time.values)).all():
            return build(path, dirs)      # gaps in either: rewriting in place would misalign
        overlap.drop_vars(["latitude", "longitude"]).to_zarr(
            path, region={"valid_time": slice(i0, i1)}, consolidated=True)
    if len(fresh.valid_time):
        expected = pd.date_range(times.max() + pd.Timedelta(days=1), periods=len(fresh.valid_time))
        if not (pd.DatetimeIndex(fresh.valid_time.values) == expected).all():
            return build(path, dirs)
        fresh.to_zarr(path, append_dim="valid_time", consolidated=True)
    end = pd.Timestamp(new.valid_time.values.max()).date() if len(new.valid_time) else times.max().date()
    return f"synced: rewrote {len(overlap.valid_time)} day(s), appended {len(fresh.valid_time)}; ends {end}"


def open_era5(path: Path = ZARR_PATH) -> dict[str, xr.DataArray]:
    """The store as ``{name: DataArray}``, like ``load_era5``. Lazy: a point
    selection reads only its chunks."""
    ds = xr.open_zarr(path, chunks=None, consolidated=True)
    return {name: ds[name] for name in ds.data_vars}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["build", "sync"])
    p.add_argument("--path", type=Path, default=ZARR_PATH)
    a = p.parse_args()
    print(build(a.path) if a.action == "build" else sync(a.path))
