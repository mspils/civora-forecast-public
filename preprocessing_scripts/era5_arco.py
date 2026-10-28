"""Monthly ERA5 daily statistics from ARCO-ERA5 (Google Cloud, public Zarr).

The same ERA5 as ``era5_download.py`` fetches from CDS, without the CDS queue:
one month of all 13 variables over the Danish bbox takes ~3 min instead of
hours. Needs the ``alternative-sources`` extra (gcsfs, zarr); no credentials.

    python preprocessing_scripts/era5_arco.py 2026-08-01 2026-09-30
    python preprocessing_scripts/era5_arco.py 2026-08-01 2026-09-30 --dry-run

Writes ``era5_YYYYMM_<variable>_<stat>.nc`` to ``era5_dk_monthly/``, in the
format of the CDS daily-statistics files: same short names (tp, t2m, ...),
units, grid and ``valid_time`` axis. A separate directory on purpose -- civica
and thresholds glob ``era5_dk/era5_*_<var>.nc`` and would double-count
overlapping months. ``extract_era5_to_stations.load_era5`` merges both, the
monthly files winning where they overlap.

AGGREGATION, verified against the CDS files on 2026-07-15/16, all 13
variables: ARCO stores hourly values; CDS ``daily_mean/max/min`` equal the
statistic over hours 00..23 of the UTC day (to float32 rounding, <= 4e-7
relative), and ``daily_sum`` equals the sum over hours 01..24 (bit for bit):
an hourly accumulation is stamped with the END of its hour, so the 00 UTC
value belongs to the previous day.

WHY THE COST IS WHAT IT IS: every Zarr chunk holds one hour of the whole globe
(~1.8 MB), so a small bbox still reads the full chunk. ~2.5 GB and ~3 min per
month for 13 variables -- right for topping up recent weeks, wasteful for
decades of history (use CDS for that).

ERA5T: the store runs ~6 days behind real time with preliminary ERA5T data
(``valid_time_stop_era5t``); final ERA5 follows ~2-3 months later
(``valid_time_stop``). A month file holding ERA5T days is re-fetched once
those days are final.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

try:  # script is run both as a module and directly from the repo root
    from .era5_download import _DEFAULT_CONFIG, _DOWNLOAD_SPECS
except ImportError:
    from era5_download import _DEFAULT_CONFIG, _DOWNLOAD_SPECS

logger = logging.getLogger(__name__)

ARCO_STORE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
MONTHLY_DIR = Path("dataset/denmark_data/era5_dk_monthly")

_REDUCE = {"mean": "mean", "max": "max", "min": "min", "sum": "sum"}


def open_store() -> xr.Dataset:
    return xr.open_zarr(ARCO_STORE, chunks=None, storage_options={"token": "anon"},
                        consolidated=True)


def available_days(store: xr.Dataset) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(last final day, last day with data incl. ERA5T). A day's sum needs
    hour 00 of the next day, so the last complete day is one before the
    store's stop date."""
    final = pd.Timestamp(store.attrs["valid_time_stop"]).normalize() - pd.Timedelta(days=1)
    era5t = pd.Timestamp(store.attrs["valid_time_stop_era5t"]).normalize() - pd.Timedelta(days=1)
    return final, era5t


def target_path(data_dir: Path, month: pd.Period, variable: str, suffix: str) -> Path:
    return data_dir / f"era5_{month.strftime('%Y%m')}_{variable}_{suffix}.nc"


def _is_stale(target: Path, month: pd.Period, final: pd.Timestamp,
              era5t: pd.Timestamp) -> bool:
    """Missing days the store now has, or ERA5T days that are final now."""
    with xr.open_dataset(target) as ds:
        last = pd.Timestamp(ds["valid_time"].values.max()).normalize()
        final_until = pd.Timestamp(ds.attrs.get("final_until", "1900-01-01"))
    want = min(month.end_time.normalize(), era5t)
    return last < want or (final_until < last <= final)


def daily_month(store: xr.Dataset, variable: str, suffixes: list[str], month: pd.Period,
                last_day: pd.Timestamp, bbox: dict) -> dict[str, xr.Dataset]:
    """One month of daily statistics for one variable, per requested suffix."""
    first = month.start_time.normalize()
    last = min(month.end_time.normalize(), last_day)
    area = dict(latitude=slice(bbox["north"], bbox["south"]),
                longitude=slice(bbox["west"], bbox["east"]))
    accumulated = suffixes == ["sum"]
    # Accumulations: hours 01..24, shifted back one hour so each lands on its
    # own UTC day. Everything else: hours 00..23.
    lo = first + pd.Timedelta(hours=1 if accumulated else 0)
    hi = last + pd.Timedelta(hours=24 if accumulated else 23)
    da = store[variable].sel(time=slice(lo, hi), **area).load()
    if accumulated:
        da = da.assign_coords(time=da["time"] - np.timedelta64(1, "h"))
    short = da.attrs.get("short_name", variable)
    out = {}
    for suffix in suffixes:
        daily = getattr(da.resample(time="1D"), _REDUCE[suffix])()
        daily = daily.rename(time="valid_time").rename(short)
        daily = daily.assign_coords(latitude=daily.latitude.astype("float64"),
                                    longitude=daily.longitude.astype("float64"))
        daily.attrs = {k: v for k, v in da.attrs.items() if k in ("units", "long_name", "short_name")}
        out[suffix] = daily.to_dataset()
    return out


def download_era5_arco(start, end, data_dir: Path = MONTHLY_DIR, bbox: dict | None = None,
                       threads: int = 16, dry_run: bool = False) -> list[str]:
    """Write monthly files for every month overlapping [start, end] (capped
    at what the store has). Existing, up-to-date files are skipped. Returns
    the file names written (or, with *dry_run*, that would be)."""
    if bbox is None:
        with _DEFAULT_CONFIG.open(encoding="utf-8") as f:
            bbox = yaml.safe_load(f)["bbox"]
    store = open_store()
    final, era5t = available_days(store)
    end = min(pd.Timestamp(end), era5t)
    months = pd.period_range(pd.Timestamp(start), end, freq="M")

    by_var: dict[str, list[str]] = {}
    for var, _stat, suffix in _DOWNLOAD_SPECS:
        by_var.setdefault(var, []).append(suffix)

    todo = []
    for month in months:
        for var, suffixes in by_var.items():
            stale = [s for s in suffixes
                     if not target_path(data_dir, month, var, s).exists()
                     or _is_stale(target_path(data_dir, month, var, s), month, final, era5t)]
            if stale:
                todo.append((month, var, suffixes))
    names = [target_path(data_dir, m, v, s).name for m, v, ss in todo for s in ss]
    if dry_run or not todo:
        return names

    data_dir.mkdir(parents=True, exist_ok=True)
    # Reads run in parallel; HDF5 writes must not.
    write_lock = threading.Lock()

    def work(month, var, suffixes):
        daily = daily_month(store, var, suffixes, month, era5t, bbox)
        for suffix, ds in daily.items():
            last = pd.Timestamp(ds["valid_time"].values.max())
            ds.attrs.update(source=ARCO_STORE,
                            final_until=str(min(final, last).date()),
                            aggregation="hours 01..24 shifted -1h" if suffix == "sum"
                            else "hours 00..23")
            target = target_path(data_dir, month, var, suffix)
            partial = target.with_name(target.name + ".part")
            with write_lock:
                ds.to_netcdf(partial)
            os.replace(partial, target)
        return f"{month} {var}"

    with ThreadPoolExecutor(max_workers=threads) as ex:
        futures = [ex.submit(work, *t) for t in todo]
        for f in as_completed(futures):
            logger.info("ARCO saved: %s", f.result())
    return names


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("start", help="first day, e.g. 2026-08-01")
    p.add_argument("end", help="last day (capped at the store's newest data)")
    p.add_argument("--out", type=Path, default=MONTHLY_DIR)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    written = download_era5_arco(a.start, a.end, a.out, threads=a.threads, dry_run=a.dry_run)
    print(f"{len(written)} file(s) {'to write' if a.dry_run else 'written'}")
