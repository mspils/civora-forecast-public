"""Download ERA5 daily statistics, one CDS request per (variable, statistic).

All data comes from ``derived-era5-single-levels-daily-statistics``.
Each request downloads a single variable for a full year.  Files are named:

    era5_{year}_{variable}_{stat}.nc

where ``stat`` is one of ``mean``, ``max``, ``min``, or ``sum``.

Already-present files are skipped.  Up to ``max_parallel`` requests run
concurrently.

``era5_to_daily`` and ``extract_era5_point`` are exported so notebooks can
import them without duplicating logic.

Usage:
    python -m gwl_data.era5_download [config.yaml]
"""

import argparse
import logging
import os
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from dotenv import load_dotenv
from ecmwf.datastores import Client

load_dotenv(".env")

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).parent / "configs" / "era5.yaml"

# ---------------------------------------------------------------------------
# Variable lists and statistic mapping
# ---------------------------------------------------------------------------

ERA5_DAILY_COLLECTION = "derived-era5-single-levels-daily-statistics"

# Temperature vars: downloaded for mean, max, and min
ERA5_TEMP_VARS: list[str] = [
    "2m_temperature",
    "2m_dewpoint_temperature",
]

# State variables: daily mean only
ERA5_STATE_VARS: list[str] = [
    "volumetric_soil_water_layer_1",
    "soil_temperature_level_1",
    "snow_depth",
]

# Flux / accumulation variables: daily sum
ERA5_ACCUM_VARS: list[str] = [
    "total_precipitation",
    "evaporation",
    "potential_evaporation",
    "runoff",
    "surface_runoff",
    "sub_surface_runoff",
    "snowfall",
    "snowmelt",
]

# (variable long name, cds_statistic, file suffix) triples to download
_DOWNLOAD_SPECS: list[tuple[str, str, str]] = (
    [(v, "daily_mean",    "mean") for v in ERA5_TEMP_VARS]
    + [(v, "daily_maximum", "max")  for v in ERA5_TEMP_VARS]
    + [(v, "daily_minimum", "min")  for v in ERA5_TEMP_VARS]
    + [(v, "daily_mean",    "mean") for v in ERA5_STATE_VARS]
    + [(v, "daily_sum",     "sum")  for v in ERA5_ACCUM_VARS]
)

_STATISTIC_TO_SUFFIX: dict[str, str] = {
    "daily_mean":    "mean",
    "daily_maximum": "max",
    "daily_minimum": "min",
    "daily_sum":     "sum",
}

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ERA5 daily statistics (one request per variable)."
    )
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the download config (default: gwl_data/configs/era5.yaml)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Request builder
# ---------------------------------------------------------------------------


def build_request(year: int, bbox: dict, variable: str, statistic: str) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": [variable],
        "daily_statistic": statistic,
        "year": str(year),
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time_zone": "utc+00:00",
        "area": [bbox["north"], bbox["west"], bbox["south"], bbox["east"]],
        "data_format": "netcdf",
        "download_format": "unarchived",
    }


# ---------------------------------------------------------------------------
# CDS job-status helpers
# ---------------------------------------------------------------------------

# Key used to track jobs: (year, variable_long_name, cds_statistic)
_JobKey = tuple[str, str, str]


def _pairs_from_request(req: dict) -> set[_JobKey]:
    """Extract (year, variable, statistic) triples from a stored request dict."""
    year = str(req.get("year", ""))
    statistic = str(req.get("daily_statistic", ""))
    return {(year, str(var), statistic) for var in req.get("variable", [])}


def _get_in_progress(client: Client) -> dict[_JobKey, Any]:
    in_progress: dict[_JobKey, Any] = {}
    for status in ("accepted", "running"):
        page = client.get_jobs(status=status)
        while page is not None:
            for rid in page.request_ids:
                try:
                    remote = client.get_remote(rid)
                    for key in _pairs_from_request(remote.request):
                        in_progress[key] = remote
                except Exception:  # noqa: BLE001
                    logger.debug("Could not retrieve job %s, skipping.", rid)
            page = page.next
    return in_progress


def _get_successful(client: Client) -> dict[_JobKey, Any]:
    successful: dict[_JobKey, Any] = {}
    page = client.get_jobs(status="successful")
    while page is not None:
        for rid in page.request_ids:
            try:
                remote = client.get_remote(rid)
                for key in _pairs_from_request(remote.request):
                    successful[key] = remote
            except Exception:  # noqa: BLE001
                logger.debug("Could not retrieve job %s, skipping.", rid)
        page = page.next
    return successful


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def _delete_job(remote: Any, label: str) -> None:
    try:
        remote.delete()
        logger.info("Deleted job: %s", label)
    except Exception:  # noqa: BLE001
        logger.debug("Could not delete job for %s (may already be gone).", label)


def _download_ready(remote: Any, target: Path, label: str) -> Path:
    """Attach to an existing CDS job (accepted, running, or successful) and download."""
    logger.info("Waiting/downloading existing job: %s", label)
    remote.download(str(target))
    logger.info("Saved: %s", target.name)
    _delete_job(remote, label)
    return target


def _submit_and_download(
    client: Client,
    request: dict,
    target: Path,
    label: str,
) -> Path:
    logger.info("Submitting %s", label)
    remote = client.submit(ERA5_DAILY_COLLECTION, request)
    logger.info("Job %s submitted (%s)", remote.request_id, label)
    # Via a temporary file: a refresh replaces an existing, still-usable file,
    # which must survive a failed download.
    partial = target.with_name(target.name + ".part")
    remote.download(str(partial))
    os.replace(partial, target)
    logger.info("Saved: %s", target.name)
    _delete_job(remote, label)
    return target


# ERA5 is published with roughly five days of latency.
ERA5_LAG_DAYS = 6


def _is_stale(target: Path, year: int, today: pd.Timestamp) -> bool:
    """True if *target* stops before the data CDS can serve for *year* now.

    A year downloaded while it was running holds only the days published at
    the time; nothing ever tops it up, so recent weeks stay missing for good.
    """
    expected_end = min(pd.Timestamp(year=year, month=12, day=31),
                       today.normalize() - pd.Timedelta(days=ERA5_LAG_DAYS))
    if expected_end.year < year:
        return False
    with xr.open_dataset(target) as ds:
        last = pd.Timestamp(ds["valid_time"].values.max()).normalize()
    return last < expected_end


def _build_tasks(
    years: list[int],
    data_dir: Path,
    bbox: dict,
    in_progress: dict[_JobKey, Any],
    successful: dict[_JobKey, Any],
) -> list[tuple[dict, Path, str, Any]]:
    """Return (request, target, label, remote_or_None) for each file to download.

    Jobs that are accepted/running are attached to (remote is passed through so
    ``_download_ready`` waits for completion).  Jobs that are already successful
    are downloaded immediately.  Only missing jobs with no existing CDS request
    are submitted as new jobs.

    An existing file that stops short of what CDS now serves (see
    :func:`_is_stale`) is always resubmitted: an old successful job for the
    same key holds the same short data.
    """
    today = pd.Timestamp.now()
    tasks: list[tuple[dict, Path, str, Any]] = []
    for year in years:
        for variable, statistic, suffix in _DOWNLOAD_SPECS:
            target = data_dir / f"era5_{year}_{variable}_{suffix}.nc"
            key: _JobKey = (str(year), variable, statistic)
            label = f"ERA5 {year} {variable} {suffix}"
            if target.exists() and _is_stale(target, year, today):
                logger.info("STALE (re-download):  %s", target.name)
                tasks.append((build_request(year, bbox, variable, statistic), target, label, None))
            elif target.exists():
                logger.info("SKIP (exists):        %s", target.name)
            elif key in in_progress:
                logger.info("ATTACH (in progress): year=%s, variable=%s, stat=%s", *key)
                tasks.append((build_request(year, bbox, variable, statistic), target, label, in_progress[key]))
            elif key in successful:
                logger.info("DOWNLOAD (done job):  year=%s, variable=%s, stat=%s", *key)
                tasks.append((build_request(year, bbox, variable, statistic), target, label, successful[key]))
            else:
                tasks.append((build_request(year, bbox, variable, statistic), target, label, None))
    return tasks


# ---------------------------------------------------------------------------
# Conversion helpers (importable from notebook)
# ---------------------------------------------------------------------------


def era5_to_daily(year: int, data_dir: Path) -> xr.Dataset:
    """Load all per-variable files for *year* and merge into one daily xr.Dataset.

    t2m and d2m variables are renamed to ``{short}_mean/max/min``.
    State and accumulation variables keep their original short names.
    All time coordinates are floored to midnight before merging.
    """
    datasets: list[xr.Dataset] = []

    def _load(path: Path) -> xr.Dataset:
        ds = xr.open_dataset(path, engine="netcdf4")
        return ds.assign_coords(valid_time=ds["valid_time"].dt.floor("D"))

    for variable, _statistic, suffix in _DOWNLOAD_SPECS:
        path = data_dir / f"era5_{year}_{variable}_{suffix}.nc"
        if not path.exists():
            logger.warning("Missing file, skipping: %s", path.name)
            continue
        ds = _load(path)
        # Rename only temp vars to avoid collisions across mean/max/min files
        if variable in ERA5_TEMP_VARS:
            ds = ds.rename({v: f"{v}_{suffix}" for v in ds.data_vars})
        datasets.append(ds)

    return xr.merge(datasets, join="outer")


def extract_era5_point(ds_daily: xr.Dataset, lon: float, lat: float) -> pd.DataFrame:
    """Bilinear interpolation of a daily ERA5 dataset to a single (lon, lat) point.

    Returns a DataFrame with GEMS-GER-compatible column names and a daily
    DatetimeIndex.  Relative humidity is derived from d2m_mean and t2m_mean
    via the Magnus formula.  Temperatures are converted from K to °C.
    """
    ds_pt = ds_daily.interp(longitude=lon, latitude=lat, method="linear")
    df = ds_pt.to_dataframe().reset_index()
    df.index = pd.to_datetime(df["valid_time"])
    df.drop(columns=["valid_time", "latitude", "longitude"], errors="ignore", inplace=True)

    RENAME = {
        "t2m_mean":  "HYRAS_tas",
        "t2m_max":   "HYRAS_tasmax",
        "t2m_min":   "HYRAS_tasmin",
        "tp":        "HYRAS_pr",
        "e":         "DWD_evapo_p",
        "pev":       "DWD_evapo_fao",
        "swvl1":     "DWD_soil_moist",
        "stl1":      "DWD_soil_temp5cm",
        "sro":       "ERA5_sro",
        "ssro":      "ERA5_ssro",
        "ro":        "ERA5_ro",
        "sd":        "ERA5_sdwe",
        "sf":        "ERA5_sf",
        "smlt":      "ERA5_smlt",
    }
    df.rename(columns=RENAME, inplace=True)

    # Relative humidity from daily-mean dewpoint and temperature (Magnus formula)
    if "d2m_mean" in df.columns and "HYRAS_tas" in df.columns:
        t  = df["HYRAS_tas"] - 273.15
        td = df["d2m_mean"]  - 273.15
        e_s = 6.112 * np.exp(17.67 * t  / (t  + 243.5))
        e_d = 6.112 * np.exp(17.67 * td / (td + 243.5))
        df["HYRAS_hurs"] = 100.0 * (e_d / e_s)
        df.drop(columns=["d2m_mean", "d2m_max", "d2m_min"], errors="ignore", inplace=True)

    for col in ["HYRAS_tas", "HYRAS_tasmax", "HYRAS_tasmin", "DWD_soil_temp5cm"]:
        if col in df.columns:
            df[col] -= 273.15

    if "DWD_evapo_p" in df.columns:
        df["DWD_evapo_r"] = df["DWD_evapo_p"]

    return df


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def download_era5(config_path: Path = _DEFAULT_CONFIG, years: list[int] | None = None,
                  dry_run: bool = False) -> list[str]:
    """Download ERA5 files according to *config_path*.

    *years* overrides the config's list. With *dry_run* nothing is submitted
    and CDS is not contacted; the labels of the files that would be
    downloaded are returned either way.
    """
    cfg = load_config(config_path)
    data_dir = Path(cfg["data_dir"])
    bbox: dict = cfg["bbox"]
    years = list(years) if years is not None else cfg["years"]
    max_parallel: int = cfg.get("max_parallel", 3)

    if dry_run:
        tasks = _build_tasks(years, data_dir, bbox, {}, {})
        return [label for _req, _target, label, _remote in tasks]

    data_dir.mkdir(parents=True, exist_ok=True)
    client = Client(url=os.getenv("cds_url"), key=os.getenv("cds_key"))
    client.check_authentication()

    logger.info("Checking CDS job status ...")
    in_progress = _get_in_progress(client)
    successful = _get_successful(client)
    if in_progress:
        logger.info("  In progress (will attach): %s", set(in_progress))
    if successful:
        logger.info("  Successful (ready to download): %s", set(successful))

    tasks = _build_tasks(years, data_dir, bbox, in_progress, successful)
    if not tasks:
        logger.info("Nothing to download.")
        return []

    logger.info(
        "Downloading %d file(s) with up to %d parallel requests ...",
        len(tasks),
        max_parallel,
    )

    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=max_parallel) as executor:
        futures: dict[Any, str] = {}
        for request, target, label, remote in tasks:
            if remote is not None:
                f = executor.submit(_download_ready, remote, target, label)
            else:
                f = executor.submit(_submit_and_download, client, request, target, label)
            futures[f] = label

        for future in as_completed(futures):
            label = futures[future]
            try:
                future.result()
            except (CancelledError, TimeoutError, Exception):
                logger.exception("FAILED: %s", label)
                failed.append(label)

    if failed:
        logger.warning("%d task(s) failed: %s", len(failed), failed)
    return [label for _req, _target, label, _remote in tasks]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _args = parse_args()
    download_era5(_args.config)
