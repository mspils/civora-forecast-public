"""Download CDS seasonal forecast data.

Downloads one raw file (GRIB or NetCDF) per (year, variable) from the
Copernicus Climate Data Store.

Successful CDS jobs are downloaded without resubmitting; accepted/running
jobs are attached and waited on rather than resubmitted.  Files that already
exist on disk are skipped, except current-year files that predate the most
recent monthly release (those are re-downloaded to pick up newly published
months).  Up to ``max_parallel`` requests are submitted and downloaded in
parallel.

Usage:
    python -m gwl_data.forecast_download [config.yaml]
"""

import argparse
import datetime
import logging
import os
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv

from gwl_data import paths
from ecmwf.datastores import Client

load_dotenv(".env")

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).parent / "configs" / "forecast_download.yaml"


# ---------------------------------------------------------------------------
# Fixed download parameters
# ---------------------------------------------------------------------------

DATA_DIR = paths.ECMWF_FORECAST_DIR          # raw download target (NetCDF/GRIB files)
DATA_FORMAT = "netcdf"                       # netcdf or grib
DATASET = "seasonal-original-single-levels"


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download CDS seasonal forecast data."
    )
    parser.add_argument(
        "config",
        nargs="?",
        type=Path,
        default=_DEFAULT_CONFIG,
        help="Path to the download config (default: gwl_data/configs/forecast_download.yaml)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Request builder
# ---------------------------------------------------------------------------
RELEASE_DAY = 8 #latest day each month when the forecast is released


def _latest_available_month(today: datetime.date) -> int:
    """Last month of *today*'s year for which a forecast has been released.

    Returns 0 when no month of the current year is available yet (i.e. early
    in January, before the release day)."""
    month = today.month
    if today.day < RELEASE_DAY:
        month -= 1
    return month


def _request_months(year: int, today: datetime.date) -> list[str]:
    """Months to request for *year*, capped at what has been released.

    Past years return all twelve months; the current year is capped at the
    latest released month; future years return nothing."""
    if year < today.year:
        last = 12
    elif year > today.year:
        last = 0
    else:
        last = _latest_available_month(today)
    return [f"{m:02d}" for m in range(1, last + 1)]


def _is_stale(target: Path, year: int, today: datetime.date) -> bool:
    """True if *target* for the current *year* predates the latest release.

    Files for past years are complete and never go stale.  A current-year file
    is stale when it was last written before the most recent monthly release,
    meaning it is missing newly published month(s) and should be replaced."""
    if year != today.year:
        return False
    last = _latest_available_month(today)
    if last < 1:
        return False
    release = datetime.date(year, last, RELEASE_DAY)
    modified = datetime.date.fromtimestamp(target.stat().st_mtime)
    return modified < release


def build_request(year: int, variable: str, bbox: dict, today: datetime.date) -> dict:
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": [variable],
        "year": [str(year)],
        "month": _request_months(year, today),
        "day": ["01"],
        "leadtime_hour": [str(i) for i in range(24, 5161, 24)],
        "data_format": DATA_FORMAT,
        "area": [bbox["north"], bbox["west"], bbox["south"], bbox["east"]],
    }


# ---------------------------------------------------------------------------
# CDS job-status helpers
# ---------------------------------------------------------------------------

# Key used to track jobs: (year, variable, months).  The month set is part of
# the key so a current-year request is matched only to a CDS job covering the
# same months — a stale job with fewer months will not be reused.
_JobKey = tuple[str, str, tuple[str, ...]]


def _pairs_from_request(req: dict) -> set[_JobKey]:
    months = tuple(sorted(str(m) for m in req.get("month", [])))
    return {
        (str(year), str(var), months)
        for year in req.get("year", [])
        for var in req.get("variable", [])
    }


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


def _submit_and_download(
    client: Client,
    request: dict,
    target: Path,
    label: str,
) -> Path:
    logger.info("Submitting %s", label)
    remote = client.submit(DATASET, request)
    logger.info("Job %s submitted (%s)", remote.request_id, label)
    remote.download(str(target))
    logger.info("Saved: %s", target.name)
    return target


def _download_or_resubmit(
    client: Client,
    request: dict,
    target: Path,
    label: str,
    remote: Any,
) -> Path:
    """Try to download from an existing CDS job; on failure delete and resubmit.

    Jobs reported as ``successful`` can have their results expire on the CDS
    side, in which case the download fails.  In-progress jobs can also end up
    in a failed state by the time we attach.  In both cases we delete the
    stale job and submit a new request.
    """
    logger.info("Waiting/downloading existing job: %s", label)
    try:
        remote.download(str(target))
        logger.info("Saved: %s", target.name)
        return target
    except requests.HTTPError as exc:
        if exc.response is None or exc.response.status_code != 404:
            raise
        logger.warning("Results expired (404): %s — deleting and resubmitting", label)
        try:
            remote.delete()
        except requests.HTTPError:
            logger.exception("Failed to delete stale job for %s; resubmitting anyway", label)
        return _submit_and_download(client, request, target, label)


def _build_tasks(
    years: list[int],
    variables: list[str],
    bbox: dict,
    in_progress: dict[_JobKey, Any],
    successful: dict[_JobKey, Any],
    today: datetime.date,
) -> list[tuple[dict, Path, str, Any]]:
    """Return (request, target, label, remote_or_None) for each file to download.

    Years/months that have not been released yet are skipped.  Target files
    that already exist are skipped, unless a current-year file is stale (older
    than the latest release), in which case it is re-downloaded.  Jobs that are
    accepted/running are attached to and successful jobs are downloaded
    immediately; only files with no matching CDS request are submitted anew.
    """
    tasks: list[tuple[dict, Path, str, Any]] = []
    for year in years:
        for variable in variables:
            request = build_request(year, variable, bbox, today)
            if not request["month"]:
                logger.info("SKIP (not released):  Forecast %s %s", year, variable)
                continue

            target = DATA_DIR / f"forecast_{year}_{variable}.{DATA_FORMAT}"
            # A running year goes into one file PER MONTH: a new release then
            # costs one small request instead of re-downloading the whole year
            # so far. Past years stay yearly -- unless they were started as
            # monthly files, which are completed as such so the two layouts
            # never overlap (duplicate issuances break the dataset's
            # open_mfdataset). A yearly file of the running year, from before
            # this existed, keeps the old refresh-the-year behaviour.
            monthly = not target.exists() and (
                year == today.year
                or any(DATA_DIR.glob(f"forecast_{year}_??_{variable}.{DATA_FORMAT}")))
            if monthly:
                for month in request["month"]:
                    m_target = DATA_DIR / f"forecast_{year}_{month}_{variable}.{DATA_FORMAT}"
                    if m_target.exists():
                        logger.info("SKIP (exists):        %s", m_target.name)
                        continue
                    m_request = {**request, "month": [month]}
                    key = (str(year), variable, (month,))
                    label = f"Forecast {year}-{month} {variable}"
                    remote = in_progress.get(key) or successful.get(key)
                    tasks.append((m_request, m_target, label, remote))
                continue
            key: _JobKey = (str(year), variable, tuple(sorted(request["month"])))
            label = f"Forecast {year} {variable}"

            if target.exists() and not _is_stale(target, year, today):
                logger.info("SKIP (exists):        %s", target.name)
                continue
            if target.exists():
                logger.info("STALE (re-download):  %s", target.name)

            if key in in_progress:
                logger.info("ATTACH (in progress): %s", label)
                tasks.append((request, target, label, in_progress[key]))
            elif key in successful:
                logger.info("DOWNLOAD (done job):  %s", label)
                tasks.append((request, target, label, successful[key]))
            else:
                tasks.append((request, target, label, None))
    return tasks


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def download_forecast(config_path: Path = _DEFAULT_CONFIG, years: list[int] | None = None,
                      dry_run: bool = False) -> list[str]:
    """Download CDS seasonal forecast files according to *config_path*.

    *years* overrides the config's list. With *dry_run* nothing is submitted
    and CDS is not contacted; the labels of the files that would be
    downloaded are returned either way.
    """
    cfg = load_config(config_path)
    years = list(years) if years is not None else cfg["years"]
    variables: list[str] = cfg["variables"]
    bbox: dict = cfg["bbox"]
    max_parallel: int = cfg["max_parallel"]

    today = datetime.date.today()

    if dry_run:
        tasks = _build_tasks(years, variables, bbox, {}, {}, today)
        return [label for _req, _target, label, _remote in tasks]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    client = Client(url=os.getenv("cds_url"), key=os.getenv("cds_key"))
    client.check_authentication()

    logger.info("Checking CDS job status ...")
    in_progress = _get_in_progress(client)
    successful = _get_successful(client)
    if in_progress:
        logger.info("  In progress (will attach): %s", set(in_progress))
    if successful:
        logger.info("  Successful (ready to download): %s", set(successful))

    tasks = _build_tasks(years, variables, bbox, in_progress, successful, today)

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
                f = executor.submit(
                    _download_or_resubmit, client, request, target, label, remote
                )
            else:
                f = executor.submit(
                    _submit_and_download, client, request, target, label
                )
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
    download_forecast(_args.config)
