"""Download CDS seasonal forecast data.

Downloads one raw file (GRIB or NetCDF) per (year, variable) from the
Copernicus Climate Data Store.

Successful CDS jobs are downloaded without resubmitting; accepted/running
jobs are attached and waited on rather than resubmitted.  Files that already
exist on disk are skipped.  Up to ``max_parallel`` requests are submitted and
downloaded in parallel.

Usage:
    python forecast_download.py [forecast_download_config.yaml]
"""

import argparse
import logging
import os
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import yaml
from dotenv import load_dotenv
from ecmwf.datastores import Client

load_dotenv(".env")

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "forecast_download_config.yaml"


# ---------------------------------------------------------------------------
# Fixed download parameters
# ---------------------------------------------------------------------------

DATA_DIR = Path("dataset/denmark_data/ecmwf_forecast")          # raw download target (NetCDF/GRIB files)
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
        help="Path to forecast_download_config.yaml",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Request builder
# ---------------------------------------------------------------------------


def build_request(year: int, variable: str, bbox: dict) -> dict:
    return {
        "originating_centre": "ecmwf",
        "system": "51",
        "variable": [variable],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": ["01"],
        "leadtime_hour": [str(i) for i in range(24, 5161, 24)],
        "data_format": DATA_FORMAT,
        "area": [bbox["north"], bbox["west"], bbox["south"], bbox["east"]],
    }


# ---------------------------------------------------------------------------
# CDS job-status helpers
# ---------------------------------------------------------------------------

# Key used to track jobs: (year, variable)
_JobKey = tuple[str, str]


def _pairs_from_request(req: dict) -> set[_JobKey]:
    return {
        (str(year), str(var))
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
) -> list[tuple[dict, Path, str, Any]]:
    """Return (request, target, label, remote_or_None) for each file to download.

    Jobs whose target file already exists are skipped.  Jobs that are
    accepted/running are attached to.  Jobs that are already successful are
    downloaded immediately.  Only missing jobs with no existing CDS request
    are submitted as new jobs.
    """
    tasks: list[tuple[dict, Path, str, Any]] = []
    for year in years:
        for variable in variables:
            target = DATA_DIR / f"forecast_{year}_{variable}.{DATA_FORMAT}"
            key: _JobKey = (str(year), variable)
            label = f"Forecast {year} {variable}"
            if target.exists():
                logger.info("SKIP (exists):        %s", target.name)
            elif key in in_progress:
                logger.info("ATTACH (in progress): %s", label)
                tasks.append((build_request(year, variable, bbox), target, label, in_progress[key]))
            elif key in successful:
                logger.info("DOWNLOAD (done job):  %s", label)
                tasks.append((build_request(year, variable, bbox), target, label, successful[key]))
            else:
                tasks.append((build_request(year, variable, bbox), target, label, None))
    return tasks


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def download_forecast(config_path: Path = _DEFAULT_CONFIG) -> None:
    """Download CDS seasonal forecast files according to *config_path*."""
    cfg = load_config(config_path)
    years: list[int] = cfg["years"]
    variables: list[str] = cfg["variables"]
    bbox: dict = cfg["bbox"]
    max_parallel: int = cfg["max_parallel"]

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

    tasks = _build_tasks(years, variables, bbox, in_progress, successful)

    if not tasks:
        logger.info("Nothing to download.")
        return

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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _args = parse_args()
    download_forecast(_args.config)
