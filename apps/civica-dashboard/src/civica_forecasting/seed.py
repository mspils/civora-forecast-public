"""Fill a store with what the service needs besides its own downloads.

    python -m civica_forecasting.seed                     # the configured store
    python -m civica_forecasting.seed --config server.yaml

Two things the refresh cannot fetch quickly on its own, so a new store (or
one from before they lived in it) gets them once here:

* WatsonC's location table (``catalog.fetch_locations``; the refresh renews
  it weekly anyway);
* the **ERA5 history** of every grid cell with a candidate well (``catalog``)
  or a monitored one, from the ERA5 files of this repository (the Zarr copy if
  there is one, else the netcdf files). ARCO serves whole-grid hourly chunks,
  so fetching 20 years there would take hours; the refresh then only tops up
  the last ~100 days. ~1 min, ~150 MB in the store for the 112 cells.

Idempotent: a second run rewrites the same rows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from civica_forecasting.catalog import fetch_locations, well_catalog
from civica_forecasting.service import DEFAULT_CONFIG, load_config
from civica_forecasting.store import Store

STEP = 0.25                                  # ERA5 grid


def seed_era5(store: Store, cells) -> int:
    from gwl_data.era5_arco import MONTHLY_DIR
    from gwl_data.era5_zarr import ZARR_PATH, open_era5
    from gwl_data.extract_era5_to_stations import ERA5_DIR, era5_frame, load_era5

    era5 = open_era5() if ZARR_PATH.exists() else load_era5(ERA5_DIR, MONTHLY_DIR)
    n = 0
    for i, (lat, lon) in enumerate(sorted(cells), 1):
        n += store.put_era5((lat, lon), era5_frame(era5, lon, lat))
        if i % 20 == 0 or i == len(cells):
            print(f"  ERA5: {i}/{len(cells)} cells, {n} rows", flush=True)
    return n


def seed(store: Store, cfg: dict, era5: bool = True, say=print) -> None:
    """Locations from WatsonC, then the ERA5 history of every candidate's and
    monitored well's cell (see the module docstring)."""
    loc = fetch_locations()
    store.put_locations(loc)
    say(f"locations: {len(loc)} water-level series from WatsonC")
    if not era5:
        return
    cat = well_catalog(store, cfg)
    wells = store.wells(active_only=False)
    cells = ({(round(la / STEP) * STEP, round(lo / STEP) * STEP)
              for la, lo in zip(cat.lat, cat.lon, strict=True)}
             | set(zip(wells.cell_lat, wells.cell_lon, strict=True)))
    say(f"ERA5 for {len(cells)} cells ({len(cat)} candidate wells, {len(wells)} monitored)")
    seed_era5(store, {(float(la), float(lo)) for la, lo in cells})
    say(f"store {store.path}: ERA5 to {store.era5_end().date()}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--skip-era5", action="store_true", help="only the locations")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    seed(Store(cfg["db"]), cfg, era5=not a.skip_era5)


if __name__ == "__main__":
    main()
