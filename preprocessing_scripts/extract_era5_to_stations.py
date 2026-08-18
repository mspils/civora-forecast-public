"""
Join ERA5 daily variables (and derived relative humidity) with groundwater
level data and write the combined output to dynamic/.

For every ts_id in the static location table:
  - read the GWL-only file from dynamic_groundwater/DK_{ts_id}.csv
  - find the nearest ERA5 grid point to the station lon/lat
  - extract daily ERA5 time series for all variables
  - compute relative humidity from t2m and d2m (Magnus formula)
  - left-join ERA5 onto the GWL data and write to dynamic/DK_{ts_id}.csv

By default two quality filters drop stations: less than one year of span, and
any GWL gap that survives interpolation. Both exist to keep the training
dataset clean, but they also discard every one of the longest DK records, so
``--no-filters`` (plus ``--out-dir``) builds the unfiltered pool needed for
climatology / threshold-exceedance work:

    python preprocessing_scripts/extract_era5_to_stations.py \
        --no-filters --out-dir dataset/denmark_data/dynamic_all
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

try:  # script is run both as a module and directly from the repo root
    from .station_filter import allowed_ts_ids
except ImportError:
    from station_filter import allowed_ts_ids

#STATIC_CSV  = Path("dataset/denmark_data/static/watsonc_locations.csv")
STATIC_CSV  = Path("dataset/denmark_data/static/static_features_dk.csv")
LOCATIONS_CSV = Path("dataset/denmark_data/static/watsonc_locations.csv")
ERA5_DIR    = Path("dataset/denmark_data/era5_dk")
GWL_DIR     = Path("dataset/denmark_data/dynamic_groundwater")
DYN_DIR     = Path("dataset/denmark_data/dynamic")


# ---------------------------------------------------------------------------
# Relative humidity via Magnus formula (inputs in Kelvin)
# ---------------------------------------------------------------------------
def _rh(t_k: np.ndarray, td_k: np.ndarray) -> np.ndarray:
    t  = t_k  - 273.15
    td = td_k - 273.15
    return 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))


# ---------------------------------------------------------------------------
# Build ERA5 variable -> multi-year DataArray mapping
# ---------------------------------------------------------------------------
def load_era5(era5_dir: Path) -> dict[str, xr.DataArray]:
    """Return {varname: DataArray(valid_time, latitude, longitude)} for each unique variable."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(era5_dir.glob("era5_*.nc")):
        vname = re.sub(r"^era5_\d{4}_", "", p.stem)  # 2m_temperature_mean, etc.
        groups[vname].append(p)

    result: dict[str, xr.DataArray] = {}
    for vname, paths in groups.items():
        ds = xr.open_mfdataset(sorted(paths), combine="by_coords")
        var_key = list(ds.data_vars)[0]
        result[vname] = ds[var_key]
    return result


# ---------------------------------------------------------------------------
# Sample a DataArray at one lon/lat (nearest neighbour) -> daily DataFrame
# ---------------------------------------------------------------------------
def sample_at_point(da: xr.DataArray, lon: float, lat: float, col: str) -> pd.DataFrame:
    ts = da.sel(longitude=lon, latitude=lat, method="nearest")
    df = ts.to_series().rename(col)
    df.index = pd.to_datetime(df.index).normalize()   # strip time-of-day / tz
    df.index.name = "date"
    return df.to_frame()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Join ERA5 daily variables with GWL series into dynamic/DK_*.csv",
    )
    p.add_argument(
        "--no-filters", action="store_true",
        help="keep every station that has a GWL file: no minimum span, no "
             "rejection of remaining missing values. Shorthand for "
             "--min-days 0 --allow-missing.",
    )
    p.add_argument(
        "--min-days", type=int, default=365, metavar="N",
        help="minimum span (last date - first date) in days; 0 disables (default: 365)",
    )
    p.add_argument(
        "--max-gap", type=int, default=21, metavar="N",
        help="linearly interpolate interior gaps of up to N days; 0 disables "
             "interpolation entirely (default: 21)",
    )
    p.add_argument(
        "--allow-missing", action="store_true",
        help="write stations that still contain NaNs after interpolation "
             "instead of skipping them",
    )
    p.add_argument(
        "--out-dir", type=Path, default=DYN_DIR, metavar="DIR",
        help=f"output directory (default: {DYN_DIR}). Point this elsewhere to "
             "build an unfiltered pool without touching the training dataset.",
    )
    p.add_argument(
        "--all-station-types", action="store_true",
        help="keep surface-water stations (streams, lakes, wetlands, ...) and "
             "non-DVR90 units. By default only datum-referenced groundwater "
             "boreholes are written; see station_filter.py.",
    )
    p.add_argument(
        "--locations-csv", type=Path, default=LOCATIONS_CSV, metavar="CSV",
        help=f"WatsonC location table carrying loctypename/parameter/unit, used "
             f"for the station-type filter (default: {LOCATIONS_CSV})",
    )
    args = p.parse_args(argv)
    if args.no_filters:
        args.min_days = 0
        args.allow_missing = True
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(args=None):
    args = args or parse_args()
    out_dir = args.out_dir

    df_static = pd.read_csv(STATIC_CSV,index_col=0)
    # One row per ts_id (take first occurrence for lon/lat)
    df_locs = df_static[["ts_id", "lon", "lat"]]#.drop_duplicates(subset="ts_id").reset_index(drop=True)

    # Drop surface-water gauges and non-DVR90 series unless asked not to.
    keep_ids = None if args.all_station_types else allowed_ts_ids(args.locations_csv)
    if keep_ids is not None:
        n_before = len(df_locs)
        df_locs = df_locs[df_locs["ts_id"].astype(int).isin(keep_ids)]
        print(f"  {len(df_locs)}/{n_before} static rows are groundwater stations")

    print(f"Loading ERA5 files from {ERA5_DIR} ...")
    era5 = load_era5(ERA5_DIR)
    print(f"  {len(era5)} variable types loaded: {sorted(era5)}")

    # Variables to exclude from output (used only to derive RH)
    DEWPOINT_VARS = {v for v in era5 if re.match(r"2m_dewpoint_temperature_", v)}
    # Only compute mean RH; skip max/min dew-point entirely
    T_MEAN  = "2m_temperature_mean"
    TD_MEAN = "2m_dewpoint_temperature_mean"

    n_written = n_short = n_missing = n_kept_with_nan = 0

    for _, row in df_locs.iterrows():
        ts_id = int(row["ts_id"])
        lon, lat = float(row["lon"]), float(row["lat"])
        gwl_path = GWL_DIR / f"DK_{ts_id}.csv"
        dyn_path = out_dir / f"DK_{ts_id}.csv"

        if not gwl_path.exists():
            continue

        out_dir.mkdir(parents=True, exist_ok=True)

        # Load GWL-only file
        df_dyn = pd.read_csv(gwl_path, index_col=0, parse_dates=True)
        df_dyn.index = pd.to_datetime(df_dyn.index, utc=True).tz_localize(None).normalize()
        df_dyn.index.name = "date"

        # Skip stations whose span is shorter than --min-days (0 disables).
        # An empty file has nothing to join and is always skipped.
        span_days = 0 if df_dyn.empty else (df_dyn.index.max() - df_dyn.index.min()).days
        if df_dyn.empty or span_days < args.min_days:
            n_short += 1
            print(f"  skip   {gwl_path.name}  (span {span_days} d < {args.min_days} d)")
            continue

        # Reindex to a complete daily grid and linearly interpolate interior
        # gaps of length <= --max-gap (longer gaps remain NaN; no extrapolation).
        full_idx = pd.date_range(df_dyn.index.min(), df_dyn.index.max(), freq="D", name="date")
        df_dyn = df_dyn.reindex(full_idx)
        miss_vals_before = df_dyn.isna().sum().sum()
        if args.max_gap > 0:
            df_dyn = df_dyn.interpolate(method="linear", limit=args.max_gap, limit_area="inside")

        # Stations that still have missing values are skipped unless
        # --allow-missing, in which case the NaNs are written through.
        if (miss_vals_after := df_dyn.isna().sum().sum()) > 0:
            if not args.allow_missing:
                n_missing += 1
                print(f"  skip   {gwl_path.name}  ({miss_vals_before} missing values, {miss_vals_after} remain after interpolation)")
                continue
            n_kept_with_nan += 1

        # Sample ERA5 variables, skipping all dew-point columns
        era5_frames: list[pd.DataFrame] = []
        for vname, da in era5.items():
            if vname in DEWPOINT_VARS:
                continue
            era5_frames.append(sample_at_point(da, lon, lat, vname))

        # Mean relative humidity from mean t2m and d2m
        if T_MEAN in era5 and TD_MEAN in era5:
            t_df  = sample_at_point(era5[T_MEAN],  lon, lat, "t")
            td_df = sample_at_point(era5[TD_MEAN], lon, lat, "td")
            combined = t_df.join(td_df, how="inner")
            rh_series = pd.Series(
                _rh(combined["t"].values, combined["td"].values),
                index=combined.index,
                name="relative_humidity_mean",
            )
            era5_frames.append(rh_series.to_frame())

        era5_df = era5_frames[0].join(era5_frames[1:], how="outer") if len(era5_frames) > 1 else era5_frames[0]

        # Left-join ERA5 onto the existing dynamic data
        out = df_dyn.join(era5_df, how="left")

        out.to_csv(dyn_path)
        n_written += 1
        print(f"  updated {dyn_path.name}  ({len(out)} rows, {len(out.columns)} cols)")

    print(
        f"Done. {n_written} written to {out_dir} "
        f"({n_kept_with_nan} with residual NaNs), "
        f"{n_short} skipped as too short, {n_missing} skipped for missing values."
    )


if __name__ == "__main__":
    main()
