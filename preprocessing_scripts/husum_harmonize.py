"""
Harmonize Husum groundwater data into the GEMS dataset layout.

Inputs:
  - dataset/groundwater/agua/grundwasser.csv          (wide: date × wells, GWL in m)
  - dataset/groundwater/agua/K019-21_251029_Poseidon_TagesQ und WStand Husum.xlsx
      sheet 1 "TagesQ 2003-2024": daily pumping per Br* production well
      sheet 2 "Wasserstand 4-24 bis 6-25": GWL extension (logger data)
  - dataset/groundwater/old/K019-21_Poseidon_Q und WStand Husum.xlsx  sheet: Lagedaten
  - dataset/denmark_data/{corine,hysog,eu_mohp,dem}/   (static-feature rasters)
  - dataset/denmark_data/era5_dk/era5_<year>_<var>.nc  (daily weather)

Outputs:
  - dataset/groundwater/husum/static/husum_static.csv   (one row per well,
    incl. every Dataset_GEMS STATIC_COLS entry)
  - dataset/groundwater/husum/dynamic/HUS_<id>.csv      (one file per well,
    GWL + the same daily ERA5 columns as the DK source)
  - dataset/groundwater/husum/pumping.csv               (daily pumping, Br* wells)
  - dataset/groundwater/husum/dem/                      (SAGA terrain rasters,
    CopDEM crop around Husum; recomputed only if missing)

Static features per source (fidelity checked against the 137 SH wells in the
GEMS-GER static file):
  * Elevation                       local gok_nn from the Lagedaten sheet.
  * CLC_90..18, HYSOG_SG            sampled from the EEA Corine / HYSOGs250m
                                    rasters -> reproduce GEMS-GER EXACTLY.
  * EU_MOHP_SD_1/2/3                sampled from the official EU-MOHP
                                    stream-distance rasters -> EXACT match.
  * HUEK250_CT/DC/GC/RT, HYRAUM_MHD constant across ALL 137 SH wells
                                    (P/L/s/S and 1) -> constants adopted;
                                    same values add_fixed_attributes assumes
                                    for DK.
  * DTM20_SL/AS/TRI/CI              SAGA on a CopDEM30 crop, same recipe as
                                    the DK wells. CAVEAT: GEMS-GER derived
                                    these from the German DGM20 product;
                                    SAGA-on-CopDEM does NOT reproduce those
                                    values (checked on SH wells), so Husum
                                    follows the DK convention here.
  * GWN1000_GR                      sampled from the BGR GWN1000 raster
                                    (dataset/groundwater/GWN1000_v1)
                                    -> reproduces GEMS-GER EXACTLY.

Daily weather is sampled from the nearest ERA5-DK grid cell. The grid's
southern edge is 54.5N and the wells sit at ~54.47N, so the edge row is
used (< ~5 km off).

Because the dynamic files mirror the DK schema, the Dataset_GEMS source
config is ``_DK_KW`` with Husum paths:

    dict(
        root_path="dataset/groundwater/husum",
        data_path="dynamic",
        static_filename="static/husum_static.csv",
        static_id_col="ts_id",
        id_prefix="HUS_",
        file_pattern="HUS_*.csv",
        rename=_DK_RENAME,                      # from dataset.py
        evap_col="evap_act",                    # canonical (post-rename)
        precip_col="pr",
        coord_cols=("lon", "lat"),
        coord_crs="EPSG:4326",
        accumulated_cols=_ACCUMULATED_CANONICAL,
    )

Run from the repo root:  python preprocessing_scripts/husum_harmonize.py
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

# Repo root on sys.path so the STATIC_COLS definition is shared with
# dataset.py instead of drifting in a copy here (imports torch, ~20 s).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from denmark_static_features import (
    add_corine_features,
    add_hysog_feature,
)
from era5_zarr import ZARR_PATH as ERA5_ZARR
from era5_zarr import open_era5
from extract_era5_to_stations import _rh, load_era5, sample_at_point

from dataset import COLS_CAT, COLS_REAL, INCORRECT_COLS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
GWL_CSV     = Path("dataset/groundwater/agua/grundwasser.csv")
NEW_XLSX    = Path("dataset/groundwater/agua/K019-21_251029_Poseidon_TagesQ und WStand Husum.xlsx")
META_XLSX   = Path("dataset/groundwater/old/K019-21_Poseidon_Q und WStand Husum.xlsx")
RASTER_ROOT = Path("dataset/denmark_data")            # corine/, hysog/, eu_mohp/, dem/
DE_DEM      = RASTER_ROOT / "dem" / "copdem30_de_1.tif"
GWN1000_TIF = Path("dataset/groundwater/GWN1000_v1/tiff/GWN1000__3034_v1_raster1.tif")
ERA5_DIR    = RASTER_ROOT / "era5_dk"
OUT_ROOT    = Path("dataset/groundwater/husum")
STATIC_OUT  = OUT_ROOT / "static" / "husum_static.csv"
DYNAMIC_OUT = OUT_ROOT / "dynamic"
MERGED_OUT  = OUT_ROOT / "gwl_merged.csv"             # wide GWL, old + logger extension
PUMPING_OUT = OUT_ROOT / "pumping.csv"                # daily Br* production-well pumping
DEM_OUT     = OUT_ROOT / "dem"                        # SAGA rasters (CopDEM crop)

# Static columns Dataset_GEMS actually consumes (COLS_REAL + COLS_CAT minus
# the flagged-incorrect ones) - mirrors Dataset_GEMS.STATIC_COLS.
STATIC_COLS = [c for c in (COLS_REAL + COLS_CAT) if c not in INCORRECT_COLS]

# Coordinates in Lagedaten are EPSG:5652 (ETRS89 / UTM zone 32N, zonal-prefix easting)
_TRANSFORMER_3035 = Transformer.from_crs("EPSG:5652", "EPSG:3035", always_xy=True)
_TRANSFORMER_4326 = Transformer.from_crs("EPSG:5652", "EPSG:4326", always_xy=True)


def _norm(name: str) -> str:
    """Collapse whitespace and lowercase for matching well names."""
    return " ".join(str(name).strip().lower().split())


def _safe_id(name: str) -> str:
    """Convert normalised well name to a filesystem-safe id (no spaces)."""
    return re.sub(r"\s+", "_", _norm(name))


# ---------------------------------------------------------------------------
# Manual cleaning decisions
# ---------------------------------------------------------------------------
# Keys use the _safe_id convention (lowercase, underscores).

# Wells excluded entirely: sensor malfunction / unreliable record.
#
# Revised 2026-08-20. Most of the "sudden permanent level shift" drops turned
# out to be ONE event -- the 2024-06-18 logger changeover -- which is a
# correctable offset, not a broken well. See LEVEL_SHIFTS below and
# poster/PLAN.md "Husum well recovery". Only genuinely unusable records remain.
DROPS: set[str] = {
    # Reads exactly 0.000 from 2019-01-23 to 2024-04-13 (588 zeros): the sensor
    # is dead for five of eight years, and the pre-2019 remainder is too short.
    "beo05",
    # Record starts 2020-09-28, after every train_end used here (2020-06-30),
    # so it can never contribute a training window or a per-well scaler.
    "beo14",
    "beo38_f1",   # not enough data (logger extension only, no history)
    "beo25_f3",   # not enough data (logger extension only, no history)
}

# Additive level corrections: value applied to every sample FROM `date` onward,
# so the later segment is shifted back onto the earlier one.
#
# The 2024-06-18 entries are the logger changeover. Four of them independently
# reproduce the offsets idaflex-forecast carries for the same physical wells
# (its SensorManager device names in brackets) to within 0.1 m, which is what
# makes them trustworthy rather than curve-fitted:
#
#     beo_11  -9.869  vs idaflex  -9.9412  [Schwesing_Bhf_Beo11]
#     beo_31 +14.958  vs idaflex +15.0333  [Schwesing_Bhf_Beo31]
#     beo08  +15.180  vs idaflex +15.3042  [Engelscher_Weg]
#     beo21   -3.504  vs idaflex  -3.4748  [Spinkwang_Schwesing]
#
# Each was verified to fall OUTSIDE the Jan-Apr -> Jun-Sep change seen in every
# other year, so it is a step and not seasonal recession. That test matters:
# the four KEPT wells show a -0.29..-0.50 m apparent offset at the same seam
# which is entirely within their normal seasonal range, and correcting it would
# have introduced an error rather than removed one.
LEVEL_SHIFTS: dict[str, list[tuple[str, float]]] = {
    "beo_11": [("2024-06-18", -9.869)],
    "beo_31": [("2024-06-18", 14.958)],
    "beo08":  [("2024-06-18", 15.180)],
    "beo21":  [("2024-06-18", -3.504)],
    "beo04":  [("2024-06-18", -6.668)],
    # Not the logger seam: an isolated sensor step. In May 2020 every one of the
    # eleven other working wells FALLS (-0.21..-0.70 m, ordinary spring
    # recession) while beo15 RISES -- no shared hydrology can do that.
    #
    # It is a RAMP, not a step: 2.738 m on 05-10 to 3.202 m on 05-17, spread
    # over seven days. Dating the correction to 05-06 (the first date the
    # rolling-median detector flagged) subtracted the full offset from days that
    # were still at the pre-step level and carved a 0.4 m notch into the series
    # exactly where the correction was supposed to remove one. The shift now
    # starts AFTER the ramp completes, and the ramp itself is interpolated
    # (see INTERPOLATE below) -- the two have to be set together.
    #
    # Size estimated against a reference (mean of the four clean wells,
    # regressed on 18 months of pre-step data), not as a raw median difference:
    # the naive figure is +0.347 m, but that nets off the seasonal fall beo15
    # should have followed.
    "beo15":  [("2020-05-18", 0.570)],
}

# Trailing dead segments: everything from `date` onward is dropped. Distinct
# from a level shift -- the sensor stops reporting rather than jumping.
TRUNCATE: dict[str, str] = {
    # Clean seasonal signal 2017..2024-12, then flatlines to 0. Previously
    # dropped as a "level shift", which it is not.
    "beo02": "2024-12-25",
}

# Interior windows nulled out entirely (not interpolated -- too long for that).
# Empty: beo14 was the only candidate and is dropped instead (its post-outage
# record starts after train_end, so masking bought nothing). Kept as the hook
# for the next long interior outage.
MASK: dict[str, list[tuple[str, str]]] = {}

# Periods to null-out and linearly interpolate (inclusive on both ends).
# Reason: instrument error / maintenance gaps identified during QC.
INTERPOLATE: dict[str, list[tuple[str, str]]] = {
    "beo08": [("2019-10-01", "2019-10-09")],
    "beo06": [("2019-01-18", "2019-02-02")],
    "beo04": [("2018-11-08", "2018-11-24"), ("2019-01-18", "2019-02-02")],
    "beo02": [("2019-01-18", "2019-02-02")],
    "beo29_f1": [("2025-04-15", "2025-04-15")],
    # Two episodes, both instrument rather than hydrology, found by comparing
    # each value against its own 31-day rolling median (see husum_qc.py):
    #   2018-11: a V-shaped excursion from 2.36 m down to -1.56 m and back
    #     within 13 days -- 3.87 m of deviation, which no aquifer does. Reads
    #     like the probe being pulled and reinserted.
    #   2020-05: the ramp of the level shift itself (2.738 -> 3.202 m over seven
    #     days). Must cover the whole ramp and end where LEVEL_SHIFTS starts,
    #     or the corrected series keeps a notch at the join.
    # Both matter out of proportion to their length: pastas fits a least-squares
    # objective on the observations, so a -1.56 m excursion in an otherwise
    # ~2.3 m series drags the whole calibration.
    "beo15": [("2018-11-11", "2018-11-23"), ("2020-05-11", "2020-05-17")],
}

# Null-out + interpolate windows applied to EVERY kept well: bad logger
# stretches identified during manual QC. Any well with at least one window
# also gets its remaining internal gaps (logger dropouts, the seam to the
# old record) filled by the same time-interpolation.
INTERPOLATE_ALL: list[tuple[str, str]] = [
    # Logger start-up junk between the last good old-record continuation
    # (2024-04-15) and the start of dense logger coverage (2024-06-18): a
    # shared 11.24 install artifact on 04-25/26 plus stray 2.155 / 0.0
    # readings; only 4 scattered points in two months.
    ("2024-04-16", "2024-06-17"),
    ("2025-04-13", "2025-06-18"),
]


# ---------------------------------------------------------------------------
# 1. Load and clean metadata (Lagedaten)
# ---------------------------------------------------------------------------
def load_meta() -> pd.DataFrame:
    meta = pd.read_excel(
        META_XLSX,
        sheet_name="Lagedaten",
        usecols=["m_name1", "r_trans", "h_trans", "gok_nn"],
    )
    meta = meta.dropna(subset=["r_trans", "h_trans"]).drop_duplicates("m_name1")

    e3035, n3035 = _TRANSFORMER_3035.transform(meta["r_trans"].values, meta["h_trans"].values)
    lon,   lat   = _TRANSFORMER_4326.transform(meta["r_trans"].values, meta["h_trans"].values)

    meta["Easting (EPSG:3035)"]  = e3035
    meta["Northing (EPSG:3035)"] = n3035
    meta["lon"]                  = lon
    meta["lat"]                  = lat
    meta["Elevation"]            = meta["gok_nn"]
    meta["_id"]   = meta["m_name1"].map(_safe_id)
    meta["ts_id"] = "HUS_" + meta["_id"]

    return meta.set_index("_id")


# ---------------------------------------------------------------------------
# 2. Static features
# ---------------------------------------------------------------------------
# Constant across ALL 137 SH wells in the GEMS-GER static file (verified
# 2026-07), so adopting them for Husum loses nothing. They are also exactly
# the constants denmark_static_features.add_fixed_attributes assumes for DK.
SH_CONSTANTS = {
    "HYRAUM_MHD": 1,
    "HUEK250_RT": "S",
    "HUEK250_CT": "P",
    "HUEK250_DC": "L",
    "HUEK250_GC": "s",
}


def add_eu_mohp_features(df: pd.DataFrame) -> pd.DataFrame:
    """Sample the official EU-MOHP stream-distance rasters (EPSG:3035, 30 m).

    These rasters are the source of the GEMS-GER EU_MOHP_SD_* columns
    (they reproduce all 137 SH wells exactly), unlike the EU-Hydro
    replication in denmark_static_features.add_stream_distances.
    """
    df = df.copy()
    coords = list(zip(df["Easting (EPSG:3035)"], df["Northing (EPSG:3035)"]))
    for order in (1, 2, 3):
        path = (RASTER_ROOT / "eu_mohp" /
                f"mohp_europe_europemainland_sd_hydrologicorder{order}_30m.tif")
        with rasterio.open(path) as src:
            df[f"EU_MOHP_SD_{order}"] = [v[0] for v in src.sample(coords)]
    return df


def add_gwn1000_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Sample the BGR GWN1000 recharge raster (mm/a, EPSG:3034, 1 km).

    This is the source of the GEMS-GER GWN1000_GR column (reproduces all
    137 SH wells exactly).
    """
    df = df.copy()
    with rasterio.open(GWN1000_TIF) as src:
        tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = tr.transform(df["lon"].values, df["lat"].values)
        vals = np.array([v[0] for v in src.sample(list(zip(xs, ys)))], dtype=float)
        vals[vals == src.nodata] = np.nan
    df["GWN1000_GR"] = vals
    return df


def _run_saga_husum(bounds: tuple[float, float, float, float]) -> None:
    """Crop CopDEM-DE around the wells and derive slope/aspect/TRI/CI.

    Same SAGA tools and parameters as denmark_static_features.
    run_saga_terrain, restricted to the derivatives Dataset_GEMS uses.
    Outputs land in DEM_OUT and are only recomputed if missing.
    """
    from rasterio.windows import from_bounds

    DEM_OUT.mkdir(parents=True, exist_ok=True)
    dem_crop = DEM_OUT / "husum_dem.tif"
    if not dem_crop.exists():
        with rasterio.open(DE_DEM) as src:
            win = from_bounds(*bounds, src.transform)
            data = src.read(1, window=win)
            prof = src.profile
            prof.update(width=data.shape[1], height=data.shape[0],
                        transform=src.window_transform(win))
        with rasterio.open(dem_crop, "w", **prof) as dst:
            dst.write(data, 1)

    def _run(args: list[str]) -> None:
        result = subprocess.run(["saga_cmd"] + args, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"SAGA failed:\n{result.stderr}")

    dem = str(dem_crop)
    if not (DEM_OUT / "husum_slope.sdat").exists():
        print("  SAGA: slope + aspect ...")
        _run(["ta_morphometry", "0", f"-ELEVATION={dem}",
              f"-SLOPE={DEM_OUT / 'husum_slope.sdat'}",
              f"-ASPECT={DEM_OUT / 'husum_aspect.sdat'}",
              "-METHOD=6", "-UNIT_SLOPE=0", "-UNIT_ASPECT=0"])
    if not (DEM_OUT / "husum_TRI.sdat").exists():
        print("  SAGA: TRI ...")
        _run(["ta_morphometry", "16", f"-DEM={dem}", f"-TRI={DEM_OUT / 'husum_TRI.sdat'}"])
    if not (DEM_OUT / "husum_CI.sdat").exists():
        print("  SAGA: convergence index ...")
        _run(["ta_morphometry", "1", f"-ELEVATION={dem}", f"-RESULT={DEM_OUT / 'husum_CI.sdat'}"])


def add_dem_features_husum(df: pd.DataFrame) -> pd.DataFrame:
    """SAGA terrain derivatives on a CopDEM30 crop around the wells.

    CAVEAT: GEMS-GER derived DTM20_* from the German DGM20 product; this
    recipe does NOT reproduce those values (checked on SH wells - aspect/
    TRI/CI differ substantially). It is, however, the exact recipe used
    for the DK wells, so Husum follows the DK convention.
    """
    pad = 0.15
    bounds = (df["lon"].min() - pad, df["lat"].min() - pad,
              df["lon"].max() + pad, df["lat"].max() + pad)
    _run_saga_husum(bounds)

    df = df.copy()
    coords = list(zip(df["lon"], df["lat"]))
    for filename, col in [("husum_slope.sdat", "DTM20_SL"),
                          ("husum_aspect.sdat", "DTM20_AS"),
                          ("husum_TRI.sdat", "DTM20_TRI"),
                          ("husum_CI.sdat", "DTM20_CI")]:
        with rasterio.open(DEM_OUT / filename) as src:
            df[col] = np.array(list(src.sample(coords))).ravel()
    return df


def add_static_features(meta: pd.DataFrame) -> pd.DataFrame:
    """Fill every Dataset_GEMS STATIC_COLS entry (see module docstring for
    per-feature provenance)."""
    meta = meta.copy()
    for col, val in SH_CONSTANTS.items():
        meta[col] = val

    print("Static: Corine land cover ...")
    meta = add_corine_features(meta, RASTER_ROOT)
    print("Static: HySoG soil groups ...")
    meta = add_hysog_feature(meta, RASTER_ROOT)
    print("Static: EU-MOHP stream distances ...")
    meta = add_eu_mohp_features(meta)
    print("Static: GWN1000 groundwater recharge ...")
    meta = add_gwn1000_feature(meta)
    print("Static: DEM terrain (SAGA on CopDEM crop) ...")
    meta = add_dem_features_husum(meta)

    missing = [c for c in STATIC_COLS if c not in meta.columns]
    if missing:
        raise RuntimeError(f"STATIC_COLS still missing after enrichment: {missing}")
    return meta


# ---------------------------------------------------------------------------
# 3. Build static CSV
# ---------------------------------------------------------------------------
def build_static(meta: pd.DataFrame) -> pd.DataFrame:
    cols = (
        ["ts_id", "lon", "lat", "Easting (EPSG:3035)", "Northing (EPSG:3035)"]
        + STATIC_COLS
    )
    static = meta[cols].copy()
    STATIC_OUT.parent.mkdir(parents=True, exist_ok=True)
    static.to_csv(STATIC_OUT)
    n_nan = int(static[STATIC_COLS].isna().sum().sum())
    print(f"Static: {len(static)} wells  →  {STATIC_OUT}"
          + (f"  ({n_nan} NaNs remain)" if n_nan else ""))
    return static


# ---------------------------------------------------------------------------
# 4. Daily ERA5 weather from the nearest DK grid cell
# ---------------------------------------------------------------------------
_ERA5_VARS: dict | None = None
_ERA5_CACHE: dict[tuple[float, float], pd.DataFrame] = {}


def era5_at(lon: float, lat: float) -> pd.DataFrame:
    """Daily ERA5 frame at the grid cell nearest (lon, lat).

    Mirrors extract_era5_to_stations.main: all variables except dew point,
    plus derived relative_humidity_mean. Memoised per grid cell - the Husum
    wells are within ~5 km of each other on a 0.25° grid, so in practice
    everything resolves to one cell and this runs once.
    """
    global _ERA5_VARS
    if _ERA5_VARS is None:
        # The Zarr store (era5_zarr.py; yearly CDS + monthly ARCO files, kept
        # current by the civica_forecasting service) opens in ~0.03 s instead
        # of ~2.5 s for the netcdf files, and reaches ~1 week before today.
        # Same values where both have data. Falls back to the netcdf files.
        if ERA5_ZARR.exists():
            print(f"Loading ERA5 from {ERA5_ZARR} ...")
            _ERA5_VARS = open_era5(ERA5_ZARR)
        else:
            print(f"Loading ERA5 files from {ERA5_DIR} ...")
            _ERA5_VARS = load_era5(ERA5_DIR)
        print(f"  {len(_ERA5_VARS)} variable types loaded")
    era5 = _ERA5_VARS

    probe = next(iter(era5.values())).sel(longitude=lon, latitude=lat, method="nearest")
    key = (float(probe.longitude), float(probe.latitude))
    if key in _ERA5_CACHE:
        return _ERA5_CACHE[key]

    dew_vars = {v for v in era5 if re.match(r"2m_dewpoint_temperature_", v)}
    frames = [
        sample_at_point(da, lon, lat, vname)
        for vname, da in era5.items()
        if vname not in dew_vars
    ]

    T_MEAN, TD_MEAN = "2m_temperature_mean", "2m_dewpoint_temperature_mean"
    if T_MEAN in era5 and TD_MEAN in era5:
        t_df  = sample_at_point(era5[T_MEAN],  lon, lat, "t")
        td_df = sample_at_point(era5[TD_MEAN], lon, lat, "td")
        combined = t_df.join(td_df, how="inner")
        frames.append(
            pd.Series(
                _rh(combined["t"].values, combined["td"].values),
                index=combined.index,
                name="relative_humidity_mean",
            ).to_frame()
        )

    era5_df = frames[0].join(frames[1:], how="outer") if len(frames) > 1 else frames[0]
    print(f"  ERA5 cell (lon={key[0]:.2f}, lat={key[1]:.2f}) sampled: "
          f"{len(era5_df)} days, {len(era5_df.columns)} vars")
    _ERA5_CACHE[key] = era5_df
    return era5_df


# ---------------------------------------------------------------------------
# 5. Load + merge GWL sources
# ---------------------------------------------------------------------------
def load_gwl() -> pd.DataFrame:
    """Merged wide GWL table: grundwasser.csv plus the logger rows of the
    2025-10 Poseidon xlsx (sheet 2; Handlotungen discarded), daily means.

    The merge applies NO value corrections - the logger columns are raw
    sensor output with per-well quirks (datum offsets vs. the old record;
    beo_11 / beo21 / beo04 look inverted by winter-rise sign; beo02 shows
    multi-meter drift; isolated spikes in beo08 / beo_31). QC happens
    manually on the ``gwl_merged.csv`` written here.
    """
    old = pd.read_csv(GWL_CSV, parse_dates=["date"], index_col="date")
    old.columns = [_safe_id(c) for c in old.columns]

    w = pd.read_excel(NEW_XLSX, sheet_name="Wasserstand 4-24 bis 6-25")
    w = w[w["messart"] == "loggerdata"]
    dates = pd.to_datetime(w["datzeit_gekuerzt"]).dt.normalize().rename("date")
    new = w.drop(columns=["messart", "datzeit_gekuerzt"]).groupby(dates).mean()
    new.columns = [_safe_id(c) for c in new.columns]

    merged = old.combine_first(new)  # old values win on overlapping dates
    full = pd.date_range(merged.index.min(), merged.index.max(), freq="D", name="date")
    merged = merged.reindex(full)

    # Drop each column's first two observations (sensor start-up artefacts).
    for c in merged.columns:
        merged.loc[merged[c].dropna().index[:2], c] = np.nan

    MERGED_OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(MERGED_OUT)
    print(f"GWL merged: {merged.index.min().date()} -> {merged.index.max().date()}, "
          f"{merged.shape[1]} wells  →  {MERGED_OUT}")
    return merged


def build_pumping() -> None:
    """Daily pumping rates of the Br* production wells (TagesQ sheet),
    written as-is apart from filesystem-safe column ids."""
    q = pd.read_excel(NEW_XLSX, sheet_name="TagesQ 2003-2024", index_col=0, parse_dates=True)
    q.columns = [_safe_id(c) for c in q.columns]
    q.index.name = "date"
    PUMPING_OUT.parent.mkdir(parents=True, exist_ok=True)
    q.to_csv(PUMPING_OUT)
    print(f"Pumping: {q.index.min().date()} -> {q.index.max().date()}, "
          f"{q.shape[1]} wells  →  {PUMPING_OUT}")


# ---------------------------------------------------------------------------
# 6. Build per-well dynamic CSVs (GWL + ERA5, DK schema)
# ---------------------------------------------------------------------------
def build_dynamic(meta: pd.DataFrame) -> list[str]:
    """Write one GWL+weather CSV per matched well. Returns the matched index keys."""
    gwl = load_gwl()

    DYNAMIC_OUT.mkdir(parents=True, exist_ok=True)
    # Clear stale outputs so wells added to DROPS don't survive as old files.
    for stale in DYNAMIC_OUT.glob("HUS_*.csv"):
        stale.unlink()

    matched, unmatched = [], []
    for key in gwl.columns:
        if key not in meta.index:
            unmatched.append(key)
            continue
        if key in DROPS:
            print(f"  Dropped: {key}")
            continue
        if gwl[key].first_valid_index() is None:
            print(f"  Skipped (no data): {key}")
            continue

        series = gwl[[key]].rename(columns={key: "GWL"})

        # 1. Level shifts FIRST: everything downstream (trim, mask, interpolate)
        #    reads levels, so they have to be on one datum before any of it.
        for date, offset in LEVEL_SHIFTS.get(key, []):
            series.loc[date:, "GWL"] -= offset
            print(f"  Level shift: {key} {offset:+.3f} m from {date}")

        # 2. Trailing dead segment.
        if (cut := TRUNCATE.get(key)) is not None:
            n = int(series.loc[cut:, "GWL"].notna().sum())
            series = series.loc[:cut].iloc[:-1] if len(series.loc[:cut]) else series
            print(f"  Truncated: {key} at {cut} ({n} samples dropped)")

        # 3. Interior outages: nulled and NOT interpolated - too long to invent.
        #    Dataset_GEMS skips wells with NaNs, so the well is split by trimming
        #    to the longer surviving side rather than carrying a hole.
        for start, end in MASK.get(key, []):
            series.loc[start:end, "GWL"] = float("nan")
        if MASK.get(key):
            valid = series["GWL"].notna()
            groups = (valid != valid.shift()).cumsum()[valid]
            longest = groups.value_counts().idxmax()
            keep = groups[groups == longest].index
            print(f"  Masked: {key} -> longest clean run "
                  f"{keep.min().date()}..{keep.max().date()} ({len(keep)} samples)")
            series = series.loc[keep.min():keep.max()]

        # Trim to the well's observed span.
        first, last = series["GWL"].first_valid_index(), series["GWL"].last_valid_index()
        series = series.loc[first:last]

        windows = INTERPOLATE.get(key, []) + INTERPOLATE_ALL
        for start, end in windows:
            series.loc[start:end, "GWL"] = float("nan")
        if windows:
            series["GWL"] = series["GWL"].interpolate(method="time")

        # Nearest-cell daily weather; left join keeps the GWL date range.
        weather = era5_at(float(meta.loc[key, "lon"]), float(meta.loc[key, "lat"]))
        series = series.join(weather, how="left")

        # Dataset_GEMS skips wells whose CSV contains any NaN - be loud here.
        if (n_nan := int(series.isna().sum().sum())) > 0:
            print(f"  WARNING: {key}: {n_nan} NaNs remain (Dataset_GEMS will skip this well)")

        ts_id = meta.loc[key, "ts_id"]
        series.to_csv(DYNAMIC_OUT / f"{ts_id}.csv")
        matched.append(key)

    print(f"Dynamic: {len(matched)} files written to {DYNAMIC_OUT}/")
    if unmatched:
        print(f"  No metadata match for: {unmatched}")
    return matched


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    meta    = load_meta()
    build_pumping()
    matched = build_dynamic(meta)
    meta    = add_static_features(meta.loc[matched])
    build_static(meta)


if __name__ == "__main__":
    main()
