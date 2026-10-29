"""
Static feature enrichment for Danish monitoring wells.

Each add_* function takes a DataFrame with at least 'lon' and 'lat' columns
(EPSG:4326) and returns it with new columns appended.

Typical call order:
    watson   = WatsonCAPI()
    df_locs  = watson.fetch_locations(OUTPUT_ROOT)
    df_locs  = watson.download_gwl(df_locs, OUTPUT_ROOT / "dynamic_groundwater")

    df = df_locs[["lon", "lat", "ts_id", "loc_id"]].copy()
    df = add_fixed_attributes(df, df_locs)
    df = add_dem_features(df, OUTPUT_ROOT)
    df = add_corine_features(df, OUTPUT_ROOT)
    df = add_recharge_feature(df, OUTPUT_ROOT)
    df = add_hysog_feature(df, OUTPUT_ROOT)
    df = add_stream_distances(df, OUTPUT_ROOT)
    save_static(df, OUTPUT_ROOT)

To reload without recomputing:
    df = load_static(OUTPUT_ROOT)
"""


import os
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pyproj import Transformer
from rasterio.windows import Window
from shapely.ops import linemerge, unary_union
from tqdm import tqdm

from gwl_data import paths
from gwl_data.station_filter import filter_groundwater_locations


# ---------------------------------------------------------------------------
# Path constants — override by passing explicit arguments to functions
# ---------------------------------------------------------------------------

# CopDEM raster produced by download_copdem()
# Source: Copernicus DEM GLO-30 via OpenTopography
#   https://portal.opentopography.org/requestApi  (free API key required)
# Place at: <output_root>/dem/copdem30_dk.tif
DEM_FILENAME = "copdem30_dk.tif"

# SAGA-derived terrain rasters produced by run_saga_terrain()
# Computed from CopDEM using SAGA GIS (saga_cmd):
#   ta_morphometry 0  — slope, aspect, curvatures
#   ta_hydrology   0  — flow accumulation
#   ta_morphometry 16 — TRI
#   ta_morphometry 1  — convergence index
#   ta_hydrology   23 — mass redistribution number
# Place all .sdat files at: <output_root>/dem/
SAGA_SLOPE_FILE  = "dk_slope.sdat"
SAGA_ASPECT_FILE = "dk_aspect.sdat"
SAGA_C_GENE_FILE = "dk_c_gene.sdat"
SAGA_C_PLAN_FILE = "dk_c_plan.sdat"
SAGA_C_LONG_FILE = "dk_c_long.sdat"
SAGA_FLOW_FILE   = "dk_flow.sdat"
SAGA_TRI_FILE    = "dk_TRI.sdat"
SAGA_CI_FILE     = "dk_CI.sdat"
SAGA_MRN_FILE    = "dk_MRN.sdat"

# Column mapping: (raster filename, target column name)
DEM_RASTER_COLUMNS: list[tuple[str, str]] = [
    (SAGA_SLOPE_FILE,  "DTM20_SL"),
    (SAGA_ASPECT_FILE, "DTM20_AS"),
    (SAGA_C_GENE_FILE, "DTM20_GC"),
    (SAGA_C_PLAN_FILE, "DTM20_PLC"),
    (SAGA_C_LONG_FILE, "DTM20_PRC"),
    (SAGA_FLOW_FILE,   "DTM20_FA"),
    (SAGA_TRI_FILE,    "DTM20_TRI"),
    (SAGA_CI_FILE,     "DTM20_CI"),
    (SAGA_MRN_FILE,    "DTM20_MRI"),
]

# Corine Land Cover rasters (EPSG:3035, 100 m)
# Source: EEA Copernicus Land Monitoring Service
#   https://land.copernicus.eu/en/products/corine-land-cover/
# Place each unpacked archive at: <output_root>/corine/<folder>/DATA/<file>
CORINE_RASTER_COLUMNS: list[tuple[str, str, str]] = [
    ("u2000_clc1990_v2020_20u1_raster100m", "U2000_CLC1990_V2020_20u1.tif", "CLC_90"),
    ("u2006_clc2000_v2020_20u1_raster100m", "U2006_CLC2000_V2020_20u1.tif", "CLC_00"),
    ("u2012_clc2006_v2020_20u1_raster100m", "U2012_CLC2006_V2020_20u1.tif", "CLC_06"),
    ("u2018_clc2012_v2020_20u1_raster100m", "U2018_CLC2012_V2020_20u1.tif", "CLC_12"),
    ("u2018_clc2018_v2020_20u1_raster100m", "U2018_CLC2018_V2020_20u1.tif", "CLC_18"),
]

# Groundwater recharge — DK-model 2019 simulation results
# Source: Ondracek, M. (2022). DK-model2019 - Simulation results (GIS).
#   GEUS Dataverse. https://doi.org/10.22008/FK2/P88XCU
# Map viewer: https://geus.maps.arcgis.com/apps/mapviewer/index.html?layers=2bf967574c804c62bc0da6c1c28527b2
# Workflow: import to QGIS → export to .tif (EPSG:3035)
# Note: nodata holes near the coast; see also:
#   https://egdi.geology.cz/record/basic/606dbbd1-1478-419a-b9e9-26b60a010833
# Place at: <output_root>/groundwater_recharge/<filename>
RECHARGE_FILENAME = "dk_model_recharge2.tif"

# HySoG — Global Hydrologic Soil Groups (250 m)
# Source: ORNL DAAC, dataset 1566 (NASA Earthdata account required)
#   https://daac.ornl.gov/cgi-bin/dsviewer.pl?ds_id=1566
# Place at: <output_root>/hysog/HYSOGs250m.tif
HYSOG_FILENAME    = "HYSOGs250m.tif"

# EU-MOHP stream distances — computed from EU-Hydro river network
# Source: EU-Hydro River Network Database (EEA/Copernicus)
#   https://www.eea.europa.eu/data-and-maps/data/eu-hydro
#   Download ID 74452 (River_Net_l.shp + InlandWater.shp)
# Country boundary (DNK_adm0.shp): GADM or equivalent national boundary file
#   Download ID hy248pm2476
# Place shapefiles at: <output_root>/eu_mohp/<id>/Results/EU-Hydro.shp/HYDRO/
EU_MOHP_RIVER_NET    = "74452/Results/EU-Hydro.shp/HYDRO/River_Net_l.shp"
EU_MOHP_INLAND_WATER = "74452/Results/EU-Hydro.shp/HYDRO/InlandWater.shp"
EU_MOHP_STUDY_AREA   = "hy248pm2476/DNK_adm0.shp"


# ---------------------------------------------------------------------------
# WatsonC API
# Source: https://sensor.watsonc.dk  (API: https://api.calypso.watsonc.dk)
# Covers Danish monitoring wells (GEUS owner_id '_32_').
# Auth via watson_user / watson_password env vars (optional for public data).
# ---------------------------------------------------------------------------

WATSON_BASE_URL = "https://api.calypso.watsonc.dk"


def daily_utc_mean(hourly: pd.Series) -> pd.Series:
    """Mean of hourly GWL bins (tz-naive UTC index) per UTC day."""
    return hourly.groupby(hourly.index.normalize()).mean()


class WatsonCAPI:
    """
    Client for the WatsonC REST API (https://sensor.watsonc.dk).

    Covers Danish monitoring wells whose GEUS owner_id contains '_32_'.
    Provides terrainlevel (elevation) and daily GWL time series.
    """

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
    ):
        self.session = requests.Session()
        username = username or os.getenv("watson_user", "")
        password = password or os.getenv("watson_password", "")
        if username and password:
            self._login(username, password)

    def _login(self, username: str, password: str) -> None:
        r = self.session.post(
            f"{WATSON_BASE_URL}/auth/login/secure",
            data={"username": username, "password": password},
            timeout=30,
        )
        r.raise_for_status()
        token = r.json().get("access_token", "")
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def get_all_locations(self) -> pd.DataFrame:
        """
        Fetch all public locations.

        Returns DataFrame with loc_id, boreholeno, x/y (EPSG:25832),
        terrainlevel, lon/lat (EPSG:4326).
        """
        r = self.session.get(f"{WATSON_BASE_URL}/location/", timeout=60)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        t = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
        df["lon"], df["lat"] = t.transform(df["x"].values, df["y"].values)
        return df

    def get_all_waterlevel_timeseries(self) -> pd.DataFrame:
        """Return metadata for all public water-level time series."""
        r = self.session.get(f"{WATSON_BASE_URL}/timeseries/", timeout=60)
        r.raise_for_status()
        df = pd.DataFrame(r.json())
        return df[df["tstype_name"] == "Vandstand"]

    def get_gwl_timeseries(
        self,
        ts_id: int,
        start: str = "1990-01-01",
        stop: str = "2026-12-31",
    ) -> pd.DataFrame:
        """
        Download GWL for one time series as means per UTC day (the ERA5 day).

        Returns DataFrame with a tz-naive daily DatetimeIndex and column 'GWL'.

        Why the API's hourly aggregation and not its daily one: ``agg=day``
        always bins by the Danish calendar day and stamps every bin at local
        midnight -- for a logger that is the mean of that local day, but a
        well read once a day AT local midnight comes back identically stamped,
        and that single reading was taken at 22:00/23:00 UTC of the day
        BEFORE. No daily labelling is right for both (checked on DK_26493,
        whose record switches between the two on 2025-07-04: with the old
        labels, logger days sat a day early while the midnight readings were
        right). ``agg=hour`` keeps each bin's exact time, so averaging the
        bins per UTC day is correct for both.
        """
        hourly = self.get_gwl_hourly(ts_id, start=start, stop=stop)
        if hourly.empty:
            return pd.DataFrame()
        df = daily_utc_mean(hourly).to_frame("GWL")
        df.index.name = None
        return df

    def get_gwl_months(self, ts_id: int) -> list[str]:
        """'YYYY-MM' of every month with data. The API's monthly aggregate is
        ~5 kB per series (0.15 s), so a record's span and coverage come without
        downloading the record."""
        r = self.session.get(
            f"{WATSON_BASE_URL}/data/timeseriesV2/{ts_id}",
            params={"start": "1900-01-01", "stop": "2100-01-01", "agg": "month",
                    "aggfunc": "avg"},
            timeout=60,
        )
        r.raise_for_status()
        data = r.json()
        # stamps are local midnight of the month's first day: '2014-01-01T00:00:00+01:00'
        return sorted({x[:7] for x, y in zip(data.get("x") or [], data.get("y") or [],
                                             strict=False) if y is not None})

    def get_gwl_hourly(self, ts_id: int, start: str = "1990-01-01",
                       stop: str = "2026-12-31") -> pd.Series:
        """The API's hourly bins (``agg=hour``, mean of the readings in each
        hour) with a tz-naive UTC index. Loggers give up to 24 per day, wells
        read once a day one; see ``get_gwl_timeseries`` for why the daily
        values are built from these."""
        r = self.session.get(
            f"{WATSON_BASE_URL}/data/timeseriesV2/{ts_id}",
            params={"start": start, "stop": stop, "agg": "hour", "aggfunc": "avg"},
            timeout=180,
        )
        r.raise_for_status()
        data = r.json()
        if not data.get("x"):
            return pd.Series(dtype=float, name="GWL")
        s = pd.Series(data["y"], index=pd.to_datetime(data["x"], utc=True), dtype=float,
                      name="GWL").dropna()
        s.index = s.index.tz_localize(None)
        return s.sort_index()

    def fetch_locations(
        self,
        output_root: Path,
        cache_filename: str = "watson_locations.csv",
        force_reload: bool = False,
        groundwater_only: bool = True,
    ) -> gpd.GeoDataFrame:
        """
        Fetch all locations with a non-null terrainlevel and a real
        (non-calculated) water-level time series.

        The API serves water levels of every kind, so by default the result is
        narrowed to datum-referenced *groundwater* stations via
        :func:`station_filter.filter_groundwater_locations` — without it about
        40% of the returned stations are streams, lakes and wetlands. Pass
        ``groundwater_only=False`` for the unfiltered table.

        The **cache is written unfiltered**; the filter is applied on the way
        out, so flipping *groundwater_only* needs no re-download. Result is
        cached at <output_root>/static/<cache_filename>; subsequent calls
        return the cached CSV unless *force_reload* is True.
        """
        cache_path = Path(output_root) / "static" / cache_filename

        if cache_path.exists() and not force_reload:
            df_locs = pd.read_csv(cache_path, index_col=0)
        else:
            df_locs = self.get_all_locations()
            df_locs = df_locs[~df_locs["terrainlevel"].isna()]

            df_tss = self.get_all_waterlevel_timeseries()
            df_locs = df_locs.join(df_tss.set_index("loc_id"), on="loc_id", how="inner")
            df_locs = df_locs[~df_locs["is_calculated"]].reset_index(drop=True)

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df_locs.to_csv(cache_path)

        if groundwater_only:
            df_locs = filter_groundwater_locations(df_locs).reset_index(drop=True)

        return gpd.GeoDataFrame(
            df_locs,
            geometry=gpd.points_from_xy(df_locs["lon"], df_locs["lat"]),
            crs="EPSG:4326",
        )

    def download_gwl(
        self,
        df_locs: pd.DataFrame,
        dynamic_dir: Path,
        start: str = "1990-01-01",
        stop: str = "2027-12-31",
        min_rows: int = 200,
        force_overwrite: bool = False,
        download: bool = True,
        attempts_log: Path | None = None,
    ) -> pd.DataFrame:
        """
        Download daily GWL time series for every location in *df_locs* and
        save each as <dynamic_dir>/DK_<ts_id>.csv.

        A log file (default: <dynamic_dir>/download_attempts.csv) records every
        attempted ts_id alongside the number of rows returned. Locations already
        in the log — including those that were too short to save — are skipped on
        subsequent runs, preventing repeated failed downloads.

        Parameters
        ----------
        download : bool
            Set to False to skip downloading entirely and just return df_locs
            filtered to files already on disk.
        attempts_log : Path | None
            Path to the CSV tracking file. Defaults to
            <dynamic_dir>/download_attempts.csv.
        force_overwrite : bool
            Ignore the attempts log and re-download everything.

        Returns *df_locs* filtered to locations that have a valid CSV on disk.
        """


        dynamic_dir = Path(dynamic_dir)
        dynamic_dir.mkdir(parents=True, exist_ok=True)

        existing_ids = {int(f.stem.split("_")[1]) for f in dynamic_dir.glob("DK_*.csv")}

        if not download:
            return df_locs[df_locs["ts_id"].isin(existing_ids)].reset_index(drop=True)

        log_path = Path(attempts_log) if attempts_log else dynamic_dir.parent / "meta" / "download_attempts.csv"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and not force_overwrite:
            attempted_ids = set(pd.read_csv(log_path)["ts_id"].astype(int))
        else:
            attempted_ids = set()

        skip_ids = set() if force_overwrite else (existing_ids | attempted_ids)
        missing  = df_locs[~df_locs["ts_id"].isin(skip_ids)]

        if missing.empty:
            print(f"No new GWL downloads needed "
                  f"({len(existing_ids)} files, {len(attempted_ids)} previously attempted).")
        else:
            print(f"Downloading {len(missing)} / {len(df_locs)} GWL time series ...")
            new_attempts: list[dict] = []
            for _, row in tqdm(missing.iterrows(), total=len(missing), desc="WatsonC GWL"):
                ts_id    = int(row["ts_id"])
                out_path = dynamic_dir / f"DK_{ts_id}.csv"
                df_wl    = self.get_gwl_timeseries(ts_id, start=start, stop=stop)
                n_rows   = len(df_wl)
                if n_rows > min_rows:
                    df_wl = df_wl.resample("D").median()
                    df_wl.index.name = None
                    df_wl.to_csv(out_path)
                new_attempts.append({"ts_id": ts_id, "n_rows": n_rows})

            df_attempts = pd.DataFrame(new_attempts)
            if log_path.exists() and not force_overwrite:
                df_attempts.to_csv(log_path, mode="a", header=False, index=False)
            else:
                df_attempts.to_csv(log_path, index=False)

        valid_ids = {int(f.stem.split("_")[1]) for f in dynamic_dir.glob("DK_*.csv")}
        return df_locs[df_locs["ts_id"].isin(valid_ids)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Static feature cache
# ---------------------------------------------------------------------------

STATIC_CACHE_FILENAME = "static_features_dk.csv"


def save_static(df: pd.DataFrame, output_root: Path, filename: str = STATIC_CACHE_FILENAME) -> Path:
    """Save the static feature DataFrame to <output_root>/static/<filename>."""
    path = Path(output_root) / "static" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"Saved static features: {path}  ({len(df)} rows, {len(df.columns)} cols)")
    return path


def load_static(output_root: Path, filename: str = STATIC_CACHE_FILENAME) -> pd.DataFrame:
    """Load the cached static feature DataFrame from <output_root>/static/<filename>."""
    path = Path(output_root) / "static" / filename
    df = pd.read_csv(path, index_col=0)
    print(f"Loaded static features: {path}  ({len(df)} rows, {len(df.columns)} cols)")
    return df


# ---------------------------------------------------------------------------
# DEM download
# ---------------------------------------------------------------------------

def download_copdem(
    bbox: dict[str, float],
    output_path: Path,
    api_key: str = "",
) -> Path:
    """
    Download Copernicus DEM GLO-30 for a bounding box via OpenTopography.

    Parameters
    ----------
    bbox : dict with keys south, north, west, east
    output_path : destination GeoTIFF path
    api_key : OpenTopography API key (free at portal.opentopography.org)

    Returns the path to the downloaded file (skips download if it exists).
    """
    output_path = Path(output_path)
    if output_path.exists():
        print(f"DEM already exists: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    params = {
        "demtype": "COP30",
        "outputFormat": "GTiff",
        "API_Key": api_key,
        **bbox,
    }
    print(f"Downloading CopDEM {bbox} ...")
    r = requests.get(
        "https://portal.opentopography.org/API/globaldem",
        params=params,
        stream=True,
        timeout=300,
    )
    r.raise_for_status()
    with open(output_path, "wb") as f:
        f.writelines(r.iter_content(chunk_size=8192))
    print(f"Saved {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")
    return output_path


# ---------------------------------------------------------------------------
# SAGA terrain processing
# ---------------------------------------------------------------------------

def run_saga_terrain(
    dem_path: Path,
    out_dir: Path,
    saga_cmd: str = "saga_cmd",
    slope_file:  str = SAGA_SLOPE_FILE,
    aspect_file: str = SAGA_ASPECT_FILE,
    c_gene_file: str = SAGA_C_GENE_FILE,
    c_plan_file: str = SAGA_C_PLAN_FILE,
    c_long_file: str = SAGA_C_LONG_FILE,
    flow_file:   str = SAGA_FLOW_FILE,
    tri_file:    str = SAGA_TRI_FILE,
    ci_file:     str = SAGA_CI_FILE,
    mrn_file:    str = SAGA_MRN_FILE,
) -> None:
    """
    Run SAGA CLI tools to derive terrain attributes from a DEM.

    Tools used:
      ta_morphometry 0  — slope, aspect, general/plan/longitudinal curvature
      ta_hydrology   0  — flow accumulation
      ta_morphometry 16 — terrain ruggedness index (TRI)
      ta_morphometry 1  — convergence index (CI)
      ta_hydrology   23 — mass redistribution number (MRN)

    Parameters
    ----------
    dem_path : input DEM GeoTIFF
    out_dir  : directory for output .sdat files
    saga_cmd : path or name of the saga_cmd executable
    """
    dem = str(dem_path)
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)

    def _run(args: list[str]) -> None:
        result = subprocess.run([saga_cmd] + args, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"SAGA failed:\n{result.stderr}")

    slope  = str(d / slope_file)
    aspect = str(d / aspect_file)
    c_gene = str(d / c_gene_file)
    c_plan = str(d / c_plan_file)
    c_long = str(d / c_long_file)
    flow   = str(d / flow_file)
    tri    = str(d / tri_file)
    ci     = str(d / ci_file)
    mrn    = str(d / mrn_file)

    print("SAGA: slope, aspect, curvatures ...")
    _run([
        "ta_morphometry", "0",
        f"-ELEVATION={dem}",
        f"-SLOPE={slope}",
        f"-ASPECT={aspect}",
        f"-C_GENE={c_gene}",
        f"-C_PLAN={c_plan}",
        f"-C_LONG={c_long}",
        "-METHOD=6",
        "-UNIT_SLOPE=0",
        "-UNIT_ASPECT=0",
    ])

    print("SAGA: flow accumulation ...")
    _run([
        "ta_hydrology", "0",
        f"-ELEVATION={dem}",
        f"-FLOW={flow}",
        "-FLOW_UNIT=0",
    ])

    print("SAGA: TRI ...")
    _run(["ta_morphometry", "16", f"-DEM={dem}", f"-TRI={tri}"])

    print("SAGA: convergence index ...")
    _run(["ta_morphometry", "1", f"-ELEVATION={dem}", f"-RESULT={ci}"])

    print("SAGA: mass redistribution number ...")
    _run(["ta_hydrology", "23", f"-DEM={dem}", f"-MRN={mrn}"])

    print("SAGA terrain processing complete.")


# ---------------------------------------------------------------------------
# Shared raster helper
# ---------------------------------------------------------------------------

def _nearest_valid(src, x: float, y: float, nodata=255, max_radius: int = 50):
    """Return the nearest non-nodata pixel value, searching outward."""
    b = src.bounds
    if not (b.left <= x <= b.right and b.bottom <= y <= b.top):
        return np.nan
    row, col = src.index(x, y)
    for r in range(1, max_radius + 1):
        row_min = max(0, row - r)
        row_max = min(src.height, row + r + 1)
        col_min = max(0, col - r)
        col_max = min(src.width, col + r + 1)
        window = Window(col_off=col_min, row_off=row_min,
                        width=col_max - col_min, height=row_max - row_min)
        data = src.read(1, window=window)
        valid = data != nodata
        if np.any(valid):
            vr, vc = np.where(valid)
            d2 = (vr + row_min - row) ** 2 + (vc + col_min - col) ** 2
            idx = np.argmin(d2)
            return data[vr[idx], vc[idx]]
    return np.nan


# ---------------------------------------------------------------------------
# 1. Fixed / copied attributes
# ---------------------------------------------------------------------------

def add_fixed_attributes(df: pd.DataFrame, df_watson_locs: pd.DataFrame) -> pd.DataFrame:
    """
    Copy Elevation from WatsonC terrainlevel and fill constant hydrogeology
    columns used by the GEMS dataset schema.
    """
    df = df.copy()
    df["Elevation"]   = df_watson_locs["terrainlevel"].values
    df["HYRAUM_MHD"]  = 1
    df["PreState"]    = "Unknown"
    df["HUEK250_RT"]  = "S"
    df["HUEK250_CT"]  = "P"
    df["HUEK250_DC"]  = "L"
    df["HUEK250_GC"]  = "s"
    return df


# ---------------------------------------------------------------------------
# 2. DEM / terrain morphometry (from SAGA rasters)
# ---------------------------------------------------------------------------

def add_dem_features(
    df: pd.DataFrame,
    output_root: Path,
    dem_dir: str = "dem",
    raster_columns: list[tuple[str, str]] = DEM_RASTER_COLUMNS,
) -> pd.DataFrame:
    """
    Sample SAGA-derived terrain rasters at each well location.

    Rasters must exist in <output_root>/<dem_dir>/ — run run_saga_terrain() first.

    Added columns: DTM20_SL, DTM20_AS, DTM20_GC, DTM20_PLC, DTM20_PRC,
                   DTM20_FA, DTM20_TRI, DTM20_CI, DTM20_MRI
    """
    #TODO Diskrepanz DTM20_GC, DTM20_PLC, DTM20_PRC etc. prüfen
    _NODATA = -99999.0
    df = df.copy()
    coords = list(zip(df["lon"], df["lat"]))
    d = Path(output_root) / dem_dir
    for filename, col in raster_columns:
        with rasterio.open(d / filename) as src:
            sampled = np.array(list(src.sample(coords))).ravel()
            bad = sampled == _NODATA
            for i in np.where(bad)[0]:
                sampled[i] = _nearest_valid(
                    src, df["lon"].iloc[i], df["lat"].iloc[i], nodata=_NODATA
                )
            df[col] = sampled
    return df


# ---------------------------------------------------------------------------
# 3. Corine Land Cover
# ---------------------------------------------------------------------------

def add_corine_features(
    df: pd.DataFrame,
    output_root: Path,
    raster_columns: list[tuple[str, str, str]] = CORINE_RASTER_COLUMNS,
) -> pd.DataFrame:
    """
    Sample Corine Land Cover rasters (EPSG:3035) at each well location.

    Rasters must be in <output_root>/corine/<folder>/DATA/<file>.

    Added columns: CLC_90, CLC_00, CLC_06, CLC_12, CLC_18
    """
    _NODATA = -128
    df = df.copy()
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = transformer.transform(df["lon"].values, df["lat"].values)
    coords_3035 = list(zip(x, y))
    corine_dir = Path(output_root) / "corine"
    for folder, filename, col in raster_columns:
        with rasterio.open(corine_dir / folder / "DATA" / filename) as src:
            sampled = np.array(list(src.sample(coords_3035))).ravel()
            bad = sampled == _NODATA
            for i in np.where(bad)[0]:
                sampled[i] = _nearest_valid(
                    src, x[i], y[i], nodata=_NODATA
                )
            df[col] = sampled
    return df



# ---------------------------------------------------------------------------
# 4. Groundwater recharge (DK-model 2019)
# ---------------------------------------------------------------------------

def add_recharge_feature(
    df: pd.DataFrame,
    output_root: Path,
    filename: str = RECHARGE_FILENAME,
) -> pd.DataFrame:
    """
    Sample the DK-model groundwater recharge raster (EPSG:3035).

    Raster must be at <output_root>/groundwater_recharge/<filename>.

    Added column: GWN1000_GR
    """
    _NODATA = 0
    df = df.copy()
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    x, y = transformer.transform(df["lon"].values, df["lat"].values)
    path = Path(output_root) / "groundwater_recharge" / filename
    with rasterio.open(path, masked=True) as src:
        sampled = np.array(list(src.sample(list(zip(x, y)))))[:, 0]#.ravel()
        bad = sampled == _NODATA
        for i in np.where(bad)[0]:
            sampled[i] = _nearest_valid(
                src, x[i], y[i], nodata=_NODATA
            )
        df["GWN1000_GR"] = sampled

        #df["GWN1000_GR"] = np.array(list(src.sample(list(zip(x, y)))))[:, 0]
    return df





# ---------------------------------------------------------------------------
# 5. HySoG — Hydrological Soil Groups
# ---------------------------------------------------------------------------

def add_hysog_feature(
    df: pd.DataFrame,
    output_root: Path,
    filename: str = HYSOG_FILENAME,
) -> pd.DataFrame:
    """
    Sample HySoG raster (EPSG:4326) at each well location, with nearest-valid
    fallback for coastal points that land on nodata pixels.

    Raster must be at <output_root>/hysog/<filename>.

    Added column: HYSOG_SG
    """
    df = df.copy()
    coords = list(zip(df["lon"].values, df["lat"].values))
    path = Path(output_root) / "hysog" / filename
    with rasterio.open(path, masked=True) as src:
        sampled = np.array(list(src.sample(coords)))[:, 0]
        bad = sampled == 255
        for i in np.where(bad)[0]:
            sampled[i] = _nearest_valid(
                src, df["lon"].iloc[i], df["lat"].iloc[i], nodata=255, max_radius=10
            )
    df["HYSOG_SG"] = sampled
    return df


# ---------------------------------------------------------------------------
# 6. Stream distances (EU-MOHP)
# ---------------------------------------------------------------------------

_CRS = 3035
_DFDD_RIVERS = "BH140"
_HYP_INCLUDE = {1, 2, 3}
_DENSIFY_M   = 200


def _load_rivers(path: Path) -> gpd.GeoDataFrame:
    from shapely import force_2d

    r = gpd.read_file(path).to_crs(_CRS)
    r = r[r["DFDD"] == _DFDD_RIVERS]
    r = r[r["HYP"].isin(_HYP_INCLUDE)]
    r = r[r["STRAHLER"].notna() & (r["STRAHLER"] > 0)]
    r["STRAHLER"] = r["STRAHLER"].astype(int)
    r["geometry"] = r["geometry"].apply(force_2d)
    return r.reset_index(drop=True)


def _load_inland_waters(path: Path, cellsize: int = 30) -> gpd.GeoDataFrame:
    from shapely import force_2d

    iw = gpd.read_file(path).to_crs(_CRS)
    iw = iw[iw["AREA_GEO"] >= cellsize ** 2 * 4].reset_index(drop=True)
    iw["geometry"] = iw["geometry"].apply(force_2d)
    return iw


def _load_coastline(study_area_path: Path):
    from shapely import force_2d

    sa = gpd.read_file(study_area_path).to_crs(_CRS)
    return force_2d(sa.geometry.union_all().boundary)


def _assign_levelpath_ids(rivers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Trace nextdownid chains starting from the highest-longpath segment to assign
    a unique levelpath_id to each mainstem (longest headwater-to-mouth path).
    Matches the R/SQL pipeline that sorts by longpath and follows object_id→nextdownid.
    """
    df = rivers_gdf.sort_values("LONGPATH", ascending=False).reset_index(drop=True)

    obj_to_pos = {oid: pos for pos, oid in enumerate(df["OBJECT_ID"]) if not pd.isna(oid)}

    assigned = np.zeros(len(df), dtype=bool)
    levelpath = np.full(len(df), -1, dtype=int)
    path_id = 0

    for start in tqdm(range(len(df)), desc="Assigning levelpath IDs"):
        if assigned[start]:
            continue
        chain = []
        pos = start
        while pos is not None and not assigned[pos]:
            chain.append(pos)
            assigned[pos] = True
            nid = df.at[pos, "NEXTDOWNID"]
            if pd.isna(nid):
                break
            pos = obj_to_pos.get(nid)
        #print(len(chain))
        levelpath[chain] = path_id
        path_id += 1

    df = df.copy()
    df["levelpath_id"] = levelpath
    return df

def _merge_by_levelpath(rivers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Dissolve segments sharing a levelpath_id into single mainstem geometries."""

    rows = []
    for lid, grp in tqdm(rivers_gdf.groupby("levelpath_id"), desc="Merging levelpaths"):
        u = unary_union(grp.geometry)
        geom = linemerge(u) if u.geom_type != "LineString" else u
        rows.append({"levelpath_id": lid, "geometry": geom})
    return gpd.GeoDataFrame(rows, crs=_CRS)


def _remove_flow_splits(rivers_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    from shapely import STRtree

    geoms = list(rivers_gdf.geometry)
    tree  = STRtree(geoms)
    to_remove = set()
    for i, geom in enumerate(geoms):
        bnd = geom.boundary
        if bnd.is_empty:
            to_remove.add(i)
            continue
        bnd_pts = list(bnd.geoms) if hasattr(bnd, "geoms") else [bnd]
        if all(any(j != i for j in tree.query(pt, predicate="intersects")) for pt in bnd_pts):
            to_remove.add(i)
    return rivers_gdf[[i not in to_remove for i in range(len(rivers_gdf))]].reset_index(drop=True)


def _build_stream_source(rivers_gdf, lakes_gdf, coastline):
    river_union    = unary_union(rivers_gdf.geometry)
    touching_lakes = lakes_gdf[lakes_gdf.intersects(river_union)]
    parts = [river_union, coastline] + (list(touching_lakes.geometry) if not touching_lakes.empty else [])
    return unary_union(parts)


def _stream_distances(points, stream_source) -> np.ndarray:
    from shapely import STRtree, force_2d

    src_2d = force_2d(stream_source)
    geoms  = list(src_2d.geoms) if hasattr(src_2d, "geoms") else [src_2d]
    tree   = STRtree(geoms)
    pts_2d = [force_2d(p) for p in points]
    idx    = tree.nearest(pts_2d)
    return np.array([p.distance(geoms[i]) for p, i in zip(pts_2d, idx)])


def add_stream_distances(
    df: pd.DataFrame,
    output_root: Path,
    strahler_orders: list[int] | None = None,
    river_net_path:    str = EU_MOHP_RIVER_NET,
    inland_water_path: str = EU_MOHP_INLAND_WATER,
    study_area_path:   str = EU_MOHP_STUDY_AREA,
) -> pd.DataFrame:
    """
    Compute EU-MOHP stream distances for each Strahler order.

    Shapefiles must be under <output_root>/eu_mohp/.

    Added columns: EU_MOHP_SD_1, EU_MOHP_SD_2, EU_MOHP_SD_3
    """
    mohp_dir = Path(output_root) / "eu_mohp"
    rivers   = _load_rivers(mohp_dir / river_net_path)
    lakes    = _load_inland_waters(mohp_dir / inland_water_path)
    coast    = _load_coastline(mohp_dir / study_area_path)

    if strahler_orders is None:
        strahler_orders = [1, 2, 3]

    pts = list(
        gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=4326)
        .to_crs(_CRS)
        .geometry
    )
    min_order = min(strahler_orders)

    df = df.copy()
    for order in strahler_orders:
        sub = rivers[rivers["STRAHLER"] >= order].copy()
        if sub.empty:
            df[f"EU_MOHP_SD_{order}"] = np.nan
            continue
        sub = _assign_levelpath_ids(sub)
        sub = _merge_by_levelpath(sub)
        if order > min_order:
            sub = _remove_flow_splits(sub)
        df[f"EU_MOHP_SD_{order}"] = _stream_distances(pts, _build_stream_source(sub, lakes, coast))

    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(
    output_root: Path = paths.DK_ROOT,
    force_overwrite: bool = False,
    force_overwrite_dynamic: bool = False,
    download_dynamic: bool = True,
) -> pd.DataFrame:
    """
    Run the full static feature pipeline for Danish monitoring wells.

    By default each feature group is skipped if all its columns are already
    present in the cached static CSV. Pass force_overwrite=True to recompute
    everything from scratch.

    Progress is saved after each step so a partial run can be resumed.
    """
    output_root = Path(output_root)

    # ── Watson locations + GWL downloads ─────────────────────────────────
    watson  = WatsonCAPI()
    df_locs = watson.fetch_locations(output_root, force_reload=force_overwrite)
    df_locs = watson.download_gwl(
        df_locs, output_root / "dynamic_groundwater",
        force_overwrite=force_overwrite_dynamic,
        download=download_dynamic,
    )
    df_locs = df_locs[df_locs["lat"] < 58] #Filter out stations in norway

    # ── Load or initialise static DataFrame ──────────────────────────────
    static_path = output_root / "static" / STATIC_CACHE_FILENAME
    if static_path.exists() and not force_overwrite:
        df = load_static(output_root)
    else:
        df = df_locs[["lon", "lat", "ts_id", "loc_id"]].copy()
    df = df[df["lat"] < 58] #Filter out stations in norway

    def _needs(*cols: str) -> bool:
        """True if any column is missing from df (or force_overwrite is set)."""
        return force_overwrite or not all(c in df.columns for c in cols)

    # ── Feature steps ─────────────────────────────────────────────────────
    fixed_cols  = ["Elevation", "HYRAUM_MHD", "PreState",
                   "HUEK250_RT", "HUEK250_CT", "HUEK250_DC", "HUEK250_GC"]
    dem_cols    = [col for _, col in DEM_RASTER_COLUMNS]
    corine_cols = [col for _, _, col in CORINE_RASTER_COLUMNS]
    sd_cols     = ["EU_MOHP_SD_1", "EU_MOHP_SD_2", "EU_MOHP_SD_3"]

    steps = [
        (fixed_cols,      "Fixed attributes",        lambda: add_fixed_attributes(df, df_locs)),
        (dem_cols,        "DEM / terrain features",  lambda: add_dem_features(df, output_root)),
        (corine_cols,     "Corine land cover",       lambda: add_corine_features(df, output_root)),
        (["GWN1000_GR"],  "Groundwater recharge",    lambda: add_recharge_feature(df, output_root)),
        (["HYSOG_SG"],    "HySoG soil groups",       lambda: add_hysog_feature(df, output_root)),
        (sd_cols,         "Stream distances",         lambda: add_stream_distances(df, output_root)),
    ]

    for cols, label, fn in steps:
        if _needs(*cols):
            print(f"Adding {label} ...")
            df = fn()
            save_static(df, output_root)
        else:
            print(f"Skipping {label} (already present)")

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build Denmark static feature dataset")
    parser.add_argument("--output-root", default=str(paths.DK_ROOT))
    parser.add_argument("--force", action="store_true", help="Recompute all static features")
    parser.add_argument("--force-dynamic", action="store_true", help="Re-download all GWL time series")
    parser.add_argument("--no-dynamic", action="store_true", help="Skip GWL download, use existing files only")
    args = parser.parse_args()

    main(
        output_root=Path(args.output_root),
        force_overwrite=args.force,
        force_overwrite_dynamic=args.force_dynamic,
        download_dynamic=not args.no_dynamic,
    )
