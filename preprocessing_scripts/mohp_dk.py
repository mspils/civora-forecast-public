"""
MOHP (Macro-scale Overland Height Profile) for the Danish islands.

Usage:
    from mohp_dk import compute_mohp
    result_df = compute_mohp(df)   # df must have 'lat' and 'lon' columns (EPSG:4326)

Output columns added per Strahler order N:
    stream_distance_N         metres to nearest stream
    divide_stream_distance_N  stream_distance + distance to watershed divide
    lateral_position_N        stream_distance / divide_stream_distance  (0=stream, 1=divide)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import MultiPoint
from shapely.ops import unary_union, voronoi_diagram

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
RIVER_NET_PATH = "input_data/73811/Results/EU-Hydro.shp/HYDRO/River_Net_l.shp"
STUDY_AREA_PATH = "input_data/hy248pm2476/DNK_adm0.shp"

CRS = 3035  # ETRS89-LAEA — metric, used throughout
DFDD_RIVERS = "BH140"  # EU-Hydro feature code for rivers
HYP_INCLUDE = {1, 2, 3}  # permanent / natural flow (exclude -9999 intermittent)
DENSIFY_M = 200  # metres between Voronoi seed points along streams


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_rivers():
    rivers = gpd.read_file(RIVER_NET_PATH).to_crs(CRS)
    rivers = rivers[rivers["DFDD"] == DFDD_RIVERS]
    rivers = rivers[rivers["HYP"].isin(HYP_INCLUDE)]
    rivers = rivers[rivers["STRAHLER"].notna() & (rivers["STRAHLER"] > 0)]
    rivers["STRAHLER"] = rivers["STRAHLER"].astype(int)
    return rivers.reset_index(drop=True)


def _load_study_area():
    sa = gpd.read_file(STUDY_AREA_PATH).to_crs(CRS)
    return sa.geometry.union_all()


def _points_gdf(df):
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["lon"], df["lat"]),
        crs=4326,
    ).to_crs(CRS)


# ---------------------------------------------------------------------------
# Core geometry helpers
# ---------------------------------------------------------------------------


def _stream_distances(points, rivers_gdf):
    """Nearest distance (m) from each point to any river segment."""
    from shapely import STRtree

    tree = STRtree(rivers_gdf.geometry.values)
    nearest_idx = tree.nearest(np.array(points))
    nearest_geom = rivers_gdf.geometry.values[nearest_idx]
    return np.array([p.distance(g) for p, g in zip(points, nearest_geom)])


def _voronoi_divides(rivers_gdf, study_area):
    """
    Approximate watershed divides as the boundaries of Voronoi regions
    built from points densified along stream segments, clipped to the
    study area.  Returns a single (Multi)LineString.
    """
    seed_pts = []
    for geom in rivers_gdf.geometry:
        if geom.is_empty or geom.length == 0:
            continue
        n_pts = max(2, int(geom.length / DENSIFY_M))
        for i in range(n_pts + 1):
            seed_pts.append(geom.interpolate(i / n_pts, normalized=True))

    if len(seed_pts) < 4:
        return None

    regions = voronoi_diagram(MultiPoint(seed_pts), envelope=study_area)
    boundaries = unary_union([
        r.intersection(study_area).boundary
        for r in regions.geoms
        if not r.intersection(study_area).is_empty
    ])
    return boundaries


def _divide_distances(points, divides):
    """Distance (m) from each point to the nearest watershed divide line."""
    if divides is None or divides.is_empty:
        return np.full(len(points), np.nan)
    return np.array([p.distance(divides) for p in points])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_mohp(df, strahler_orders=None):
    """
    Compute MOHP metrics for every row in *df*.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns 'lat' and 'lon' in EPSG:4326.
    strahler_orders : list[int] | None
        Which Strahler orders to compute.  None = all orders found in data.

    Returns
    -------
    pd.DataFrame
        Original df with added columns for each order N:
        stream_distance_N, divide_stream_distance_N, lateral_position_N
    """
    print("Loading river network ...")
    rivers = _load_rivers()
    study_area = _load_study_area()
    points_gdf = _points_gdf(df)
    pts = list(points_gdf.geometry)

    if strahler_orders is None:
        strahler_orders = sorted(rivers["STRAHLER"].unique())

    print(f"Strahler orders present: {strahler_orders}")

    result = df.copy()

    for order in strahler_orders:
        print(f"  order >= {order} ...", end=" ", flush=True)
        sub = rivers[rivers["STRAHLER"] >= order]
        if sub.empty:
            print("no rivers, skipping")
            continue

        sd = _stream_distances(pts, sub)
        divides = _voronoi_divides(sub, study_area)
        dd = _divide_distances(pts, divides)

        dsd = sd + dd
        lp = np.where(dsd > 0, sd / dsd, np.nan)

        result[f"stream_distance_{order}"] = sd
        result[f"divide_stream_distance_{order}"] = dsd
        result[f"lateral_position_{order}"] = lp
        print("done")

    return result
