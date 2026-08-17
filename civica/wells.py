"""Per-well record statistics, quality gates and spatial keys.

One row per well across both sources. This is where a well is decided to be
usable as a *training* well -- one whose own record is long and complete enough
that its empirical distribution stands in for its climatology, and is therefore
allowed to be a label.

Every statistic is computed over observed values only. Nothing is reindexed and
no gap is filled, so ``coverage`` is a reported property of the record rather
than something repaired before measurement.

Two column groups exist purely to be *gates*, never features:
``ger_depth_m`` / ``ger_aquifer_med`` (Denmark records no borehole geometry, so
using them as predictors would train on a signal that is absent at deployment)
and everything whose expectation drifts with record length.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from civica import paths, pool, spatial
from civica.config import Config

#: Reported per well. q50 anchors depth; the tails are what the study is about.
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99)

#: Depth to water outside this band means the datum, not the aquifer, is wrong.
#: The real pool runs from ~24 m above terrain (artesian) to ~78 m below.
DATUM_BAND_M = (-25.0, 150.0)


def _record_stats(s: pd.Series, structural_gap_days: int) -> dict:
    """Everything derivable from one well's observed series."""
    idx = s.index
    span_days = (idx.max() - idx.min()).days + 1
    step = pool.cadence_days(s)
    expected = span_days / step if step and step > 0 else np.nan

    gaps = np.diff(idx.to_numpy()).astype("timedelta64[D]").astype(float)
    structural = gaps[gaps > structural_gap_days]
    # Share of the *missing* observations that sit in gaps too long to bridge.
    missing = max(span_days - len(s) * step, 0.0)
    frac_structural = float(np.sum(structural - step) / missing) if missing > 0 else 0.0

    months = pd.DataFrame({"m": idx.month, "y": idx.year}).drop_duplicates()
    per_month = months.groupby("m").size()

    out = {
        "n_obs": len(s),
        "start": idx.min(),
        "end": idx.max(),
        "span_years": span_days / 365.25,
        "coverage": float(len(s) / expected) if expected and expected > 0 else np.nan,
        "cadence_days_median": step,
        # Data actually present, in years-equivalent. Cadence-invariant, so the
        # daily and weekly variants gate on the same physical quantity.
        "observed_years": float(len(s) * step / 365.25) if step and step > 0 else np.nan,
        "months_observed": int(per_month.size),
        # The real seasonal gate: the *worst-covered* calendar month. A well
        # that never sees late summer cannot supply an all-season climatology
        # however long it ran.
        "min_month_years": int(per_month.min()) if per_month.size == 12 else 0,
        "n_gaps": int(structural.size),
        "max_gap_days": float(gaps.max()) if gaps.size else 0.0,
        "frac_missing_structural": min(frac_structural, 1.0),
        "gwl_mean": float(s.mean()),
        "gwl_std": float(s.std()),
        "gwl_min": float(s.min()),
        "gwl_max": float(s.max()),
        "gwl_range": float(s.max() - s.min()),
        "gwl_iqr": float(s.quantile(0.75) - s.quantile(0.25)),
    }
    for q in QUANTILES:
        out[f"gwl_q{int(round(q * 100)):02d}"] = float(s.quantile(q))
    return out


def _dk_meta() -> pd.DataFrame:
    """ts_id -> location metadata. ``terrainlevel`` is DK's only depth datum."""
    locs = pd.read_csv(paths.DK_LOCATIONS_CSV).drop_duplicates("ts_id")
    locs = locs.set_index("ts_id")[["loc_id", "loc_name", "boreholeno",
                                    "terrainlevel", "lon", "lat"]]
    locs.index = "DK_" + locs.index.astype(int).astype(str)
    return locs.rename(columns={"terrainlevel": "terrain_m"})


def _ger_meta() -> pd.DataFrame:
    """MW_ID -> metadata. Elevation is the terrain datum; E/N are already LAEA."""
    st = pd.read_csv(paths.GER_STATIC_CSV).drop_duplicates("MW_ID").set_index("MW_ID")
    out = pd.DataFrame(index=st.index)
    out["terrain_m"] = st["Elevation"]
    out["E3035"] = st["Easting (EPSG:3035)"]
    out["N3035"] = st["Northing (EPSG:3035)"]
    out["ger_depth_m"] = st["Depth"]
    out["ger_scr_length_m"] = st["ScrLength"]
    out["ger_aquifer_med"] = st["AquiferMed"]
    lon, lat = spatial.to_wgs84(out["E3035"], out["N3035"])
    out["lon"], out["lat"] = lon, lat
    return out


def build(cfg: Config, *, progress: bool = True) -> pd.DataFrame:
    """Inventory every well in every pool. One row per (well, cadence)."""
    from tqdm import tqdm

    dk_meta, ger_meta = _dk_meta(), _ger_meta()
    rows = []
    for name in ("dk_daily", "dk_weekly", "ger_weekly"):
        df = pool.load(name)
        series = pool.as_series(df)
        for well, s in tqdm(series.items(), desc=f"  {name}", total=len(series),
                            disable=not progress, unit="well"):
            if len(s) < 2:
                continue
            rows.append({"well": well, "pool": name, **_record_stats(s, cfg.quality.structural_gap_days)})

    inv = pd.DataFrame(rows)
    inv["source"] = np.where(inv["well"].str.startswith("DK_"), "dk", "ger")
    inv["site_id"] = inv["well"].str.split("_").str[-1].astype(int)

    meta = pd.concat([dk_meta, ger_meta])
    inv = inv.join(meta.reindex(inv["well"]).reset_index(drop=True))

    # DK coordinates come from the location table in WGS84; project them so both
    # sources share one grid. GER arrives already projected.
    dk = inv["source"] == "dk"
    e, n = spatial.to_laea(inv.loc[dk, "lon"], inv.loc[dk, "lat"])
    inv.loc[dk, "E3035"], inv.loc[dk, "N3035"] = e, n

    inv["depth_median_m"] = inv["terrain_m"] - inv["gwl_q50"]
    inv["depth_min_m"] = inv["terrain_m"] - inv["gwl_q99"]

    inv["block_25km"] = spatial.block_key(inv["E3035"], inv["N3035"], 25.0, inv["source"])
    inv["block_10km"] = spatial.block_key(inv["E3035"], inv["N3035"], 10.0, inv["source"])
    inv["dist_odense_km"] = spatial.haversine_km(
        inv["lon"], inv["lat"], cfg.splits.odense_lon, cfg.splits.odense_lat)

    return _flag_and_gate(inv, cfg)


def _flag_and_gate(inv: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach quality flags and the two eligibility decisions."""
    q = cfg.quality
    inv["flag_no_terrain"] = inv["terrain_m"].isna()
    inv["flag_flatline"] = inv["gwl_range"] < q.min_range_m
    inv["flag_artesian"] = inv["depth_median_m"] < 0
    inv["flag_seasonal_holes"] = inv["min_month_years"] < q.min_month_years
    inv["flag_gappy"] = inv["coverage"] < q.min_coverage
    inv["flag_deep"] = (q.max_depth_water_m is not None) & (
        inv["depth_median_m"] > (q.max_depth_water_m or np.inf))
    # Not "unusual", but "impossible": head 25 m above or 150 m below terrain
    # means the level and the terrain survey are on different datums.
    inv["flag_datum_suspect"] = (
        (inv["depth_median_m"] < DATUM_BAND_M[0]) | (inv["depth_median_m"] > DATUM_BAND_M[1])
    ).fillna(False)

    eligible = (
        (inv["span_years"] >= q.min_span_years)
        & (inv["coverage"] >= q.min_coverage)
        & (inv["min_month_years"] >= q.min_month_years)
        & (inv["observed_years"] >= q.min_observed_years)
        & (inv["gwl_range"] >= q.min_range_m)
        & ~inv["flag_datum_suspect"]
    )
    if q.max_depth_water_m is not None:
        # NaN depth (no terrain survey) fails the gate: an ungated depth cannot
        # be shown to be shallow, and the deployment question is about shallow wells.
        eligible &= inv["depth_median_m"].le(q.max_depth_water_m).fillna(False)
    if q.ger_max_borehole_depth_m is not None:
        deep = inv["ger_depth_m"].gt(q.ger_max_borehole_depth_m).fillna(False)
        eligible &= ~deep
    inv["eligible_train"] = eligible
    inv = _mark_representatives(inv)

    # A target only needs a usable stub and a datum to convert to depth.
    inv["eligible_target"] = (
        (inv["n_obs"] >= cfg.window.min_stub_obs)
        & ~inv["flag_flatline"]
        & ~inv["flag_datum_suspect"]
    )
    return inv


def _mark_representatives(inv: pd.DataFrame) -> pd.DataFrame:
    """One well per borehole: ``is_loc_representative``.

    Several ``ts_id`` can share a ``loc_id`` -- separate filters in one borehole,
    screening the same aquifer a few metres apart. They are near-duplicates, so
    counting them as independent overstates both the training set and the
    precision of any score computed over them. The longest, best-observed record
    is kept; the rest stay in the table, flagged, rather than being deleted.

    Wells with no ``loc_id`` (all of GER) are each their own representative.
    """
    inv = inv.copy()
    inv["is_loc_representative"] = True
    has = inv["loc_id"].notna() & inv["eligible_train"]
    if not has.any():
        return inv
    ranked = (inv[has]
              .sort_values(["observed_years", "n_obs", "well"],
                           ascending=[False, False, True])
              .groupby(["pool", "loc_id"], sort=False)
              .head(1))
    keep = set(zip(ranked["pool"], ranked["well"]))
    inv.loc[has, "is_loc_representative"] = [
        (p, w) in keep for p, w in zip(inv.loc[has, "pool"], inv.loc[has, "well"])]
    return inv


def write(cfg: Config, *, force: bool = False, progress: bool = True) -> pd.DataFrame:
    if paths.WELLS.exists() and not force:
        print(f"  wells: cached ({paths.WELLS.stat().st_size / 1e6:.1f} MB)")
        return pd.read_parquet(paths.WELLS)

    paths.ensure_dirs()
    inv = build(cfg, progress=progress)
    inv.to_parquet(paths.WELLS, index=False)

    for name, g in inv.groupby("pool"):
        el = g[g["eligible_train"]]
        rep = int(el["is_loc_representative"].sum())
        print(f"  {name:11s} {len(g):5d} wells, {len(el):4d} eligible "
              f"({rep} boreholes), {el['block_25km'].nunique():4d} blocks @25km, "
              f"median span {el['span_years'].median():.1f} y")
    return inv


def load(pool_name: str | None = None) -> pd.DataFrame:
    inv = pd.read_parquet(paths.WELLS)
    return inv if pool_name is None else inv[inv["pool"] == pool_name].reset_index(drop=True)


def for_variant(variant: str) -> pd.DataFrame:
    """Inventory rows backing one training variant, deduplicated by well."""
    inv = pd.read_parquet(paths.WELLS)
    return inv[inv["pool"].isin(paths.VARIANT_POOLS[variant])].reset_index(drop=True)
