"""Harmonised cross-country static site features, with the data audit in code.

Two failure modes this module exists to prevent.

**Broken columns.** Several raster-sampled attributes are simply wrong in one
country or the other -- 85% of DK wells report a 90-degree slope, the curvature
columns run to +-1e8, flow accumulation arrives at 1e-7 for what should be a
cell count. They are listed in :data:`BROKEN` with the measurement that
condemned them, and *requesting* one raises rather than silently returning
noise.

**Features that separate the two countries.** Every numeric feature is
*measured* for this: the rank AUC of DK against GER on that feature alone.
``Elevation`` (0.89) and ``GWN1000_GR`` (0.78) identify the country almost
perfectly; the terrain and stream-distance columns sit at 0.51-0.67 and do not.

They are nonetheless used at their **actual values**. An earlier version replaced
the separable ones with within-country percentile ranks, on the argument that
16 000 German cases would otherwise set an absolute coefficient for 611 Danish
ones. That argument did not survive measurement: against the scale-inflation
label, aggregated to blocks, elevation is a real effect in Germany (-0.047 per
100 m, 90% CI [-0.064, -0.029] over 383 blocks) and unmeasurable in Denmark (90%
CI [-0.75, +0.62] over 17 blocks). Ranking would have thrown away a physical
quantity -- metres of elevation, mm/a of recharge -- to guard against a risk this
data cannot demonstrate, and it also distorts the cross-country mapping: DK spans
1-72 m against GER's 1-921 m, so ranking treats a 43 m Danish well like a ~499 m
German one.

The AUC and the encoding decision are still written to ``statics_schema.json`` for
every feature, so the separability is visible even though it is not acted on.
Set ``statics.country_auc_max`` below 1.0 to reinstate the rank transform.

**Genuinely absent features stay absent.** ``GER_ONLY`` columns -- borehole
``Depth``, ``ScrLength``, ``AquiferMed`` -- are a different matter and remain
blocked: Denmark does not record them, so a model leaning on them could not run
at deployment.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from civica import paths
from civica.config import Config

#: column -> why it must never be used. Requesting one raises.
BROKEN: dict[str, str] = {
    "DTM20_SL": "85% of DK wells report pi/2 (a 90 degree slope)",
    "DTM20_GC": "values to +-3.8e8; a Gaussian curvature cannot be that",
    "DTM20_PRC": "values to +-2.6e8",
    "DTM20_PLC": "values to +-5e4",
    "DTM20_FA": "flow accumulation arrives as 7.7e-8..4.8e-6; should be a cell count >= 1",
    "DTM20_MRI": "DK max 1085 vs GER max 7.2 -- not the same quantity in the two tables",
    "HYRAUM_MHD": "one distinct value across all DK wells (assigned as a constant upstream)",
    "PreState": "one distinct value in DK, 9 in GER -- a perfect country indicator",
    "HUEK250_RT": "one distinct value in DK, 3 in GER -- a perfect country indicator",
    "HUEK250_CT": "one distinct value in DK, 4 in GER -- a perfect country indicator",
    "HUEK250_DC": "one distinct value in DK, 2 in GER -- a perfect country indicator",
    "HUEK250_GC": "one distinct value in DK, 6 in GER -- a perfect country indicator",
}

#: Quantities whose *expectation* drifts with how much data a well has. A model
#: trained on 7-month stubs and applied to 3-year stubs would be systematically
#: wrong through any of them, and none is knowable for a newly installed sensor.
LEAKY: frozenset[str] = frozenset({
    "span_years", "n_obs", "observed_years", "coverage", "min_month_years",
    "months_observed", "missing_frac", "frac_missing_structural", "n_gaps",
    "max_gap_days", "gwl_min", "gwl_max", "gwl_range",
})

#: Present only in the GER table. Never predictors -- Denmark records no
#: borehole geometry, so a model leaning on them could not run at deployment.
#: Carried in wells.parquet for gating and for the GER-only ablation.
GER_ONLY: frozenset[str] = frozenset({
    "Depth", "UpFilter", "LoFilter", "ScrLength", "AquiferMed", "HUEK250_K",
    "BUEK1000_RSA", "HUMUS1000_OC", "GMK1000_GU", "SWR_PR", "MUNDIALIS_LU",
    "DTM20_TPI", "DTM20_FD", "HYRAUM_HD", "Proj_ID", "Operator",
})

#: CORINE raster GRID_CODE -> level-1 class. These tables store the 1-44 grid
#: code, not the 3-digit CLC class, so the usual 111/211/311 bounds do not apply.
CLC_LEVEL1: list[tuple[int, int, str]] = [
    (1, 11, "artificial"),
    (12, 22, "agricultural"),
    (23, 34, "forest_seminatural"),
    (35, 39, "wetland"),
    (40, 44, "water"),
]

#: Hydrologic soil groups A-D and the dual A/D-D/D classes. Anything else is a
#: nodata code and is lumped rather than given its own column.
HYSOG_CODES: tuple[int, ...] = (1, 2, 3, 4, 11, 12, 13, 14)

#: Numeric features: output name -> (source column, transform). ``log1p`` is for
#: the heavy right tails (stream distance runs to 21 km, TRI to 29).
NUMERIC: dict[str, tuple[str, str | None]] = {
    "elev": ("Elevation", None),
    "gwn_recharge": ("GWN1000_GR", None),
    "tri": ("DTM20_TRI", "log1p"),
    "ci": ("DTM20_CI", None),
    "mohp_sd1": ("EU_MOHP_SD_1", "log1p"),
    "mohp_sd2": ("EU_MOHP_SD_2", "log1p"),
    "mohp_sd3": ("EU_MOHP_SD_3", "log1p"),
}


def check_allowed(names) -> None:
    """Raise if any requested feature is broken or leaky. The guard has teeth."""
    for n in names:
        if n in BROKEN:
            raise ValueError(f"static column {n!r} is BROKEN and must not be used: {BROKEN[n]}")
        if n in LEAKY:
            raise ValueError(
                f"{n!r} is LEAKY: its expectation drifts with record length, and it is "
                "unknowable for a newly installed sensor.")
        if n in GER_ONLY:
            raise ValueError(
                f"{n!r} exists only in the GER table; using it would train on a signal "
                "that is absent for every Danish deployment well.")


def clc_level1(code) -> str:
    """CORINE grid code -> level-1 class name, ``"unknown"`` outside the table."""
    if not np.isfinite(code):
        return "unknown"
    c = int(code)
    for lo, hi, name in CLC_LEVEL1:
        if lo <= c <= hi:
            return name
    return "unknown"


def country_auc(values: np.ndarray, is_dk: np.ndarray) -> float:
    """Rank AUC of DK against GER on one feature, folded to [0.5, 1].

    0.5 means the feature says nothing about which country a well is in; 1.0
    means it says everything. This is the number that decides neutralisation.
    """
    ok = np.isfinite(values)
    a, b = values[ok & is_dk], values[ok & ~is_dk]
    if len(a) == 0 or len(b) == 0:
        return 0.5
    r = rankdata(np.concatenate([a, b]))
    auc = (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
    return float(max(auc, 1 - auc))


def _within_country_rank(values: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1], computed separately per source."""
    out = np.full(len(values), np.nan)
    for src in np.unique(source):
        m = (source == src) & np.isfinite(values)
        if m.sum() > 1:
            out[m] = (rankdata(values[m]) - 0.5) / m.sum()
        elif m.sum() == 1:
            out[m] = 0.5
    return out


def _raw_table() -> pd.DataFrame:
    """Both static tables, keyed by the global ``well`` id."""
    dk = pd.read_csv(paths.DK_STATIC_CSV, index_col=0).drop_duplicates("ts_id")
    dk.index = "DK_" + dk["ts_id"].astype(int).astype(str)
    dk["source"] = "dk"

    ge = pd.read_csv(paths.GER_STATIC_CSV).drop_duplicates("MW_ID").set_index("MW_ID")
    ge["source"] = "ger"

    shared = [c for c in dk.columns if c in ge.columns and c != "source"]
    out = pd.concat([dk[shared + ["source"]], ge[shared + ["source"]]])
    out.index.name = "well"
    return out


def build(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """The harmonised static matrix and the schema that reproduces it."""
    raw = _raw_table()
    check_allowed(NUMERIC[k][0] for k in NUMERIC)

    source = raw["source"].to_numpy()
    is_dk = source == "dk"
    feat = pd.DataFrame(index=raw.index)
    schema: dict = {"numeric": {}, "categorical": {}, "country_auc_max": cfg.statics.country_auc_max}

    for name, (col, transform) in NUMERIC.items():
        v = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)
        if transform == "log1p":
            v = np.log1p(np.clip(v, 0, None))
        auc = country_auc(v, is_dk)
        neutralise = auc > cfg.statics.country_auc_max
        if neutralise:
            v = _within_country_rank(v, source)
        median = float(np.nanmedian(v))
        feat[f"f_{name}"] = np.where(np.isfinite(v), v, median)
        if not np.isfinite(v).all():
            feat[f"f_{name}_missing"] = (~np.isfinite(v)).astype(float)
        schema["numeric"][name] = {
            "column": col, "transform": transform, "country_auc": round(auc, 4),
            "within_country_rank": bool(neutralise), "impute_median": median,
        }

    # Aspect is circular: 0 and 2*pi are the same direction, so it cannot enter
    # as a scalar without inventing a discontinuity due north.
    asp = pd.to_numeric(raw["DTM20_AS"], errors="coerce").to_numpy(dtype=float)
    feat["f_aspect_sin"] = np.nan_to_num(np.sin(asp))
    feat["f_aspect_cos"] = np.nan_to_num(np.cos(asp))
    schema["categorical"]["aspect"] = {"column": "DTM20_AS", "encoding": "sin/cos"}

    # Hydrologic soil group: a nominal code, so one-hot over a fixed vocabulary
    # taken from both countries. Codes outside the HYSOG legend are nodata.
    hys = pd.to_numeric(raw["HYSOG_SG"], errors="coerce")
    for code in HYSOG_CODES:
        feat[f"f_hysog_{code}"] = (hys == code).astype(float)
    feat["f_hysog_other"] = (~hys.isin(HYSOG_CODES)).astype(float)
    schema["categorical"]["hysog"] = {"column": "HYSOG_SG", "vocabulary": list(HYSOG_CODES)}

    # Land cover, current epoch, at level 1 only: the level-3 classes are far too
    # fine for ~150 independent Danish wells.
    lvl_now = raw["CLC_18"].map(clc_level1)
    lvl_then = raw["CLC_90"].map(clc_level1)
    for _, _, name in CLC_LEVEL1:
        feat[f"f_clc_{name}"] = (lvl_now == name).astype(float)
    # Land-use change is free here and is a genuine hydrological signal
    # (urbanisation changes recharge), available identically in both tables.
    feat["f_clc_changed"] = ((lvl_now != lvl_then) & (lvl_then != "unknown")).astype(float)
    schema["categorical"]["clc"] = {
        "columns": ["CLC_18", "CLC_90"], "encoding": "level-1 one-hot + changed flag",
        "classes": [n for _, _, n in CLC_LEVEL1],
    }

    # A column that is constant across the pool carries no information and only
    # costs a parameter; dropping it here keeps the design matrix honest.
    dropped = [c for c in feat.columns if feat[c].nunique(dropna=False) <= 1]
    feat = feat.drop(columns=dropped)
    schema["dropped_zero_variance"] = dropped
    schema["columns"] = list(feat.columns)

    feat.insert(0, "source", source)
    return feat.reset_index(), schema


def write(cfg: Config, *, force: bool = False) -> pd.DataFrame:
    if paths.STATICS.exists() and not force:
        print(f"  statics: cached ({paths.STATICS.stat().st_size / 1e3:.0f} kB)")
        return pd.read_parquet(paths.STATICS)

    paths.ensure_dirs()
    feat, schema = build(cfg)
    feat.to_parquet(paths.STATICS, index=False)
    paths.STATICS_SCHEMA.write_text(json.dumps(schema, indent=2))

    ranked = [k for k, v in schema["numeric"].items() if v["within_country_rank"]]
    print(f"  statics: {len(feat)} wells x {len(schema['columns'])} features")
    print(f"    DK-vs-GER separability (diagnostic; rank transform at AUC > "
          f"{cfg.statics.country_auc_max}): {ranked or 'none ranked, all raw'}")
    for k, v in sorted(schema["numeric"].items(), key=lambda kv: -kv[1]["country_auc"]):
        mark = "rank" if v["within_country_rank"] else "raw "
        print(f"      {k:14s} AUC {v['country_auc']:.3f}  -> {mark}")
    if schema["dropped_zero_variance"]:
        print(f"    dropped zero-variance: {schema['dropped_zero_variance']}")
    return feat


def load() -> pd.DataFrame:
    return pd.read_parquet(paths.STATICS)


def feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    df = load() if df is None else df
    return [c for c in df.columns if c.startswith("f_")]
