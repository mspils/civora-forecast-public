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


#: Recorded by Germany, absent in Denmark. Included only when
#: ``statics.include_ger_only`` is set, i.e. for a Germany-only run.
#:
#: Deliberately excluded even then: ``Easting``/``Northing`` (the variables the
#: spatial cross-validation is built on -- as features they invite memorising
#: position), ``Proj_ID`` and ``Operator`` (administrative, a proxy for which
#: agency took the reading rather than for the aquifer), and ``HUEK250_HU``
#: (239 levels over 383 blocks).
GER_ONLY_NUMERIC: dict[str, tuple[str, str | None]] = {
    "ger_depth": ("Depth", "log1p"),                 # borehole depth, m
    "ger_scr_length": ("ScrLength", "log1p"),        # screen length, m
    "ger_filter_top": ("UpFilter", None),
    "ger_filter_bottom": ("LoFilter", None),
    "ger_huek_k": ("HUEK250_K", None),               # permeability class, ordinal
    "ger_swr_pr": ("SWR_PR", None),                  # percolation rate
    "ger_tpi": ("DTM20_TPI", None),                  # topographic position
    "ger_mohp_dsd1": ("EU_MOHP_DSD_1", "log1p"),     # divide-to-stream distance
    "ger_mohp_dsd2": ("EU_MOHP_DSD_2", "log1p"),
    "ger_mohp_dsd3": ("EU_MOHP_DSD_3", "log1p"),
    "ger_mohp_lp1": ("EU_MOHP_LP_1", None),          # lateral position, 0-10000
    "ger_mohp_lp2": ("EU_MOHP_LP_2", None),
    "ger_mohp_lp3": ("EU_MOHP_LP_3", None),
}

#: Nominal GER-only columns, one-hot over levels that clear a frequency floor.
GER_ONLY_NOMINAL: tuple[str, ...] = (
    "AquiferMed",        # 4 levels: porous / fractured / karstic / unknown
    "MUNDIALIS_LU",      # 27 land-use classes
    "GMK1000_GU",        # 22 geomorphological units
    "BUEK1000_RSA",      # 66 soil associations
    "HUMUS1000_OC",      # 13 organic-carbon bands
    "DTM20_FD",          # 8 D8 flow directions
)

#: A nominal level appearing in fewer than this share of wells is folded into
#: "other". With 383 German blocks, a one-hot column carrying thirty wells is
#: noise with a name.
NOMINAL_MIN_SHARE = 0.02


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


def _add_ger_only(raw_ger: pd.DataFrame, feat: pd.DataFrame, schema: dict) -> None:
    """Append the columns Germany records and Denmark does not."""
    for name, (col, transform) in GER_ONLY_NUMERIC.items():
        if col not in raw_ger.columns:
            continue
        v = pd.to_numeric(raw_ger[col], errors="coerce").to_numpy(dtype=float)
        if transform == "log1p":
            v = np.log1p(np.clip(v, 0, None))
        median = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
        feat[f"f_{name}"] = np.where(np.isfinite(v), v, median)
        # These are genuinely missing for many German wells too -- Depth is 29%
        # NaN, the filter depths 55% -- so the indicator carries real signal
        # about what kind of well it is, not just about the file.
        if not np.isfinite(v).all():
            feat[f"f_{name}_missing"] = (~np.isfinite(v)).astype(float)
        schema["ger_only_numeric"][name] = {
            "column": col, "transform": transform, "impute_median": median,
            "missing_share": float((~np.isfinite(v)).mean()),
        }

    for col in GER_ONLY_NOMINAL:
        if col not in raw_ger.columns:
            continue
        vals = raw_ger[col].astype("string")
        share = vals.value_counts(normalize=True, dropna=True)
        keep = [lv for lv, f in share.items() if f >= NOMINAL_MIN_SHARE]
        for lv in keep:
            feat[f"f_{col.lower()}_{_slug(lv)}"] = (vals == lv).astype(float)
        feat[f"f_{col.lower()}_other"] = (~vals.isin(keep)).astype(float)
        schema["ger_only_nominal"][col] = {
            "levels_kept": [str(k) for k in keep], "n_levels": int(vals.nunique()),
            "min_share": NOMINAL_MIN_SHARE,
        }


def _slug(value) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")[:24]


def build(cfg: Config) -> tuple[pd.DataFrame, dict]:
    """The harmonised static matrix and the schema that reproduces it."""
    raw = _raw_table()
    check_allowed(NUMERIC[k][0] for k in NUMERIC)

    source = raw["source"].to_numpy()
    is_dk = source == "dk"
    feat = pd.DataFrame(index=raw.index)
    schema: dict = {"numeric": {}, "categorical": {}, "ger_only_numeric": {},
                    "ger_only_nominal": {},
                    "country_auc_max": cfg.statics.country_auc_max,
                    "include_ger_only": bool(cfg.statics.include_ger_only)}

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

    if cfg.statics.include_ger_only:
        # Restrict to German wells before adding their exclusive columns.
        # Keeping the Danish rows would make every "missing" indicator a perfect
        # country flag -- 1 for every Danish well, 0 for every German one --
        # which is the country dummy this module exists to avoid, arriving
        # through the back door. A Germany-only run has no use for Danish rows
        # anyway.d",d",d",d",
        keep = source == "ger"
        feat, source = feat[keep], source[keep]
        ge = pd.read_csv(paths.GER_STATIC_CSV).drop_duplicates("MW_ID").set_index("MW_ID")
        _add_ger_only(ge.reindex(feat.index), feat, schema)
        schema["restricted_to"] = "ger"

    # A column that is constant across the pool carries no information and only
    # costs a parameter; dropping it here keeps the design matrix honest.
    dropped = [c for c in feat.columns if feat[c].nunique(dropna=False) <= 1]
    feat = feat.drop(columns=dropped)
    schema["dropped_zero_variance"] = dropped
    schema["columns"] = list(feat.columns)

    feat.insert(0, "source", source)
    return feat.reset_index(), schema


def write(cfg: Config, *, force: bool = False) -> pd.DataFrame:
    out = paths.statics_file(cfg.statics.include_ger_only)
    if out.exists() and not force:
        print(f"  statics: cached ({out.name}, {out.stat().st_size / 1e3:.0f} kB)")
        return pd.read_parquet(out)

    paths.ensure_dirs()
    feat, schema = build(cfg)
    feat.to_parquet(out, index=False)
    paths.statics_schema_file(cfg.statics.include_ger_only).write_text(
        json.dumps(schema, indent=2))

    ranked = [k for k, v in schema["numeric"].items() if v["within_country_rank"]]
    print(f"  statics: {len(feat)} wells x {len(schema['columns'])} features")
    print(f"    DK-vs-GER separability (diagnostic; rank transform at AUC > "
          f"{cfg.statics.country_auc_max}): {ranked or 'none ranked, all raw'}")
    for k, v in sorted(schema["numeric"].items(), key=lambda kv: -kv[1]["country_auc"]):
        mark = "rank" if v["within_country_rank"] else "raw "
        print(f"      {k:14s} AUC {v['country_auc']:.3f}  -> {mark}")
    if schema["dropped_zero_variance"]:
        print(f"    dropped zero-variance: {schema['dropped_zero_variance']}")
    if cfg.statics.include_ger_only:
        n_num = len(schema["ger_only_numeric"])
        n_nom = sum(len(v["levels_kept"]) + 1 for v in schema["ger_only_nominal"].values())
        print(f"    GER-only: {n_num} numeric + {n_nom} one-hot columns "
              f"({', '.join(sorted(schema['ger_only_nominal']))})")
    return feat


def load(cfg: Config | None = None) -> pd.DataFrame:
    """The static matrix this config asks for.

    Two files exist: the shared one, and the Germany-only one carrying the
    columns Denmark does not record. Which is loaded follows from the config
    rather than from the caller, so a Germany-only run cannot accidentally be
    scored against the shared matrix or the reverse.
    """
    ger_only = bool(cfg.statics.include_ger_only) if cfg is not None else False
    return pd.read_parquet(paths.statics_file(ger_only))


def feature_columns(df: pd.DataFrame | None = None) -> list[str]:
    df = load() if df is None else df
    return [c for c in df.columns if c.startswith("f_")]
