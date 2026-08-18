"""Static features for the civica threshold study, prepared for a small sample.

The benchmark showed that the correction that works is inflating a stub's scale
by the interannual variance it cannot observe, and that the pooled interannual
share (0.52) is a poor stand-in: across donors it runs from 0.22 at the 10th
percentile to 0.84 at the 90th. Predicting that share per well is what M1 is
for, and this module builds its feature matrix.

Two things need care at n ~ 90 independent sites:

**CORINE is nominal, not ordinal.** ``CLC_*`` hold CORINE 100 m *grid codes*
(1-44), sampled straight from the raster. Correlating them as numbers is
meaningless -- code 35 is not "more" than 23 -- yet doing so makes them look
like the second-strongest predictors of interannual share. They are grouped
here to CORINE level 1 (artificial / agricultural / forest & semi-natural /
wetland / water) and one-hot encoded against the largest class, which turns 14
sparse codes into 2-3 usable indicators.

**Record length must not be a feature.** ``span_years`` correlates with the
fitted interannual share at r = 0.46, but that is an estimation artefact -- a
longer record simply samples more years, so more interannual variance is
*observed*. It is excluded by construction, and listed in LEAKY so a future
caller cannot reintroduce it by accident.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# CORINE 100 m grid codes -> level 1. Ranges are the standard CLC nomenclature
# ordering (1-11 artificial, 12-22 agricultural, 23-34 forest & semi-natural,
# 35-39 wetlands, 40-44 water).
CLC_LEVEL1_BOUNDS = [
    (1, 11, "artificial"),
    (12, 22, "agricultural"),
    (23, 34, "forest_seminatural"),
    (35, 39, "wetland"),
    (40, 44, "water"),
]

# Columns that do not survive an audit of the DK static table (2067 wells).
# Kept as a named block with reasons rather than silently omitted, because the
# same columns are fed to the GER/combined forecasting models and the DK half
# of `combined` inherits every one of these.
BROKEN = {
    "DTM20_SL":  "p25-p100 all ~1.5708 (pi/2): >75% of wells report a 90 deg slope",
    "DTM20_GC":  "curvature spans +/-3.8e8; physical range is order 1e-3..1",
    "DTM20_PRC": "curvature spans +/-2.6e8",
    "DTM20_PLC": "curvature spans +/-5e4",
    "DTM20_FA":  "7.7e-8..4.8e-6; flow accumulation is an upstream-cell count (>=1)",
    "HYRAUM_MHD": "single distinct value across all wells",
}

# Nominal class codes stored as integers. Same trap as CLC: the magnitude is
# meaningless, so they are one-hot encoded rather than used as numbers.
NOMINAL = {
    "HYSOG_SG": "hysog",       # HYSOG hydrologic soil group, codes {2,3,12,13}
    "GWN1000_GR": "gwn",       # groundwater recharge class, codes {115,190,211,225}
}

# Aspect is a compass direction in radians: 0 and 2*pi are the SAME direction,
# so a linear model must see sin/cos rather than the raw angle.
CIRCULAR = {"DTM20_AS": "aspect"}

# Features that encode how much data a well has rather than what kind of well
# it is. Predicting a fitted quantity from its own sample size is circular.
LEAKY = {"span_years", "n_obs", "coverage", "min_month_years", "months_observed",
         "missing_frac", "frac_missing_structural", "n_gaps", "max_gap_days"}

# Default predictors. Deliberately short: with ~90 independent sites, 15
# features clear |r| > 0.3 by chance alone and the benchmark already showed
# unfitted estimators beating fitted ones on the upper tail.
DEFAULT_FEATURES = [
    "EU_MOHP_SD_3",   # distance to stream / divide, Strahler order 3 -- how
                      # tightly the well is coupled to drainage, and so how
                      # persistent its year-to-year anomalies are (r = 0.60)
    "terrainlevel",   # surveyed ground level (r = 0.48)
    "log_depth_m",    # log1p(terrainlevel - median GWL). The strongest physical control
                      # on the interannual share: GER wells deeper than 5 m sit
                      # at frac_interannual = 0.685 against 0.481 for shallower ones, with a
                      # seasonal cycle damped from 0.97 to 0.57 sd. A median is
                      # n-stable so a short stub estimates it fine -- but note the
                      # mild train/test mismatch: donor depth comes from a full
                      # record while a target's comes from its stub, whose median
                      # is seasonally biased by ~0.13 m for a Nov-Jun window.
                      # LOG, not raw: depth is skewed (DK median 4.8 m, max 42 m)
                      # and the correlation with the interannual share is +0.41
                      # on the log scale against +0.32 raw, in both countries.
                      # Fed raw, a linear model is dominated by a few deep wells
                      # and the feature makes M1 worse rather than better.
    "DTM20_TRI",      # terrain ruggedness; the one DTM20 column that audits clean
    "clc_agricultural",
    "clc_forest_seminatural",
]


def clc_level1(code):
    """CORINE grid code -> level-1 class name, NaN-safe."""
    if pd.isna(code):
        return "unknown"
    c = int(code)
    for lo, hi, name in CLC_LEVEL1_BOUNDS:
        if lo <= c <= hi:
            return name
    return "unknown"


def build_features(inv, static_csv, features=None, clc_col="CLC_18"):
    """Feature frame indexed like ``inv``, ready for a linear model.

    Returns ``(X, used)``: numeric columns only, median-imputed, with the CLC
    one-hots already expanded. ``used`` is the feature list actually available,
    so a missing raster column degrades to fewer predictors instead of raising.
    """
    features = list(features or DEFAULT_FEATURES)
    leaky = LEAKY & set(features)
    if leaky:
        raise ValueError(
            f"refusing to use record-length features as predictors: {sorted(leaky)} "
            "-- these encode how much data a well has, not what kind of well it is"
        )

    st = pd.read_csv(static_csv).drop_duplicates("ts_id").set_index("ts_id")
    src = st.reindex(inv.index)
    # terrainlevel lives on the inventory (from the location table), and is
    # identical to the static table's Elevation column.
    for col in ("terrainlevel", "depth_median_m", "gwl_range", "lon", "lat"):
        if col in inv.columns:
            src[col] = inv[col]

    bad = BROKEN.keys() & set(features)
    if bad:
        raise ValueError(
            "these static columns fail the data audit and must not be used as "
            "predictors: " + "; ".join(f"{k} ({BROKEN[k]})" for k in sorted(bad))
        )

    if "depth_median_m" in src.columns:
        src["log_depth_m"] = np.log1p(pd.to_numeric(src["depth_median_m"],
                                                    errors="coerce").clip(lower=0))

    for col, prefix in NOMINAL.items():
        if col in st.columns:
            src = src.join(pd.get_dummies(st[col].reindex(inv.index),
                                          prefix=prefix).astype(float))
    for col, prefix in CIRCULAR.items():
        if col in st.columns:
            ang = pd.to_numeric(st[col].reindex(inv.index), errors="coerce")
            src[f"{prefix}_sin"] = np.sin(ang)
            src[f"{prefix}_cos"] = np.cos(ang)

    if clc_col in st.columns:
        lvl = st[clc_col].reindex(inv.index).map(clc_level1)
        dummies = pd.get_dummies(lvl, prefix="clc").astype(float)
        src = src.join(dummies)

    used = [f for f in features if f in src.columns]
    missing = [f for f in features if f not in src.columns]
    if missing:
        print(f"  statics: dropping unavailable features {missing}")

    X = src[used].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    # Drop zero-variance columns. DTM20_SL is constant at 1.57 (~pi/2) for every
    # DK well in the static table, so it carries no information and would divide
    # by zero on standardisation.
    const = [c for c in X.columns if float(X[c].std()) < 1e-12]
    if const:
        print(f"  statics: dropping constant features {const}")
        X = X.drop(columns=const)
        used = [f for f in used if f not in const]
    return X, used


def clc_summary(inv, static_csv, clc_col="CLC_18"):
    """Level-1 class counts, for checking a fit has enough of each."""
    st = pd.read_csv(static_csv).drop_duplicates("ts_id").set_index("ts_id")
    return st[clc_col].reindex(inv.index).map(clc_level1).value_counts()
