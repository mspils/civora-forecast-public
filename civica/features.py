"""Stub descriptors: what a short record can honestly say about itself.

The discipline here is the whole game, because two different things get confused
under "features that depend on how much data you have":

*Expectation shifts with n.* The observed maximum, minimum, range and any
empirical extreme quantile all grow with the number of observations. A model
trained on seven-month stubs and applied to three-year stubs would be
systematically wrong through them, and none is knowable in advance for a new
sensor. These are banned outright -- :func:`assemble` raises rather than
silently accepting one.

*Unbiased but noisier at small n.* Median, IQR, a robust skew. Only their
variance depends on n, not their expectation. These are safe and are the
backbone of the feature set.

Window descriptors -- duration, start month, climate anomaly -- are deliberately
**included**. They do not contaminate the target; they tell the model which
sampling regime a stub is in, so it can learn how large a correction that regime
needs. Withholding them would force one average correction across regimes, which
is precisely the failure mode a season-only correction shows.

**One departure from the earlier `thresholds/ml.py` feature set:**
``log_iqr_stub_m`` -- the stub's amplitude in metres -- is included. That module
banned absolute mean *and* scale on the grounds that either lets a model key on
well identity. The ban is right for the **mean**, which is a borehole datum and
is not predictable from site descriptors. It is wrong for the **scale**, which
is an amplitude and is comparable across wells: the correlation between
``log(IQR_full/IQR_stub)`` and ``log(IQR_stub)`` is about -0.53, so this is the
feature that lets the model learn regression-to-the-mean in the scale -- and
scale is the dominant correction, since a stub inside a single year sees none of
the interannual variance and recovers only about half the true spread.

**No pooled seasonal cycle.** An earlier design conditioned on a regional
standardised monthly cycle, which would have to be recomputed from each training
fold to avoid leaking. The stub's own month coverage (``mid_month_sin/cos``,
``n_months_seen``, ``frac_year``) carries nearly the same information with no
pooling at all, so the fold-safety problem is designed out rather than managed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Never a feature. Expectation drifts with record length, or unknowable for a
#: new sensor. ``assemble`` raises on any of them.
BANNED: frozenset[str] = frozenset({
    "span_years", "n_obs_full", "observed_years", "coverage", "min_month_years",
    "months_observed", "missing_frac", "frac_missing_structural", "n_gaps",
    "max_gap_days", "stub_max", "stub_min", "stub_range", "med_stub_m",
    "gwl_min", "gwl_max", "gwl_range", "n_target",
})


def stub_features(stub: pd.Series, *, terrain_m: float | None,
                  z_recharge: float, cadence_days: float,
                  antecedent: dict[int, float] | None = None) -> dict[str, float]:
    """Descriptors of one stub window. All of them n-expectation-stable.

    ``antecedent`` maps a lookback in years to the recharge anomaly of the period
    ending where the stub begins. It answers the question the rest of the feature
    set cannot: not "how wet was the window I watched" but "what state was the
    aquifer already in when I started watching". Measured on the current
    features, the level correction has an out-of-sample R-squared of 0.002 on
    Denmark and 0.008 on Denmark plus Germany -- 27x the data changed nothing,
    which is a missing variable, not a missing sample.
    """
    idx = stub.index
    dur = float((idx.max() - idx.min()).days + 1)
    med = float(stub.median())
    q25, q75 = float(stub.quantile(0.25)), float(stub.quantile(0.75))
    iqr = q75 - q25
    p10, p90 = float(stub.quantile(0.10)), float(stub.quantile(0.90))

    # Standardised shape. Bounded quantile spreads, never the sample extremes.
    z = (stub - med) / iqr if iqr > 0 else stub * 0.0
    robust_skew = ((p90 - med) - (med - p10)) / (p90 - p10) if p90 > p10 else 0.0

    # Where the record stopped, relative to itself, and where it was heading.
    # A stub still rising has not yet seen its own peak.
    t_years = (idx - idx.min()).days.to_numpy() / 365.25
    slope = float(np.polyfit(t_years, z.to_numpy(), 1)[0]) if len(stub) > 2 and iqr > 0 else 0.0

    mid_month = idx[len(idx) // 2].month
    start_month = idx.min().month
    has_terrain = terrain_m is not None and np.isfinite(terrain_m)

    out = {
        "duration_days": dur,
        "n_obs_stub": float(len(stub)),
        "obs_density": float(len(stub)) / max(dur / max(cadence_days, 1.0), 1.0),
        "n_months_seen": float(idx.month.nunique()),
        "frac_year": float(min(dur / 365.25, 3.0)),
        "start_month_sin": float(np.sin(2 * np.pi * start_month / 12)),
        "start_month_cos": float(np.cos(2 * np.pi * start_month / 12)),
        "mid_month_sin": float(np.sin(2 * np.pi * mid_month / 12)),
        "mid_month_cos": float(np.cos(2 * np.pi * mid_month / 12)),
        # The departure argued in the module docstring: amplitude, not level.
        "log_iqr_stub_m": float(np.log(max(iqr, 1e-4))),
        "p90p10_over_iqr": float((p90 - p10) / iqr) if iqr > 0 else 0.0,
        "robust_skew_stub": float(robust_skew),
        "trend_iqr_per_year": slope,
        "end_pos_in_stub": float(z.iloc[-1]) if iqr > 0 else 0.0,
        "z_recharge": float(z_recharge) if np.isfinite(z_recharge) else 0.0,
        "z_recharge_missing": 0.0 if np.isfinite(z_recharge) else 1.0,
        # Depth from the STUB, never the full record, so the feature is built
        # identically at training and prediction time.
        "log_depth_stub": float(np.log1p(max(float(terrain_m) - med, 0.0))) if has_terrain else 0.0,
        "depth_missing": 0.0 if has_terrain else 1.0,
        "cadence_weekly": 1.0 if cadence_days > 3 else 0.0,
    }
    # Not `z`: that name holds the standardised stub series above, and rebinding
    # it here works only by accident of ordering.
    for years, z_ante in sorted((antecedent or {}).items()):
        ok = z_ante is not None and np.isfinite(z_ante)
        out[f"z_ante_{years}y"] = float(z_ante) if ok else 0.0
        out[f"z_ante_{years}y_missing"] = 0.0 if ok else 1.0
    return out


def check_not_banned(names) -> None:
    bad = sorted(set(names) & BANNED)
    if bad:
        raise ValueError(
            f"{bad} may not be used as features: their expectation drifts with record "
            "length, or they are unknowable for a newly installed sensor.")


def assemble(cases: pd.DataFrame, statics: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Design matrix for a case table: stub features joined to site statics."""
    stub_cols = [c for c in cases.columns if c.startswith("f_")]
    static_cols = [c for c in statics.columns if c.startswith("f_")]
    check_not_banned(c[2:] for c in stub_cols)

    st = statics.set_index("well")[static_cols]
    x = cases[["well"] + stub_cols].merge(
        st, left_on="well", right_index=True, how="left")
    cols = stub_cols + static_cols
    # A well with no static row would otherwise poison a whole batch with NaN;
    # the median is the same fallback the statics encoder already applies.
    x[cols] = x[cols].astype(float).fillna(x[cols].astype(float).median())
    return x[cols], cols
