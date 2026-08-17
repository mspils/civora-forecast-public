"""Truncation benchmark for threshold-exceedance estimation (Step 1).

The question: given only a few months of data from a new well, how often does
it cross a threshold over the long run? This harness answers "how well can we
possibly know that" by simulating the situation on wells where the answer IS
known -- truncate a donor well's long record to a short stub, hand an estimator
only the stub, and score its predicted long-run statistics against that well's
own full record.

Two case modes, because they answer different questions:

  * ``matched``  - stubs that mimic the real target wells (Odense: installed
    early November, ~7 months of data, so they see one recharge season and no
    late-summer minimum). This is the number that predicts those wells.
  * ``random``   - stubs at uniformly sampled install dates. This is the
    general behaviour, and the robustness check on the matched result.

Everything is computed on OBSERVED days only; gaps are never filled (see
configs/civica/thresholds.yaml for the justification).

    python -m thresholds.benchmark --yaml configs/civica/thresholds.yaml
    python -m thresholds.benchmark --mode matched --estimators stub_empirical,regional

Writes ``<out_dir>/benchmark_<mode>.parquet`` (one row per case x estimator x
target statistic) and prints a group-aggregated scoreboard.

Adding a method: write ``fn(stub, ctx) -> dict`` and register it in
ESTIMATORS. ``ctx`` carries everything the fit is allowed to see -- crucially
the regional pool with the target's own loc_id group REMOVED, so a method
cannot learn from a near-duplicate of the well it is scoring.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from thresholds.inventory import load_config, load_series

DAYS_IN_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------
def build_cases(inv, series_by_ts, cfg, mode):
    """One case = (ts_id, stub window). Stubs must leave enough record behind
    them for the full-record truth to be worth comparing against."""
    bm = cfg["benchmark"]
    rng = np.random.default_rng(bm["seed"])
    cases = []

    for ts_id, s in series_by_ts.items():
        first, last = s.index.min(), s.index.max()
        if mode == "matched":
            # Same footprint as the Odense wells: start ~Nov 5, run ~7 months.
            months = bm["matched_stub_months"]
            starts = [
                pd.Timestamp(y, bm["matched_start_month"], bm["matched_start_day"])
                for y in range(first.year, last.year + 1)
            ]
        else:
            months = None
            starts = None

        if mode == "matched":
            for st in starts:
                en = st + pd.DateOffset(months=months)
                if st < first or en > last:
                    continue
                cases.append((ts_id, st, en, months))
        else:
            for months in bm["stub_months"]:
                for _ in range(bm["n_origins"]):
                    span_days = (last - first).days - int(months * 30.4) - 1
                    if span_days <= 0:
                        continue
                    st = first + pd.Timedelta(days=int(rng.integers(0, span_days)))
                    cases.append((ts_id, st, st + pd.DateOffset(months=months), months))

    return pd.DataFrame(cases, columns=["ts_id", "stub_start", "stub_end", "stub_months"])


# ---------------------------------------------------------------------------
# Target statistics: what an estimator must predict
# ---------------------------------------------------------------------------
def target_stats(series, terrainlevel, stub, cfg):
    """Long-run statistics of ``series`` (the truth when passed the full record).

    Thresholds are deliberately NOT the well's own long-run quantiles -- that
    would make the true exceedance rate 1-q by construction and measure
    nothing. Two families that are genuinely unknown from the stub:

      * ``depth_<d>``    - water within d metres of the terrain surface.
        Absolute and actionable; d=0 means at or above ground.
      * ``over_stubmax`` - exceeding the highest level the stub ever saw.
        This is the practitioner's question: "how often will it go above what
        I have already observed?"

    Plus the long-run quantiles themselves, which are what a duration-curve
    method predicts directly.
    """
    out = {}
    for q in cfg["thresholds"]["quantiles"]:
        out[f"q{int(round(q * 100))}"] = float(series.quantile(q))

    if pd.notna(terrainlevel):
        for d in cfg["thresholds"]["depths_m"]:
            tau = terrainlevel - d  # GWL above tau == water within d of surface
            out[f"rate_depth{d}"] = float((series >= tau).mean())

    if stub is not None and len(stub):
        out["rate_over_stubmax"] = float((series > stub.max()).mean())
        out["rate_over_stubq90"] = float((series > stub.quantile(0.90)).mean())
    return out


# ---------------------------------------------------------------------------
# Regional context (leave-one-group-out)
# ---------------------------------------------------------------------------
def seasonal_cycle(series_by_ts, ts_ids):
    """Mean standardised GWL by calendar month, pooled over ``ts_ids``.

    Returned in standard-deviation units, so it transfers across wells with
    different absolute levels and amplitudes.
    """
    parts = []
    for ts in ts_ids:
        s = series_by_ts[ts]
        sd = s.std()
        if not np.isfinite(sd) or sd == 0:
            continue
        z = (s - s.mean()) / sd
        parts.append(z.groupby(z.index.month).mean())
    if not parts:
        return pd.Series(0.0, index=range(1, 13))
    return pd.concat(parts, axis=1).mean(axis=1).reindex(range(1, 13)).fillna(0.0)


def pooled_shape(series_by_ts, ts_ids, quantiles):
    """Quantiles of the pooled standardised annual distribution.

    This is the regional "shape" of a duration curve: what a well's long-run
    quantiles look like once its own level and amplitude are divided out. An
    estimator supplies the well's mean/sd and reads the shape off this.
    """
    zs = []
    for ts in ts_ids:
        s = series_by_ts[ts]
        sd = s.std()
        if not np.isfinite(sd) or sd == 0:
            continue
        zs.append(((s - s.mean()) / sd).to_numpy())
    if not zs:
        return {q: 0.0 for q in quantiles}
    pool = np.concatenate(zs)
    return {q: float(np.quantile(pool, q)) for q in quantiles}


def per_well_variance_fractions(series_by_ts, ts_ids):
    """Per-well (seasonal, interannual, residual) shares -- the M1 fit target.

    Same decomposition as :func:`variance_components`, kept per well rather than
    pooled. The interannual share runs 0.22-0.84 across donors, so the pooled
    value that ``regional_variance`` uses is a poor stand-in for most of them.
    """
    rows = {}
    for ts in ts_ids:
        s = series_by_ts[ts]
        if not np.isfinite(s.var()) or s.var() <= 0:
            continue
        month_mean = s.groupby(s.index.month).transform("mean")
        deseason = s - month_mean
        year_mean = deseason.groupby(deseason.index.year).transform("mean")
        var_seasonal = float(month_mean.var())
        var_interannual = float(deseason.groupby(deseason.index.year).mean().var())
        var_residual = float((deseason - year_mean).var())
        tot = var_seasonal + var_interannual + var_residual
        if tot > 0:
            rows[ts] = (var_seasonal / tot, var_interannual / tot, var_residual / tot)
    return pd.DataFrame(rows, index=["frac_seasonal", "frac_interannual", "frac_residual"]).T


def variance_components(series_by_ts, ts_ids):
    """Split within-well variance into seasonal / interannual / residual shares.

    Measured on the donor pool, a 7-month stub recovers only ~51% of a well's
    annual standard deviation, and correcting for the seasonal window alone
    barely moves that. The missing piece is **interannual** variance: the
    year-to-year shift of the whole level, which a stub confined to one year
    cannot observe even once. A variance budget that omits it will always
    under-scale the distribution and so under-predict the upper tail.

    Per well, in physical units:
      seasonal    - variance of the climatological month means
      interannual - variance of the deseasonalised annual means
      residual    - what is left within each year

    Returns the pool-mean fractions, normalised to sum to 1 (the raw pieces
    need not, because the components are not exactly orthogonal on irregular
    observation dates).
    """
    fracs = []
    for ts in ts_ids:
        s = series_by_ts[ts]
        v_tot = float(s.var())
        if not np.isfinite(v_tot) or v_tot <= 0:
            continue
        month_mean = s.groupby(s.index.month).transform("mean")
        deseason = s - month_mean
        year_mean = deseason.groupby(deseason.index.year).transform("mean")
        var_seasonal = float(month_mean.var())
        var_interannual = float(deseason.groupby(deseason.index.year).mean().var())
        var_residual = float((deseason - year_mean).var())
        tot = var_seasonal + var_interannual + var_residual
        if tot > 0:
            fracs.append((var_seasonal / tot, var_interannual / tot, var_residual / tot))
    if not fracs:
        return (0.5, 0.2, 0.3)
    return tuple(np.mean(np.array(fracs), axis=0))


def pooled_z_samples(series_by_ts, ts_ids, max_per_well=4000, max_total=20000, rng=None):
    """Pooled standardised values, for turning (mean, sd) into a full CDF.

    Capped and pre-sorted: every prediction scans this array once per target
    statistic, so an uncapped pool (~290k values across 70+ donors) makes the
    random-mode sweep intractable. 20k samples resolve the tail well past the
    q98 we report. Sorting lets the rate statistics use searchsorted instead of
    a full comparison pass.
    """
    rng = rng or np.random.default_rng(0)
    out = []
    for ts in ts_ids:
        s = series_by_ts[ts]
        sd = s.std()
        if not np.isfinite(sd) or sd == 0:
            continue
        z = ((s - s.mean()) / sd).to_numpy()
        if len(z) > max_per_well:
            z = rng.choice(z, max_per_well, replace=False)
        out.append(z)
    if not out:
        return np.zeros(1)
    pool = np.concatenate(out)
    if len(pool) > max_total:
        pool = rng.choice(pool, max_total, replace=False)
    return np.sort(pool)


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def est_stub_empirical(stub, ctx):
    """The naive baseline: read the statistics straight off the stub.

    This is what you get with no method at all, and everything must beat it.
    """
    cfg = ctx["cfg"]
    out = {f"q{int(round(q*100))}": float(stub.quantile(q))
           for q in cfg["thresholds"]["quantiles"]}
    tl = ctx["terrainlevel"]
    if pd.notna(tl):
        for d in cfg["thresholds"]["depths_m"]:
            out[f"rate_depth{d}"] = float((stub >= tl - d).mean())
    # By construction the stub never exceeds its own max, and exceeds its own
    # q90 exactly 10% of the time. That IS the naive answer, and the gap to
    # truth is the headline result.
    out["rate_over_stubmax"] = 0.0
    out["rate_over_stubq90"] = float((stub > stub.quantile(0.90)).mean())
    return out


def _predict_from_moments(mu, sd, stub, ctx):
    """Turn an estimated (mean, sd) into every target statistic, using the
    regional standardised distribution as the shape."""
    cfg = ctx["cfg"]
    z = ctx["z_pool"]                       # sorted, see pooled_z_samples
    n = len(z)
    if sd <= 0 or not np.isfinite(sd):      # flatlined stub: no scale to work with
        sd = 1e-6

    def rate_above(tau):
        """P(mu + sd*Z > tau) via the sorted pool."""
        return float(n - np.searchsorted(z, (tau - mu) / sd, side="right")) / n

    out = {f"q{int(round(q*100))}": float(mu + sd * np.quantile(z, q))
           for q in cfg["thresholds"]["quantiles"]}
    tl = ctx["terrainlevel"]
    if pd.notna(tl):
        for d in cfg["thresholds"]["depths_m"]:
            out[f"rate_depth{d}"] = rate_above(tl - d)
    out["rate_over_stubmax"] = rate_above(float(stub.max()))
    out["rate_over_stubq90"] = rate_above(float(stub.quantile(0.90)))
    return out


def est_regional(stub, ctx):
    """Regional shape scaled by the stub's raw mean and sd.

    Fixes the shape of the distribution but inherits the stub's seasonal bias
    in its location and scale -- it does not know that Nov-Jun is the wet half.
    """
    return _predict_from_moments(float(stub.mean()), float(stub.std()), stub, ctx)


def seasonal_moments(stub, cycle):
    """Estimate a well's ANNUAL mean and sd from a stub that saw only some months.

    Model: ``x_t = mu + sd * (c_m(t) + e_t)`` with ``c`` the standardised
    regional monthly cycle and ``e`` a within-month residual, scaled so that
    over a full year ``Var(c) + Var(e) = 1``. The stub gives

        mean(x) = mu + sd * mean_stub(c)
        var(x)  = sd^2 * (var_stub(c) + Var(e))

    which solves for mu and sd. A stub covering a full year returns the plain
    moments; a Nov-Jun stub gets its mean pulled down and its sd rescaled,
    because it only sampled the wet part of the cycle.
    """
    c_all = cycle.to_numpy()
    c_stub = cycle.reindex(stub.index.month).to_numpy()
    c_bar = np.average(c_all, weights=DAYS_IN_MONTH)
    var_ann = float(np.average((c_all - c_bar) ** 2, weights=DAYS_IN_MONTH))
    var_e = max(1.0 - var_ann, 1e-3)
    denom = max(float(np.var(c_stub)) + var_e, 1e-6)
    sd = float(stub.std()) / np.sqrt(denom)
    mu = float(stub.mean()) - sd * float(np.mean(c_stub))
    return mu, sd


def est_regional_seasonal(stub, ctx):
    """Regional shape, with the stub's moments corrected for which months it saw.

    Model: ``x_t = mu + sd * (c_m(t) + e_t)`` with ``c`` the standardised
    regional monthly cycle and ``e`` a within-month residual, scaled so that
    over a full year ``Var(c) + Var(e) = 1``. The stub gives

        mean(x) = mu + sd * mean_stub(c)
        var(x)  = sd^2 * (var_stub(c) + Var(e))

    which solves for mu and sd. A stub covering a full year recovers the
    plain moments exactly; a Nov-Jun stub gets its mean pulled down and its
    sd re-scaled, because it only sampled the wet part of the cycle.
    """
    mu, sd = seasonal_moments(stub, ctx["cycle"])
    return _predict_from_moments(mu, sd, stub, ctx)


def inflated_sd(stub, ctx, floor=0.05):
    """The well's annual sd, from a stub that could only sample part of it.

    A stub observes each variance component only partially:

      seasonal    - in proportion to how much of the annual cycle's variance
                    falls inside its months
      interannual - not at all inside one year; ``(k-1)/k`` over k years
      residual    - fully

    so the observable share is

        cycle_frac_seen * frac_seasonal
      + interannual_frac_seen * frac_interannual
      + frac_residual

    and dividing the stub's variance by it recovers the annual scale. A full
    multi-year record leaves the sd unchanged; a single full year is inflated by
    ``1/sqrt(1 - frac_interannual)``; a single-season stub is inflated most.
    """
    frac_seasonal, frac_interannual, frac_residual = ctx["var_frac"]
    cycle = ctx["cycle"]
    c_all = cycle.to_numpy()
    c_bar = np.average(c_all, weights=DAYS_IN_MONTH)
    var_year = float(np.average((c_all - c_bar) ** 2, weights=DAYS_IN_MONTH))
    c_stub = cycle.reindex(stub.index.month).to_numpy()
    cycle_frac_seen = float(np.var(c_stub)) / var_year if var_year > 0 else 1.0

    # Interannual variance is only observable across years: none within a single
    # year, (k-1)/k across k of them, approaching all of it for a long record.
    years_spanned = max((stub.index.max() - stub.index.min()).days / 365.25, 1e-6)
    interannual_frac_seen = (max(0.0, (years_spanned - 1.0) / years_spanned)
                             if years_spanned >= 1.0 else 0.0)

    observable = (cycle_frac_seen * frac_seasonal
                  + interannual_frac_seen * frac_interannual
                  + frac_residual)
    return float(stub.std()) / np.sqrt(max(observable, floor))


def est_regional_variance_static(stub, ctx):
    """M1: the variance correction, with the interannual share predicted from
    static site descriptors instead of taken as a regional constant.

    ``ctx["var_frac"]`` has already been replaced with the per-well prediction
    by the runner, so this is the plain variance estimator over a better budget.
    Isolating it this way means the comparison against ``regional_variance``
    measures exactly one thing: whether statics beat the pooled mean.
    """
    ctx = dict(ctx, var_frac=ctx.get("var_frac_static", ctx["var_frac"]))
    mu, _ = seasonal_moments(stub, ctx["cycle"])
    return _predict_from_moments(mu, inflated_sd(stub, ctx), stub, ctx)


def est_ml_quantiles(stub, ctx):
    """Learned distributional estimator (see thresholds/ml.py).

    ``ctx["ml_z"]`` is the predicted standardised quantile curve for this case,
    fitted leave-one-loc_id-out by the runner. The stub's own seasonally
    corrected moments turn it back into a distribution in metres, from which
    every reported statistic is read the same way as for the other estimators.
    """
    mu, sd = seasonal_moments(stub, ctx["cycle"])
    cfg = ctx["cfg"]
    qs = cfg["thresholds"]["quantiles"]
    z_curve = ctx["ml_z"]
    out = {f"q{int(round(q*100))}": float(mu + sd * z_curve[i]) for i, q in enumerate(qs)}

    # Rates need a full CDF, not just the reported quantiles. The reported set
    # starts at q50, so using it alone leaves the entire lower half undefined --
    # which showed up as a flat 50% plateau in the expected-vs-actual curves.
    #
    # A parametric family already knows its whole ppf, so evaluate it on a dense
    # grid; that is the point of predicting parameters rather than points. The
    # nonparametric head has only the reported knots, so it still has to borrow
    # the regional pooled shape between and beyond them.
    fam = ctx.get("ml_family", "quantile")
    if fam != "quantile" and ctx.get("ml_params") is not None:
        from thresholds.ml import family_curve
        dense_q = np.linspace(0.001, 0.999, 999)
        vals = mu + sd * family_curve(ctx["ml_params"], dense_q, fam)
    else:
        z_pool = np.sort(ctx["z_pool"])
        pool_q = np.quantile(z_pool, qs)
        z_mapped = np.interp(z_pool, pool_q, z_curve,
                             left=z_curve[0] + (z_pool.min() - pool_q[0]),
                             right=z_curve[-1] + (z_pool.max() - pool_q[-1]))
        vals = mu + sd * np.sort(z_mapped)
    n = len(vals)

    def rate_above(tau):
        return float(n - np.searchsorted(vals, tau, side="right")) / n

    tl = ctx["terrainlevel"]
    if pd.notna(tl):
        for d in cfg["thresholds"]["depths_m"]:
            out[f"rate_depth{d}"] = rate_above(tl - d)
    out["rate_over_stubmax"] = rate_above(float(stub.max()))
    out["rate_over_stubq90"] = rate_above(float(stub.quantile(0.90)))
    return out


def est_regional_static_climate(stub, ctx):
    """Everything that earned its place: per-well variance budget from statics
    for the SCALE, and the ERA5 window anomaly for the LOCATION.

    The two corrections address different failure modes -- one that a stub
    cannot see the interannual spread, the other that it may have been observed
    in an unusual year -- so they compose rather than compete.
    """
    ctx = dict(ctx, var_frac=ctx.get("var_frac_static", ctx["var_frac"]))
    mu, _ = seasonal_moments(stub, ctx["cycle"])
    sd = inflated_sd(stub, ctx)
    a, b = ctx["coef"]
    return _predict_from_moments(mu + sd * (a + b * ctx["z_anom"]), sd, stub, ctx)


def est_regional_variance(stub, ctx):
    """Regional shape, seasonal location, and a variance budget that accounts
    for the interannual spread the stub never saw."""
    mu, _ = seasonal_moments(stub, ctx["cycle"])
    return _predict_from_moments(mu, inflated_sd(stub, ctx), stub, ctx)


def est_regional_variance_climate(stub, ctx):
    """Both corrections: interannual variance inflation for the scale, and the
    ERA5 window anomaly for the location."""
    mu, _ = seasonal_moments(stub, ctx["cycle"])
    sd = inflated_sd(stub, ctx)
    a, b = ctx["coef"]
    return _predict_from_moments(mu + sd * (a + b * ctx["z_anom"]), sd, stub, ctx)


def est_regional_debiased(stub, ctx):
    """CONTROL for the climate estimator: seasonal moments plus a fitted global
    mean-offset, with no climate term.

    Exists so that any gain from ``regional_climate`` can be attributed to the
    climate anomaly rather than to the mere act of fitting an offset on donor
    data. The two differ by exactly one predictor.
    """
    mu, sd = seasonal_moments(stub, ctx["cycle"])
    return _predict_from_moments(mu + sd * ctx["coef"][0], sd, stub, ctx)


def est_regional_climate(stub, ctx):
    """Seasonal moments corrected for how wet or dry the stub's window was.

    The benchmark's diagnosis was that *which year* a stub covers dominates
    *which season* it covers. ``ctx["z_anom"]`` is the ERA5 recharge anomaly of
    the stub window (z-score against the same calendar window in every other
    year), and the correction is linear in it:

        mu_annual = mu_seasonal + sd * (a + b * z_anom)

    ``a`` and ``b`` are fitted across donor cases with the target's own loc_id
    group held out. One predictor, one slope -- deliberately minimal, because
    61 independent groups will not support anything richer.
    """
    mu, sd = seasonal_moments(stub, ctx["cycle"])
    a, b = ctx["coef"]
    return _predict_from_moments(mu + sd * (a + b * ctx["z_anom"]), sd, stub, ctx)


ESTIMATORS = {
    "stub_empirical": est_stub_empirical,
    "regional": est_regional,
    "regional_seasonal": est_regional_seasonal,
    "regional_debiased": est_regional_debiased,
    "regional_climate": est_regional_climate,
    "regional_variance": est_regional_variance,
    "regional_variance_climate": est_regional_variance_climate,
    "regional_variance_static": est_regional_variance_static,
    "regional_static_climate": est_regional_static_climate,
    "ml_quantiles": est_ml_quantiles,
}


def _register_ml_families():
    """``ml_<family>`` for every family stage 1 knows about, plus the
    nonparametric ``ml_quantiles``. Adding a distribution to
    fit_distributions.FAMILIES makes it selectable here with no further code."""
    from thresholds.fit_distributions import FAMILIES as _F
    mapping = {"ml_quantiles": "quantile"}
    for fam in _F:
        ESTIMATORS[f"ml_{fam}"] = est_ml_quantiles
        mapping[f"ml_{fam}"] = fam
    return mapping


ML_FAMILY = _register_ml_families()

# Estimators needing a leave-one-group-out fit before they can predict, mapped
# to the design-matrix columns they consume.
FITTED = {
    "regional_debiased": ["const"],
    "regional_climate": ["const", "z_anom"],
    "regional_variance_climate": ["const", "z_anom"],
    "regional_static_climate": ["const", "z_anom"],
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def load_context_pool(cfg, context, min_obs=500):
    """Extra wells used only to estimate the REGIONAL context, never scored.

    GER contributes 3207 wells with 32-year records against DK's 109 donors
    capped at 12.4 years, and the two agree closely on the parts that matter:
    pooled standardised shape to within 0.08 sd at q98, interannual variance
    share 0.55 vs 0.52. The seasonal cycle is the exceaaption -- correlated at
    0.92 but offset by ~0.15 sd over Nov-Jan, exactly the opening months of the
    Odense stubs -- so the cycle stays region-specific and only the shape and
    variance budget are pooled.
    """
    if context in (None, "dk"):
        return {}
    from thresholds.build_pool import load_pool
    path = Path(cfg["pool"].get("ger_parquet", "dataset/denmark_data/civica/gwl_ger.parquet"))
    if not path.exists():
        raise SystemExit(f"{path} missing; run "
                         "`python -m thresholds.build_pool --sources ger --out <path>`")
    # key="well" is mandatory: a single-source pool otherwise returns integer
    # ts_ids, and GER 1..3207 collides with DK ts_ids in the same range, so
    # merging the two dicts would overwrite DK donors instead of adding to them.
    pool = load_pool(path, key="well")

    # Apply the same physical gates as the DK donors. Without this a
    # --max-depth run filters DK and silently leaves 3207 unfiltered GER wells
    # in the pooled shape and variance budget.
    depth = {}
    st_path = Path("dataset/GEMS-GER_data/static/static_features_MW_1toMW_3207.csv")
    if st_path.exists():
        st = pd.read_csv(st_path).drop_duplicates("MW_ID").set_index("MW_ID")
        for k in pool:
            if k in st.index and pd.notna(st.at[k, "Elevation"]):
                depth[k] = float(st.at[k, "Elevation"]) - float(pool[k].median())
    max_depth = cfg["quality"].get("donor_max_depth_m")

    out, dropped = {}, {"short": 0, "seasonal": 0, "deep": 0, "flat": 0}
    for k, s in pool.items():
        if len(s) < min_obs:
            dropped["short"] += 1
            continue
        if float(s.max() - s.min()) < 0.05:
            dropped["flat"] += 1
            continue
        if max_depth and depth.get(k, 0.0) > float(max_depth):
            dropped["deep"] += 1
            continue
        my = pd.DataFrame({"m": s.index.month, "y": s.index.year}).groupby("m")["y"].nunique()
        if not (len(my) == 12 and my.min() >= 3):
            dropped["seasonal"] += 1
            continue
        out[k] = s
    print(f"  GER context: {len(out)} wells kept; dropped "
          + ", ".join(f"{v} {k}" for k, v in dropped.items() if v))
    return out


def run(cfg, mode, estimator_names, context="dk", pool_path=None):
    inv = pd.read_parquet(Path(cfg["out_dir"]) / "inventory.parquet")
    donors = inv[inv.is_donor]
    if pool_path:
        from thresholds.build_pool import load_pool
        all_series = load_pool(pool_path)
    else:
        all_series = load_series(cfg)
    series_by_ts = {ts: s for ts, s in all_series.items() if ts in set(donors.index)}
    # min_stub_obs is expressed at DAILY cadence. A 7-month stub holds ~212
    # daily observations but only ~30 weekly ones, so applying the raw value to
    # a weekly pool rejects every case -- silently, because the filter is a
    # `continue`. Scale it by the pool's own median sampling step instead.
    steps = [np.median(np.diff(s.index.values).astype("timedelta64[D]").astype(int))
             for s in series_by_ts.values() if len(s) > 2]
    med_step = max(int(np.median(steps)) if steps else 1, 1)
    min_obs = cfg["benchmark"]["min_stub_obs"]
    if med_step > 1:
        min_obs = max(int(round(min_obs / med_step)), 8)
        print(f"  pool cadence {med_step} d -> min_stub_obs scaled {cfg['benchmark']['min_stub_obs']} -> {min_obs}")

    extra = load_context_pool(cfg, context)
    if extra:
        print(f"  regional context augmented with {len(extra)} GER wells "
              f"(shape + variance budget only; seasonal cycle stays DK)")

    cases = build_cases(donors, series_by_ts, cfg, mode)
    print(f"mode={mode}: {len(cases)} cases over {cases.ts_id.nunique()} donor wells "
          f"({donors.loc_id.nunique()} loc_id groups)")

    rng = np.random.default_rng(cfg["benchmark"]["seed"])
    group_of = donors["loc_id"].to_dict()
    needs_fit = [n for n in estimator_names if n in FITTED]
    # M1: per-well interannual share predicted from statics, fitted leave-one-
    # loc_id-out so a well is never predicted from a neighbouring filter in its
    # own borehole.
    ml_names = [n for n in estimator_names if n in ML_FAMILY]
    want_ml = bool(ml_names)
    static_row = {}
    if want_ml:
        from thresholds.statics import build_features
        Xs, _ = build_features(donors, cfg["pool"]["static_csv"],
                               cfg.get("m1", {}).get("features"))
        static_row = {ts: r.to_dict() for ts, r in Xs.iterrows()}

    f_i_pred = {}
    if {"regional_variance_static", "regional_static_climate"} & set(estimator_names):
        from sklearn.linear_model import RidgeCV
        from thresholds.statics import build_features
        fr = per_well_variance_fractions(series_by_ts, list(series_by_ts))
        X, used = build_features(donors.loc[fr.index], cfg["pool"]["static_csv"],
                                 cfg.get("m1", {}).get("features"))
        y = fr["frac_interannual"]
        grp = donors.loc[fr.index, "loc_id"]
        for g in grp.unique():
            tr, te = grp != g, grp == g
            mu_, sd_ = X[tr].mean(), X[tr].std().replace(0, 1.0)
            model = RidgeCV(alphas=np.logspace(-2, 3, 20))
            model.fit(((X[tr] - mu_) / sd_).to_numpy(), y[tr].to_numpy())
            pred = model.predict(((X[te] - mu_) / sd_).to_numpy())
            for ts, v in zip(X.index[te], pred):
                f_i_pred[ts] = float(np.clip(v, 0.05, 0.95))
        err = np.array([f_i_pred[t] - y[t] for t in f_i_pred])
        base = np.array([y.mean() - y[t] for t in f_i_pred])
        print(f"  M1 frac_interannual from statics ({used}): LOGO MAE {np.abs(err).mean():.4f} "
              f"vs pooled-mean MAE {np.abs(base).mean():.4f} "
              f"(R2 {1 - (err**2).sum()/(base**2).sum():+.3f})")
    climate = None
    if any("z_anom" in FITTED[n] for n in needs_fit):
        from thresholds.climate import ClimateIndex
        climate = ClimateIndex(cfg["pool"]["era5_dir"])
        print(f"  ERA5 climate index: {climate.span[0].date()} -> {climate.span[1].date()}")

    # ---- phase A: per-case payloads (stub, context, truth, features) -------
    ctx_cache = {}
    payloads = []
    for _, case in cases.iterrows():
        ts = case.ts_id
        full = series_by_ts[ts]
        stub = full[(full.index >= case.stub_start) & (full.index < case.stub_end)]
        if len(stub) < min_obs:
            continue

        grp = group_of[ts]
        if grp not in ctx_cache:
            others = [t for t in series_by_ts if group_of[t] != grp]
            shape_src = {**{k: series_by_ts[k] for k in others}, **extra}
            ctx_cache[grp] = {
                # Cycle: DK only -- the GER cycle is offset over Nov-Jan.
                "cycle": seasonal_cycle(series_by_ts, others),
                # Shape and variance budget: pooled, where GER transfers.
                "z_pool": pooled_z_samples(shape_src, list(shape_src), rng=rng),
                "var_frac": variance_components(shape_src, list(shape_src)),
            }
        ctx = dict(ctx_cache[grp])
        ctx["cfg"] = cfg
        ctx["terrainlevel"] = donors.at[ts, "terrainlevel"]
        if ts in f_i_pred:
            # Swap the pooled interannual share for this well's predicted one,
            # holding the seasonal:residual ratio and renormalising to 1.
            frac_seasonal, frac_interannual, frac_residual = ctx["var_frac"]
            fi = f_i_pred[ts]
            rest = max(frac_seasonal + frac_residual, 1e-6)
            ctx["var_frac_static"] = (frac_seasonal / rest * (1 - fi), fi,
                                      frac_residual / rest * (1 - fi))

        z_anom = np.nan
        if climate is not None:
            z_anom = climate.anomaly(donors.at[ts, "lon"], donors.at[ts, "lat"],
                                     case.stub_start, case.stub_end)[0]
        ctx["z_anom"] = z_anom
        mu_s, sd_s = seasonal_moments(stub, ctx["cycle"])
        feat = None
        if want_ml:
            from thresholds.ml import stub_features
            feat = stub_features(stub, mu_s, sd_s, z_anom, ctx["cycle"],
                                 terrainlevel=donors.at[ts, "terrainlevel"])
            feat.update(static_row.get(ts, {}))
        payloads.append(dict(
            feat=feat,
            ts_id=ts, loc_id=grp, stub_start=case.stub_start,
            stub_months=case.stub_months, stub=stub, ctx=ctx,
            truth=target_stats(full, ctx["terrainlevel"], stub, cfg),
            mu_seasonal=mu_s, sd_seasonal=sd_s, z_anom=z_anom,
            mu_true=float(full.mean()),
        ))

    # A stub window reaching past the ERA5 record has no anomaly. Drop those
    # cases for EVERY estimator, not just the climate ones, so the scoreboard
    # compares like with like.
    if climate is not None:
        n_before = len(payloads)
        payloads = [p for p in payloads if np.isfinite(p["z_anom"])]
        print(f"  {len(payloads)}/{n_before} cases have a climate anomaly "
              f"(rest extend past the ERA5 record)")

    # ---- phase B: leave-one-group-out fits --------------------------------
    coefs = {}
    if needs_fit and payloads:
        feat = pd.DataFrame([{ "loc_id": p["loc_id"], "z_anom": p["z_anom"],
                               # target: the residual the correction must remove,
                               # in units of the well's own sd so wells are comparable
                               "resid": (p["mu_true"] - p["mu_seasonal"]) / p["sd_seasonal"]}
                             for p in payloads])
        for name in needs_fit:
            cols = FITTED[name]
            per_group = {}
            for grp in feat.loc_id.unique():
                tr = feat[feat.loc_id != grp]
                X = np.column_stack([np.ones(len(tr))] +
                                    ([tr["z_anom"].to_numpy()] if "z_anom" in cols else []))
                beta, *_ = np.linalg.lstsq(X, tr["resid"].to_numpy(), rcond=None)
                per_group[grp] = (beta[0], beta[1] if len(beta) > 1 else 0.0)
            coefs[name] = per_group
        for name in needs_fit:
            b = np.array(list(coefs[name].values()))
            print(f"  {name}: fitted intercept {b[:,0].mean():+.4f}, "
                  f"slope {b[:,1].mean():+.4f} (mean over {len(b)} LOGO folds)")

    # ---- phase B2: leave-one-group-out fit of the learned curve -----------
    if want_ml and payloads:
        from thresholds.ml import QuantileCurveModel
        qs = cfg["thresholds"]["quantiles"]
        Xall = pd.DataFrame([p["feat"] for p in payloads]).fillna(0.0)
        # Target: the true long-run quantiles, standardised by the stub's own
        # seasonally-corrected moments so wells of different level and amplitude
        # are on one scale.
        Yall = np.array([[(p["truth"][f"q{int(round(q*100))}"] - p["mu_seasonal"])
                          / max(p["sd_seasonal"], 1e-6) for q in qs] for p in payloads])
        groups = np.array([p["loc_id"] for p in payloads])
        train_tbl = Xall.copy()
        for i, q in enumerate(qs):
            train_tbl[f"target_z{int(round(q*100))}"] = Yall[:, i]
        train_tbl["loc_id"] = groups
        train_tbl["ts_id"] = [p["ts_id"] for p in payloads]
        out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
        train_tbl.to_parquet(out_dir / f"ml_training_{mode}.parquet", index=False)
        print(f"  ML training table: {train_tbl.shape[0]} cases x {Xall.shape[1]} features "
              f"-> {out_dir / f'ml_training_{mode}.parquet'}")
        # Targets come from stage 1's persisted per-well fits. Nothing is
        # refitted here, so the labels are identical across every benchmark run
        # and inspectable in well_distributions.parquet.
        from thresholds.ml import load_family_params
        dist_path = Path(cfg["out_dir"]) / "well_distributions.parquet"
        for name in ml_names:
            fam = ML_FAMILY[name]
            if fam == "quantile":
                Y = Yall
                keep = np.ones(len(payloads), dtype=bool)
            else:
                if not dist_path.exists():
                    raise SystemExit(f"{name} needs {dist_path}; run "
                                     "`python -m thresholds.fit_distributions` first")
                par = load_family_params(dist_path, fam)
                keep = np.array([p["ts_id"] in par for p in payloads])
                if keep.sum() < 50:
                    print(f"  {name}: only {keep.sum()} cases have a {fam} fit, skipping")
                    continue
                width = max(len(v) for v in par.values())
                Y = np.array([par[p["ts_id"]] if p["ts_id"] in par else np.zeros(width)
                              for p in payloads])
            for g in np.unique(groups):
                tr = (groups != g) & keep
                te = (groups == g) & keep
                if tr.sum() < 20 or te.sum() == 0:
                    continue
                model = QuantileCurveModel(family=fam, quantiles=qs).fit(Xall[tr], Y[tr])
                Z = model.predict(Xall[te])
                P = model.predict_params(Xall[te])
                for k, i in enumerate(np.where(te)[0]):
                    payloads[i][f"ml_z::{name}"] = Z[k]
                    payloads[i][f"ml_p::{name}"] = P[k]

    # ---- phase C: predict and score ---------------------------------------
    rows = []
    for p in payloads:
        for name in estimator_names:
            ctx = p["ctx"]
            if name in FITTED:
                ctx = dict(ctx, coef=coefs[name][p["loc_id"]])
            if name in ML_FAMILY:
                key = f"ml_z::{name}"
                if key not in p:
                    continue
                ctx = dict(ctx, ml_z=p[key], ml_family=ML_FAMILY[name],
                           ml_params=p.get(f"ml_p::{name}"))
            pred = ESTIMATORS[name](p["stub"], ctx)
            for stat, tv in p["truth"].items():
                if stat not in pred:
                    continue
                rows.append(dict(
                    ts_id=p["ts_id"], loc_id=p["loc_id"], stub_start=p["stub_start"],
                    stub_months=p["stub_months"], n_stub=len(p["stub"]),
                    z_anom=p["z_anom"], estimator=name, stat=stat,
                    pred=pred[stat], truth=tv, err=pred[stat] - tv,
                    stub_sd=float(p["stub"].std()),
                ))
    return pd.DataFrame(rows)


def scoreboard(res):
    """Group-aggregated errors.

    Aggregation is two-stage -- mean within loc_id, then across groups -- because
    wells sharing a loc_id are different filters in one borehole and are not
    independent. Case-level standard errors would be ~8x too optimistic with
    73 wells in 61 groups. Median is reported alongside the mean because the
    error distribution is strongly skewed: most short stubs miss a high
    threshold entirely while a few wet-year stubs overshoot badly.
    """
    per_group = (res.groupby(["estimator", "stat", "loc_id"])
                    .agg(err=("err", "mean"), abs_err=("err", lambda e: e.abs().mean()))
                    .reset_index())
    out = (per_group.groupby(["estimator", "stat"])
                    .agg(bias=("err", "mean"), mae=("abs_err", "mean"),
                         med_err=("err", "median"), n_groups=("loc_id", "nunique"))
                    .reset_index())
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--mode", choices=["matched", "random"], default="matched")
    p.add_argument("--estimators", default=",".join(ESTIMATORS))
    p.add_argument("--context", choices=["dk", "ger"], default="dk",
                   help="pool GER wells into the regional shape/variance estimate")
    p.add_argument("--pool", type=Path, default=None,
                   help="override the GWL pool, e.g. the weekly-harmonised DK build")
    p.add_argument("--tag", default=None, help="suffix for the output parquet")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    names = [n.strip() for n in args.estimators.split(",") if n.strip()]
    unknown = set(names) - set(ESTIMATORS)
    if unknown:
        raise SystemExit(f"unknown estimators {sorted(unknown)}; have {sorted(ESTIMATORS)}")

    res = run(cfg, args.mode, names, context=args.context, pool_path=args.pool)
    board = scoreboard(res)

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"benchmark_{args.mode}{args.tag or ''}.parquet"
    res.to_parquet(dest)

    pd.set_option("display.width", 200)
    print(f"\n{'='*78}\nSCOREBOARD ({args.mode}) -- errors aggregated by loc_id group\n{'='*78}")
    for stat, g in board.groupby("stat"):
        unit = "m" if stat.startswith("q") else "rate"
        print(f"\n{stat}  [{unit}]")
        print(g[["estimator", "bias", "mae", "med_err", "n_groups"]]
              .to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    print(f"\nwrote {len(res)} rows -> {dest}")
    return res


if __name__ == "__main__":
    main()
