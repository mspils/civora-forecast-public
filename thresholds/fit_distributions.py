"""Stage 1: fit candidate distributions to every well, once, and persist them.

Separates *what each well's distribution actually is* from *predicting it from
covariates*. Previously the family fitting happened inline inside the benchmark
run -- recomputed every invocation, donors only, four hardcoded families, never
saved. This makes it a lookup table instead:

  ``well_distributions.parquet``  one row per (well, family): fitted parameters
                                  plus goodness-of-fit, so families can be
                                  compared without refitting anything.
  ``well_statistics.parquet``     one row per well: the covariate-side summary
                                  statistics a model might use as labels or
                                  inputs.

    python -m thresholds.fit_distributions
    python -m thresholds.fit_distributions --families norm,skewnorm,genextreme

Everything is fitted to the **standardised** record ``z = (x - mean) / sd``.
Absolute level and amplitude are properties of the borehole and its datum, not
of its hydrology, and they are trivially recoverable; what transfers between
wells is the shape.

Goodness-of-fit is reported three ways because they disagree in useful places:
``ks`` (whole-distribution), ``aic`` (penalises parameter count), and ``qmae`` /
``qmae_tail`` (error at the quantiles actually reported, and at the top one).
For threshold work the tail column is the one that matters -- a family can win
on KS while being visibly wrong at q98.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from thresholds.inventory import load_config, load_series

# ---------------------------------------------------------------------------
# Segments: which slice of a well's record a distribution is fitted to.
#
# `full` is the truth. `odense_window` is the calendar footprint the Odense
# sensors actually have (installed 5 Nov, last reading 9 Jun) taken across
# EVERY year the well covers -- which isolates the seasonal bias of that window
# from the single-year sampling bias, because it averages many years of the
# same months. A single-year stub carries both at once.
# ---------------------------------------------------------------------------
def _in_odense_window(idx):
    md = idx.month * 100 + idx.day
    return (md >= 1105) | (md <= 609)


SEGMENTS = {
    "full": lambda s: s,
    "odense_window": lambda s: s[_in_odense_window(s.index)],
}

# Candidate families. Deliberately broad -- the point of persisting the fits is
# that adding a family costs one line and no rerun of anything downstream.
# Chosen for shapes plausible for a bounded-below, right-skewed level series.
FAMILIES = {
    "norm":        stats.norm,          # symmetric baseline
    "skewnorm":    stats.skewnorm,      # smallest family carrying skew
    "logistic":    stats.logistic,      # symmetric, heavier tails than normal
    "gumbel_r":    stats.gumbel_r,      # classic extreme-value, right-skewed
    "gumbel_l":    stats.gumbel_l,      # left-skewed counterpart
    "genextreme":  stats.genextreme,    # GEV, the hydrological standard
    "genlogistic": stats.genlogistic,
    "gennorm":     stats.gennorm,       # variable tail weight, symmetric
    "t":           stats.t,             # heavy symmetric tails
    "pearson3":    stats.pearson3,      # log-Pearson III relative; standard in hydrology
    "johnsonsu":   stats.johnsonsu,     # 4-par, flexible but numerically fragile
    "weibull_min": stats.weibull_min,
    "lognorm":     stats.lognorm,
}


def l_moments(z):
    """First four L-moments and the L-ratios (L-CV, L-skew, L-kurtosis).

    Preferred over ordinary moments for small samples: they are linear in the
    order statistics, so a single extreme value cannot dominate them the way it
    dominates a third or fourth central moment.
    """
    x = np.sort(np.asarray(z, dtype=float))
    n = len(x)
    if n < 4:
        return dict(l1=np.nan, l2=np.nan, t3=np.nan, t4=np.nan)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((i - 1) / (n - 1) * x) / n
    b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * x) / n
    b3 = np.sum((i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3)) * x) / n
    l1, l2 = b0, 2 * b1 - b0
    l3, l4 = 6 * b2 - 6 * b1 + b0, 20 * b3 - 30 * b2 + 12 * b1 - b0
    return dict(l1=float(l1), l2=float(l2),
                t3=float(l3 / l2) if l2 else np.nan,
                t4=float(l4 / l2) if l2 else np.nan)


def well_statistics(ts_id, s, quantiles):
    """Covariate-side summary of one well, on observed days only.

    Statistics whose expectation drifts with record length (max, min, range)
    are recorded but prefixed ``nsens_`` so they can never be selected as model
    inputs by accident -- they are here for reporting, not for fitting.
    """
    z = (s - s.mean()) / s.std()
    month_mean = s.groupby(s.index.month).transform("mean")
    deseason = s - month_mean
    year_mean = deseason.groupby(deseason.index.year).transform("mean")
    var_seasonal = float(month_mean.var())
    var_interannual = float(deseason.groupby(deseason.index.year).mean().var())
    var_residual = float((deseason - year_mean).var())
    tot = var_seasonal + var_interannual + var_residual
    row = {
        "ts_id": ts_id,
        "n_obs": len(s),
        "mean": float(s.mean()), "sd": float(s.std()),
        "skew": float(z.skew()), "kurtosis": float(z.kurtosis()),
        "iqr_z": float(z.quantile(0.75) - z.quantile(0.25)),
        "f_seasonal": var_seasonal / tot if tot else np.nan,
        "f_interannual": var_interannual / tot if tot else np.nan,
        "f_residual": var_residual / tot if tot else np.nan,
        "seasonal_amplitude": float(month_mean.max() - month_mean.min()),
        "n_years": int(s.index.year.nunique()),
        "nsens_max_z": float(z.max()), "nsens_min_z": float(z.min()),
        "nsens_range_z": float(z.max() - z.min()),
    }
    row.update(l_moments(z.to_numpy()))
    for q in quantiles:
        row[f"z_q{int(round(q * 100))}"] = float(z.quantile(q))
    return row


def fit_one(z, family, quantiles):
    """Fit ``family`` to standardised sample ``z``; never raises."""
    dist = FAMILIES[family]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            params = dist.fit(z)
            ll = float(np.sum(dist.logpdf(z, *params)))
            ks = float(stats.kstest(z, dist.cdf, args=params).statistic)
            qhat = dist.ppf(quantiles, *params)
        except Exception as exc:                       # noqa: BLE001
            return dict(family=family, ok=False, note=type(exc).__name__)
    qtrue = np.quantile(z, quantiles)
    if not np.all(np.isfinite(qhat)):
        return dict(family=family, ok=False, note="non-finite ppf")
    k, n = len(params), len(z)
    out = dict(family=family, ok=True, n_params=k,
               loglik=ll, aic=float(2 * k - 2 * ll),
               bic=float(k * np.log(n) - 2 * ll), ks=ks,
               qmae=float(np.abs(qhat - qtrue).mean()),
               qmae_tail=float(abs(qhat[-1] - qtrue[-1])), note="")
    for i, v in enumerate(params):
        out[f"p{i}"] = float(v)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--families", default=",".join(FAMILIES))
    p.add_argument("--min-obs", type=int, default=365,
                   help="a shorter record cannot constrain a 3-4 parameter family")
    p.add_argument("--pool", type=Path, default=None,
                   help="GWL pool parquet; default is the DK build. Point at the "
                        "GER pool to fit German wells.")
    p.add_argument("--source", default="dk", help="label written to the `source` column")
    p.add_argument("--segments", default=",".join(SEGMENTS))
    p.add_argument("--out-suffix", default="",
                   help="suffix for the output filenames, e.g. _ger")
    p.add_argument("--force", action="store_true",
                   help="refit even where a cached (well, segment, family) row exists")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    quantiles = np.asarray(cfg["thresholds"]["quantiles"])
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise SystemExit(f"unknown families {sorted(unknown)}; have {sorted(FAMILIES)}")

    if args.pool:
        from thresholds.build_pool import load_pool
        series = load_pool(args.pool, key="well")
    else:
        series = load_series(cfg)

    segments = [s.strip() for s in args.segments.split(",") if s.strip()]
    unknown = set(segments) - set(SEGMENTS)
    if unknown:
        raise SystemExit(f"unknown segments {sorted(unknown)}; have {sorted(SEGMENTS)}")

    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    fit_path = out_dir / f"well_distributions{args.out_suffix}.parquet"
    stat_path = out_dir / f"well_statistics{args.out_suffix}.parquet"

    # Cache: fitting 13 families x 2 segments x 3207 GER wells is not something
    # to repeat by accident. A (well, segment, family) already present is kept
    # unless --force.
    done = set()
    old_fits = old_stats = None
    if fit_path.exists() and not args.force:
        old_fits = pd.read_parquet(fit_path)
        if {"well", "segment", "family"} <= set(old_fits.columns):
            done = set(map(tuple, old_fits[["well", "segment", "family"]].to_numpy()))
        if stat_path.exists():
            old_stats = pd.read_parquet(stat_path)
        print(f"  cache: {len(done)} (well, segment, family) fits already present")

    stats_rows, fit_rows = [], []
    for ts, s_full in series.items():
        well = f"{ts}" if isinstance(ts, str) else f"DK_{ts}"
        for seg in segments:
            s = SEGMENTS[seg](s_full)
            if len(s) < args.min_obs or not np.isfinite(s.std()) or s.std() <= 0:
                continue
            base = dict(well=well, source=args.source, segment=seg)
            if not any((well, seg, f) in done for f in families):
                stats_rows.append({**base, **well_statistics(ts, s, quantiles)})
            z = ((s - s.mean()) / s.std()).to_numpy()
            for fam in families:
                if (well, seg, fam) in done:
                    continue
                fit_rows.append({**base, **{"ts_id": ts}, **fit_one(z, fam, quantiles)})

    ft = pd.concat([old_fits, pd.DataFrame(fit_rows)], ignore_index=True) \
        if old_fits is not None and fit_rows else (pd.DataFrame(fit_rows) if old_fits is None else old_fits)
    st = pd.concat([old_stats, pd.DataFrame(stats_rows)], ignore_index=True) \
        if old_stats is not None and stats_rows else (pd.DataFrame(stats_rows) if old_stats is None else old_stats)
    st.to_parquet(stat_path, index=False)
    ft.to_parquet(fit_path, index=False)
    print(f"{len(fit_rows)} new fits ({len(st)} statistic rows total) -> {fit_path}")
    print(f"  segments: {st.groupby('segment').size().to_dict() if 'segment' in st else 'n/a'}")

    ok = ft[ft.ok]
    pd.set_option("display.width", 200)
    summary = (ok.groupby("family")
                 .agg(n=("ts_id", "size"), n_params=("n_params", "first"),
                      ks=("ks", "mean"), aic=("aic", "mean"), bic=("bic", "mean"),
                      qmae=("qmae", "mean"), qmae_tail=("qmae_tail", "mean"))
                 .sort_values("qmae_tail"))
    failed = ft[~ft.ok].groupby("family").size()
    print("\nfamily fit quality, averaged over wells (lower is better; "
          "qmae_tail = error at the top reported quantile):\n")
    print(summary.round(4).to_string())
    if len(failed):
        print(f"\nfits that failed outright:\n{failed.to_string()}")
    return st, ft


if __name__ == "__main__":
    main()
