"""Predictive intervals from the benchmark's own error distribution.

Every number produced so far is a point estimate. For a decision -- is this
well's water table within a metre of the surface often enough to matter -- an
interval is worth more than a fourth estimator.

The construction is deliberately empirical rather than parametric. The
truncation benchmark has already measured, thousands of times, how wrong a
given estimator is on stubs of exactly this shape. So the interval for a new
prediction is the quantiles of that measured error distribution, applied to the
prediction. Nothing is assumed about its form, which matters because the errors
are neither symmetric nor Gaussian: for ``rate_over_stubmax`` the naive
estimator's error is a point mass at -truth, and even the corrected ones are
strongly skewed.

Two refinements that keep it honest:

* **Grouped resampling.** Errors are pooled per ``loc_id`` before quantiles are
  taken, so 109 wells in 91 groups do not masquerade as thousands of
  independent observations and produce intervals that are far too tight.
* **Conditioning on the prediction.** Error size varies with the predicted
  value -- a well predicted at 1% exceedance cannot be wrong by -20 points,
  while one predicted at 30% can. Quantiles are therefore taken within bins of
  the predicted value, falling back to the pooled distribution when a bin is
  too thin to support them.

    python -m thresholds.intervals --estimator regional_static_climate

Writes ``<out_dir>/odense_intervals.parquet``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from thresholds.inventory import load_config

DEFAULT_LEVELS = (0.10, 0.90)


def error_table(bench, estimator, stat):
    """Per-(group, case) errors for one estimator/statistic."""
    sub = bench[(bench.estimator == estimator) & (bench.stat == stat)]
    return sub[["loc_id", "pred", "truth", "err"]].dropna()


def interval_for(pred_value, errs, levels=DEFAULT_LEVELS, n_bins=4, min_per_bin=25,
                 rng=None, n_boot=400):
    """Interval around ``pred_value`` from the measured error distribution.

    Returns ``(lo, hi, n_used, mode)``. ``mode`` records whether the conditional
    (binned) or the pooled error distribution was used, so a caller can tell how
    much support the interval actually had.
    """
    rng = rng or np.random.default_rng(0)
    if len(errs) == 0:
        return np.nan, np.nan, 0, "none"

    # Bin by predicted value; use the bin containing pred_value when it has
    # enough groups behind it, otherwise fall back to everything.
    mode, sel = "pooled", errs
    if len(errs) >= n_bins * min_per_bin:
        edges = np.quantile(errs["pred"], np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        b = int(np.clip(np.searchsorted(edges, pred_value, side="right") - 1, 0, n_bins - 1))
        cand = errs[(errs["pred"] >= edges[b]) & (errs["pred"] < edges[b + 1])]
        if cand["loc_id"].nunique() >= 8 and len(cand) >= min_per_bin:
            mode, sel = "conditional", cand

    # Cluster bootstrap over loc_id: resample GROUPS, not rows, so correlated
    # wells in one borehole cannot narrow the interval.
    groups = sel["loc_id"].to_numpy()
    uniq = np.unique(groups)
    by_group = {g: sel["err"].to_numpy()[groups == g] for g in uniq}
    los, his = [], []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        pool = np.concatenate([by_group[g] for g in draw])
        lo, hi = np.quantile(pool, levels)
        los.append(lo); his.append(hi)
    # The prediction is too high by `err`, so subtracting it recovers truth.
    return (float(pred_value - np.mean(his)), float(pred_value - np.mean(los)),
            int(len(uniq)), mode)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--bench", type=Path, default=None,
                   help="benchmark parquet to take the error distribution from "
                        "(default: the matched run, which mirrors the Odense footprint)")
    p.add_argument("--estimates", type=Path, default=None)
    p.add_argument("--estimator", default="regional_static_climate")
    p.add_argument("--levels", default="0.10,0.90")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    out_dir = Path(cfg["out_dir"])
    bench = pd.read_parquet(args.bench or out_dir / "benchmark_matched_ctx_dk.parquet")
    est = pd.read_parquet(args.estimates or out_dir / "odense_estimates.parquet")
    levels = tuple(float(x) for x in args.levels.split(","))
    rng = np.random.default_rng(cfg["benchmark"]["seed"])

    est = est[est.estimator == args.estimator]
    if est.empty:
        raise SystemExit(f"no rows for estimator {args.estimator!r} in the estimates file")

    stats = [c for c in est.columns if c.startswith(("rate_", "q"))]
    rows = []
    for _, r in est.iterrows():
        for stat in stats:
            if stat not in set(bench.stat):
                continue
            errs = error_table(bench, args.estimator, stat)
            lo, hi, n_grp, mode = interval_for(float(r[stat]), errs, levels, rng=rng)
            if stat.startswith("rate_"):
                lo, hi = max(lo, 0.0), min(hi, 1.0)
            rows.append(dict(ts_id=int(r.ts_id), loc_name=r.loc_name, stat=stat,
                             estimate=float(r[stat]), lo=lo, hi=hi,
                             n_groups=n_grp, support=mode))
    res = pd.DataFrame(rows)
    dest = out_dir / "odense_intervals.parquet"
    res.to_parquet(dest, index=False)

    pd.set_option("display.width", 220)
    show = res[res.stat.isin(["rate_over_stubmax", "rate_depth1.0", "rate_depth0.5", "q98"])]
    print(f"estimator: {args.estimator}   interval: {int(levels[0]*100)}-{int(levels[1]*100)}%\n")
    for stat, g in show.groupby("stat"):
        print(f"-- {stat}")
        t = g.assign(name=g.loc_name.astype(str).str.split(" - ").str[-1])
        print(t[["ts_id", "name", "estimate", "lo", "hi", "support", "n_groups"]]
              .to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
        print()
    print(f"wrote {dest}")
    return res


if __name__ == "__main__":
    main()
