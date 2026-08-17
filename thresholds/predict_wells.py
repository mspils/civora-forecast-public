"""Apply the fitted estimators to real short-record wells (the Odense targets).

    python -m thresholds.predict_wells --wells 35230,35262,35229,35163,35196,28399

For each target well this reports what its long-run distribution most likely
looks like, given only the few months it has actually observed:

  * long-run quantiles of GWL
  * P(water within 0.25 / 0.5 / 1.0 m of terrain), and P(at or above terrain)
  * the rate at which it exceeds the highest level it has so far recorded

Two estimators are reported side by side on purpose. The benchmark showed they
trade off against each other and neither dominates:

  ``regional_variance_static``  lowest BIAS on the upper tail
  ``regional_static_climate``   lowest MAE overall

For a flooding question, systematic under-estimation is the dangerous failure,
so the low-bias variant is the more defensible default; the gap between them is
an honest indication of method uncertainty.

The climate correction is calibrated **per target**: donor stubs are cut with
the same calendar start and the same duration as that well's actual record, so
the fitted coefficient describes the regime the well is really in rather than
an average over regimes. All donors are used (targets are not donors and share
no loc_id with them, which the script verifies).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from thresholds.benchmark import (
    ESTIMATORS,
    inflated_sd,
    per_well_variance_fractions,
    pooled_z_samples,
    seasonal_cycle,
    seasonal_moments,
    variance_components,
)
from thresholds.climate import ClimateIndex
from thresholds.inventory import load_config, load_series

REPORT = ["stub_empirical", "regional_variance_static", "regional_static_climate"]


def fit_climate_coef(donor_series, donors, climate, start, end, cycle, min_cases=30):
    """Fit ``resid ~ const + z_anom`` on donor stubs matching this window's shape.

    ``resid`` is ``(true annual mean - seasonal-corrected stub mean)`` in units
    of the well's own sd, so wells of different amplitude are comparable.
    Returns ``(const, slope, n_cases)``; slope 0 when too few cases exist, which
    degrades the estimator to the no-climate variant rather than extrapolating.
    """
    dur = (pd.Timestamp(end) - pd.Timestamp(start)).days
    md = (pd.Timestamp(start).month, pd.Timestamp(start).day)
    rows = []
    for ts, s in donor_series.items():
        for year in range(s.index.min().year, s.index.max().year + 1):
            try:
                a = pd.Timestamp(year, md[0], md[1])
            except ValueError:
                continue
            b = a + pd.Timedelta(days=dur)
            if a < s.index.min() or b > s.index.max():
                continue
            stub = s[(s.index >= a) & (s.index < b)]
            if len(stub) < 60:
                continue
            z = climate.anomaly(donors.at[ts, "lon"], donors.at[ts, "lat"], a, b)[0]
            if not np.isfinite(z):
                continue
            mu, sd = seasonal_moments(stub, cycle)
            if not np.isfinite(sd) or sd <= 0:
                continue
            rows.append((z, (float(s.mean()) - mu) / sd))
    if len(rows) < min_cases:
        return 0.0, 0.0, len(rows)
    arr = np.array(rows)
    X = np.column_stack([np.ones(len(arr)), arr[:, 0]])
    beta, *_ = np.linalg.lstsq(X, arr[:, 1], rcond=None)
    return float(beta[0]), float(beta[1]), len(rows)


def build_context(cfg, donors, donor_series, targets, inv):
    """Regional context plus the M1 static model, fitted on all donors."""
    from sklearn.linear_model import RidgeCV
    from thresholds.statics import build_features

    ctx = {
        "cycle": seasonal_cycle(donor_series, list(donor_series)),
        "z_pool": pooled_z_samples(donor_series, list(donor_series),
                                   rng=np.random.default_rng(cfg["benchmark"]["seed"])),
        "var_frac": variance_components(donor_series, list(donor_series)),
        "cfg": cfg,
    }
    fr = per_well_variance_fractions(donor_series, list(donor_series))
    # One-hot columns must be built over donors AND targets together. Encoding
    # each subset separately gives different dummy columns whenever a class is
    # absent from one of them -- and the Odense targets contain no agricultural
    # or forest wells at all, so a separate call silently drops the columns the
    # model was trained on.
    both = list(fr.index) + [t for t in targets if t not in set(fr.index)]
    X_all, used = build_features(inv.loc[both], cfg["pool"]["static_csv"],
                                 cfg.get("m1", {}).get("features"))
    Xd, Xt = X_all.loc[fr.index], X_all.loc[targets]
    mu_, sd_ = Xd.mean(), Xd.std().replace(0, 1.0)
    model = RidgeCV(alphas=np.logspace(-2, 3, 20))
    model.fit(((Xd - mu_) / sd_).to_numpy(), fr["frac_interannual"].to_numpy())
    frac_interannual = dict(zip(targets, np.clip(model.predict(((Xt - mu_) / sd_).to_numpy()),
                                    0.05, 0.95)))
    return ctx, frac_interannual, used


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--wells", default="35230,35262,35229,35163,35196,28399")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    inv = pd.read_parquet(Path(cfg["out_dir"]) / "inventory.parquet")
    targets = [int(w) for w in args.wells.split(",") if w.strip()]
    series = load_series(cfg)
    donors = inv[inv.is_donor]
    donor_series = {t: s for t, s in series.items() if t in set(donors.index)}

    overlap = set(inv.loc[targets, "loc_id"]) & set(donors["loc_id"])
    if overlap:
        raise SystemExit(f"target wells share loc_id {sorted(overlap)} with donors -- "
                         "the regional context would leak; exclude those donors first")
    print(f"{len(donor_series)} donors, {len(targets)} targets, no loc_id overlap")

    ctx0, f_i_pred, used = build_context(cfg, donors, donor_series, targets, inv)
    print(f"M1 features: {used}")
    climate = ClimateIndex(cfg["pool"]["era5_dir"])
    print(f"climate index {climate.span[0].date()} -> {climate.span[1].date()}\n")

    depths = cfg["thresholds"]["depths_m"]
    rows, ctx_by_target = [], {}
    for ts in targets:
        r = inv.loc[ts]
        stub = series[ts]
        z = climate.anomaly(r.lon, r.lat, r.start, r.end)[0]
        const, slope, n_fit = fit_climate_coef(
            donor_series, donors, climate, r.start, r.end, ctx0["cycle"])

        frac_seasonal, frac_interannual, frac_residual = ctx0["var_frac"]
        fi = float(f_i_pred[ts])
        rest = max(frac_seasonal + frac_residual, 1e-6)
        ctx = dict(ctx0, terrainlevel=r.terrainlevel, z_anom=z, coef=(const, slope),
                   var_frac_static=(frac_seasonal / rest * (1 - fi), fi,
                                    frac_residual / rest * (1 - fi)))

        ctx_by_target[ts] = ctx
        print(f"DK_{ts}  {r.loc_name}")
        print(f"   record {str(r.start.date())} -> {str(r.end.date())} "
              f"({r.span_years*12:.1f} months, {int(r.n_obs)} obs)")
        print(f"   climate anomaly z={z:+.2f}; correction fitted on {n_fit} matched "
              f"donor stubs (const {const:+.3f}, slope {slope:+.3f})")
        print(f"   predicted interannual share {fi:.2f} (pool mean {frac_interannual:.2f}); "
              f"sd inflation "
              f"{inflated_sd(stub, dict(ctx, var_frac=ctx['var_frac_static'])) / stub.std():.2f}x")
        for name in REPORT:
            pred = ESTIMATORS[name](stub, ctx)
            rows.append(dict(ts_id=ts, loc_name=r.loc_name, estimator=name,
                             observed_max=float(stub.max()),
                             terrainlevel=float(r.terrainlevel), **pred))
        print()

    # Second pass on a fine depth grid, purely so the figures can draw an
    # exceedance curve. Reusing the estimators with a denser `depths_m` keeps
    # the curve and the headline numbers from ever diverging.
    grid = [round(d, 2) for d in np.arange(0.0, 3.01, 0.05)]
    cfg_fine = dict(cfg, thresholds=dict(cfg["thresholds"], depths_m=grid))
    curves = []
    for ts in targets:
        r, stub = inv.loc[ts], series[ts]
        ctx = dict(ctx_by_target[ts], cfg=cfg_fine)
        for name in REPORT:
            pred = ESTIMATORS[name](stub, ctx)
            for d in grid:
                key = f"rate_depth{d}"
                if key in pred:
                    curves.append(dict(ts_id=ts, estimator=name, depth_m=d,
                                       rate=pred[key]))
    pd.DataFrame(curves).to_parquet(
        Path(args.out or Path(cfg["out_dir"])).parent / "odense_curves.parquet"
        if args.out else Path(cfg["out_dir"]) / "odense_curves.parquet", index=False)

    out = pd.DataFrame(rows)
    dest = Path(args.out or Path(cfg["out_dir"]) / "odense_estimates.parquet")
    out.to_parquet(dest, index=False)

    pd.set_option("display.width", 220)
    show = ["ts_id", "estimator", "rate_over_stubmax"] + \
           [f"rate_depth{d}" for d in depths if f"rate_depth{d}" in out.columns] + \
           ["q50", "q90", "q98"]
    print("=" * 100)
    print("ESTIMATES (rate = fraction of the long run; q* in m DVR90)")
    print("=" * 100)
    print(out[show].to_string(index=False, float_format=lambda v: f"{v:8.4f}"))
    print(f"\nwrote {dest}")
    return out


if __name__ == "__main__":
    main()
