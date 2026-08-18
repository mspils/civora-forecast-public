"""Expected vs actual: predicted distributions against the truth, per well.

The scoreboard reports errors pooled over thousands of cases. This does the
complementary thing -- takes individual wells, hands an estimator only a short
stub, and draws the distribution it predicts next to the one the well actually
has. It is how you see *where* an estimator is wrong (tail, median, spread),
which a single MAE number cannot tell you.

Two populations:

  * **donors** -- a stub is cut from a long record, so the actual long-run
    distribution is known exactly. This is validation.
  * **holdout** -- a well too short to be a donor but long enough to check,
    e.g. DK_28399 (2.7 y). Truncated to the Odense footprint of ~7 months, its
    remaining 2 years act as an out-of-sample answer. This is the closest thing
    to a real test the Odense targets have.

    python -m thresholds.validate --wells 28399 --n-donors 5

Writes ``<out_dir>/validation_curves.parquet`` for plotting.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from thresholds.benchmark import (
    ESTIMATORS,
    build_cases,
    per_well_variance_fractions,
    pooled_z_samples,
    seasonal_cycle,
    seasonal_moments,
    variance_components,
)
from thresholds.climate import ClimateIndex
from thresholds.inventory import load_config, load_series
from thresholds.predict_wells import fit_climate_coef
from thresholds.statics import build_features

REPORT = ["stub_empirical", "regional_static_climate", "ml_skewnorm"]


def empirical_curve(series, terrainlevel, grid):
    """Actual fraction of observed days above each depth-below-terrain level."""
    return np.array([float((series >= terrainlevel - d).mean()) for d in grid])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--wells", default="28399", help="extra holdout wells (comma separated)")
    p.add_argument("--n-donors", type=int, default=5)
    p.add_argument("--stub-months", type=int, default=7)
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    inv = pd.read_parquet(Path(cfg["out_dir"]) / "inventory.parquet")
    series = load_series(cfg)
    donors = inv[inv.is_donor]
    dser = {t: s for t, s in series.items() if t in set(donors.index)}
    qs = cfg["thresholds"]["quantiles"]
    grid = [round(d, 2) for d in np.arange(0.0, 3.01, 0.05)]
    cfg_fine = dict(cfg, thresholds=dict(cfg["thresholds"], depths_m=grid))

    climate = ClimateIndex(cfg["pool"]["era5_dir"])
    cycle = seasonal_cycle(dser, list(dser))
    base = {
        "cycle": cycle,
        "z_pool": pooled_z_samples(dser, list(dser), rng=np.random.default_rng(42)),
        "var_frac": variance_components(dser, list(dser)),
        "cfg": cfg_fine,
    }

    # Pick donor wells whose distribution actually varies inside the plotted
    # 0-3 m window. Sampling evenly across depth-to-water instead gives mostly
    # degenerate panels: wells far below 3 m are flat at 0% and artesian ones
    # flat at 100%, and neither shows whether an estimator is any good.
    cand = donors[donors.terrainlevel.notna()].copy()
    cand["d_q50"] = cand.terrainlevel - cand.gwl_q50
    cand["d_q98"] = cand.terrainlevel - cand.gwl_q98
    informative = cand[(cand.d_q98 > 0.05) & (cand.d_q50 < 2.9)]
    picks = (informative.sort_values("d_q50")
             .iloc[np.linspace(0, len(informative) - 1,
                               min(args.n_donors, len(informative))).astype(int)]
             .index.tolist())
    print(f"  {len(informative)} of {len(cand)} donors have a curve that varies "
          f"inside 0-3 m; picked {len(picks)}")
    holdouts = [int(w) for w in args.wells.split(",") if w.strip()]

    rows = []
    for ts in picks + holdouts:
        s = series[ts]
        r = inv.loc[ts]
        # Stub: the Odense footprint. Prefer a November start; fall back to the
        # record's own beginning when the well does not span one.
        starts = [pd.Timestamp(y, 11, 5) for y in range(s.index.min().year, s.index.max().year + 1)]
        starts = [a for a in starts
                  if a >= s.index.min() and a + pd.DateOffset(months=args.stub_months) <= s.index.max()]
        a = starts[0] if starts else s.index.min()
        b = a + pd.DateOffset(months=args.stub_months)
        stub = s[(s.index >= a) & (s.index < b)]
        if len(stub) < 60:
            print(f"  DK_{ts}: stub too short ({len(stub)} obs), skipped")
            continue

        z_anom = climate.anomaly(r.lon, r.lat, a, b)[0]

        # Fit the climate coefficient on donor stubs matching THIS window's
        # calendar start and duration, rather than the placeholder constant that
        # was here before -- the slope varies with the regime (-0.39 for a
        # 7-month November stub, -0.09 for a 33-month one), so a fixed value
        # silently applies the wrong correction to any other footprint.
        const, slope, n_fit = fit_climate_coef(
            {k: v for k, v in dser.items() if k != ts}, donors, climate, a, b, cycle)
        ctx = dict(base, terrainlevel=r.terrainlevel, z_anom=z_anom, coef=(const, slope))

        # Per-well interannual share from M1, fitted leave-this-group-out, not
        # the pooled constant. Using the pooled value here made the validation
        # figure score a different estimator from the one the benchmark scores.
        others = [k for k in dser if k != ts and donors.at[k, "loc_id"] != r.loc_id]
        fr = per_well_variance_fractions({k: dser[k] for k in others}, others)
        Xall, _ = build_features(inv.loc[list(fr.index) + [ts]], cfg["pool"]["static_csv"],
                                 cfg.get("m1", {}).get("features"))
        mu_x, sd_x = Xall.loc[fr.index].mean(), Xall.loc[fr.index].std().replace(0, 1.0)
        ridge = RidgeCV(alphas=np.logspace(-2, 3, 20)).fit(
            ((Xall.loc[fr.index] - mu_x) / sd_x).to_numpy(), fr["frac_interannual"].to_numpy())
        fi = float(np.clip(ridge.predict(((Xall.loc[[ts]] - mu_x) / sd_x).to_numpy())[0], 0.05, 0.95))
        frac_seasonal, frac_interannual, frac_residual = base["var_frac"]
        rest = max(frac_seasonal + frac_residual, 1e-6)
        ctx["var_frac_static"] = (frac_seasonal / rest * (1 - fi), fi,
                                  frac_residual / rest * (1 - fi))

        if "ml_skewnorm" in REPORT:
            from thresholds.ml import (
                QuantileCurveModel,
                load_family_params,
                stub_features,
            )
            # Labels come from stage 1's persisted per-well fits, not a refit
            # here, so validation and the benchmark share identical targets.
            par = load_family_params(Path(cfg["out_dir"]) / "well_distributions.parquet",
                                     "skewnorm")
            # Train on every donor except this well, using one matched stub each.
            cases = build_cases(donors, dser, cfg, "matched")
            X, Y = [], []
            for _, c in cases.iterrows():
                if c.ts_id == ts:
                    continue
                d = dser[c.ts_id]
                st = d[(d.index >= c.stub_start) & (d.index < c.stub_end)]
                if len(st) < 60:
                    continue
                mu_, sd_ = seasonal_moments(st, cycle)
                za = climate.anomaly(donors.at[c.ts_id, "lon"], donors.at[c.ts_id, "lat"],
                                     c.stub_start, c.stub_end)[0]
                if c.ts_id not in par:
                    continue
                X.append(stub_features(st, mu_, sd_, za, cycle))
                Y.append(par[c.ts_id])
            model = QuantileCurveModel(family="skewnorm", quantiles=qs).fit(
                pd.DataFrame(X).fillna(0.0), np.array(Y))
            mu_s, sd_s = seasonal_moments(stub, cycle)
            feat = pd.DataFrame([stub_features(stub, mu_s, sd_s, z_anom, cycle)]).fillna(0.0)
            ctx["ml_z"] = model.predict(feat)[0]
            # Hand over the predicted PARAMETERS too: with them the estimator
            # evaluates the family's full ppf instead of interpolating between
            # the five reported quantiles, which start at q50 and so left the
            # entire lower half of the curve flat.
            ctx["ml_params"] = model.predict_params(feat)[0]
            ctx["ml_family"] = "skewnorm"

        actual = empirical_curve(s, r.terrainlevel, grid)
        for name in REPORT:
            pred = ESTIMATORS[name](stub, ctx)
            for i, d in enumerate(grid):
                rows.append(dict(ts_id=ts, loc_name=r.loc_name, estimator=name,
                                 depth_m=d, rate=pred.get(f"rate_depth{d}", np.nan),
                                 actual=actual[i],
                                 is_holdout=ts in holdouts,
                                 stub_months=args.stub_months,
                                 obs_span_years=float(r.span_years)))
        print(f"  DK_{ts} {str(r.loc_name)[:28]:28s} stub {a.date()}..{b.date()} "
              f"({len(stub)} obs)  full record {r.span_years:.1f} y  z_anom {z_anom:+.2f}  "
              f"slope {slope:+.2f} on {n_fit} stubs  frac_interannual {fi:.2f}")

    out = pd.DataFrame(rows)
    dest = Path(cfg["out_dir"]) / "validation_curves.parquet"
    out.to_parquet(dest, index=False)
    print(f"\nwrote {dest}")

    # Where does each estimator sit against truth, in one number per well?
    agg = (out.dropna(subset=["rate"])
              .assign(err=lambda d: d.rate - d.actual)
              .groupby(["ts_id", "estimator"])
              .agg(mae=("err", lambda e: e.abs().mean()), bias=("err", "mean"))
              .reset_index())
    pd.set_option("display.width", 200)
    print("\ncurve error vs the well's actual distribution (rate units):")
    print(agg.pivot(index="ts_id", columns="estimator", values="mae")
             .to_string(float_format=lambda v: f"{v:7.4f}"))
    return out


if __name__ == "__main__":
    main()
