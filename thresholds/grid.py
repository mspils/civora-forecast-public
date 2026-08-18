"""Grid over (regressor x distribution head), scored against actual distributions.

The two choices that define the learned estimator -- which regressor maps
covariates to a label, and which head turns that label into a distribution --
are both hyperparameters. This runs the product of them and reports real
out-of-sample scores, so neither is settled by argument.

Scoring is against each well's OWN empirical quantiles, out of sample under
grouped CV. Two numbers are reported because they disagree and the disagreement
matters: ``qmae`` over all reported quantiles, and ``qmae_tail`` at the highest
one. For threshold work only the tail is decision-relevant, and a head can win
on the average while being visibly wrong where it counts.

The ceiling is reported alongside: the same head fitted directly to the well's
own record, i.e. what it could achieve with a perfect regressor. The gap
between ceiling and achieved separates "this family cannot represent these
wells" from "these labels cannot be predicted from statics".

    python -m thresholds.grid --heads lmoments,skewnorm,quantile --models ridge,hgb
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold
from tqdm import tqdm

from thresholds.benchmark import seasonal_cycle, seasonal_moments
from thresholds.climate import ClimateIndex
from thresholds.heads import build_heads
from thresholds.inventory import load_config, load_series
from thresholds.ml import stub_features
from thresholds.statics import build_features
from thresholds.sweep import MODELS, outer_splits


def build_cases(cfg, donors, series, climate, cycle, statics):
    """One row per donor stub: features, plus the well it came from."""
    from thresholds.benchmark import build_cases as _cases
    frame = _cases(donors, series, cfg, "matched")
    rows, wells, groups = [], [], []
    for _, c in frame.iterrows():
        s = series[c.ts_id]
        stub = s[(s.index >= c.stub_start) & (s.index < c.stub_end)]
        if len(stub) < cfg["benchmark"]["min_stub_obs"]:
            continue
        mu, sd = seasonal_moments(stub, cycle)
        if not np.isfinite(sd) or sd <= 0:
            continue
        z = climate.anomaly(donors.at[c.ts_id, "lon"], donors.at[c.ts_id, "lat"],
                            c.stub_start, c.stub_end)[0]
        f = stub_features(stub, mu, sd, z if np.isfinite(z) else 0.0, cycle,
                          terrainlevel=donors.at[c.ts_id, "terrainlevel"])
        f.update(statics.get(c.ts_id, {}))
        rows.append(f); wells.append(c.ts_id); groups.append(donors.at[c.ts_id, "loc_id"])
    return pd.DataFrame(rows).fillna(0.0), np.asarray(wells), np.asarray(groups)


def run_cell(model_name, head, X, wells, groups, labels, truth_q, qs,
             outer_folds, inner_folds, progress):
    """One (regressor, head) cell: grouped outer CV, nested grid search."""
    est, param_grid = MODELS[model_name]
    Y = np.vstack([labels[w] for w in wells])
    preds = np.full(Y.shape, np.nan)
    splits = list(outer_splits(X, Y[:, 0], groups, outer_folds))
    bar = tqdm(splits, desc=f"{model_name:11s} {head.name:10s}", mininterval=30.0,
               miniters=1, ascii=True, disable=not progress, leave=False)
    for tr, te in bar:
        n_inner = min(inner_folds, len(np.unique(groups[tr])))
        if n_inner < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for j in range(Y.shape[1]):
                gs = GridSearchCV(est, param_grid, cv=GroupKFold(n_splits=n_inner),
                                  scoring="neg_mean_absolute_error", n_jobs=1)
                gs.fit(X[tr], Y[tr, j], groups=groups[tr])
                preds[te, j] = gs.best_estimator_.predict(X[te])

    errs, tails = [], []
    for i, w in enumerate(wells):
        if not np.all(np.isfinite(preds[i])):
            continue
        curve = head.to_curve(preds[i], qs)
        errs.append(np.abs(curve - truth_q[w]).mean())
        tails.append(abs(curve[-1] - truth_q[w][-1]))
    return float(np.mean(errs)), float(np.mean(tails)), len(errs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--heads", default="lmoments,skewnorm,gumbel_l,pearson3,norm,quantile")
    p.add_argument("--models", default="ridge,knn,rf,hgb")
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    inv = pd.read_parquet(Path(cfg["out_dir"]) / "inventory.parquet")
    donors = inv[inv.is_donor]
    series = {t: s for t, s in load_series(cfg).items() if t in set(donors.index)}
    qs = np.asarray(cfg["thresholds"]["quantiles"])
    cycle = seasonal_cycle(series, list(series))
    climate = ClimateIndex(cfg["pool"]["era5_dir"])

    Xs, _ = build_features(donors, cfg["pool"]["static_csv"], cfg.get("m1", {}).get("features"))
    statics = {ts: r.to_dict() for ts, r in Xs.iterrows()}
    X, wells, groups = build_cases(cfg, donors, series, climate, cycle, statics)
    print(f"{len(X)} cases, {len(np.unique(wells))} wells, {len(np.unique(groups))} groups, "
          f"{X.shape[1]} features")

    zs = {ts: ((s - s.mean()) / s.std()).to_numpy() for ts, s in series.items()}
    pool = np.concatenate(list(zs.values()))
    truth_q = {ts: np.quantile(z, qs) for ts, z in zs.items()}
    heads = build_heads([h.strip() for h in args.heads.split(",")], pooled_shape=pool)

    out = Path(args.out or Path(cfg["out_dir"]) / "head_model_grid.parquet")
    rows = []
    for hname, head in heads.items():
        labels = {ts: head.target(z, qs) for ts, z in zs.items()}
        # Ceiling: the head fitted directly to the well's own record.
        ceil = np.mean([abs(head.to_curve(labels[ts], qs)[-1] - truth_q[ts][-1]) for ts in zs])
        for mname in [m.strip() for m in args.models.split(",")]:
            qmae, qtail, n = run_cell(mname, head, X, wells, groups, labels, truth_q,
                                      qs, args.outer_folds, args.inner_folds,
                                      not args.no_progress)
            rows.append(dict(head=hname, model=mname, n=n, qmae=qmae,
                             qmae_tail=qtail, ceiling_tail=float(ceil),
                             gap_tail=float(qtail - ceil)))
            pd.DataFrame(rows).to_parquet(out, index=False)
            print(f"  {hname:10s} {mname:11s} qmae {qmae:.4f}  tail {qtail:.4f}  "
                  f"(ceiling {ceil:.4f}, gap {qtail-ceil:+.4f})", flush=True)

    res = pd.DataFrame(rows).sort_values("qmae_tail")
    pd.set_option("display.width", 200)
    print(f"\n{res.to_string(index=False, float_format=lambda v: f'{v:8.4f}')}")
    print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    main()
