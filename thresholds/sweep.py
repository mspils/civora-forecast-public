"""Regressor sweep for the M1 target: statics -> interannual variance share.

The scale correction is the only change that has moved the benchmark much
(bias cut 65-74%), and it is driven entirely by ``frac_interannual``, the share of a well's
variance that is interannual. M1 predicts that from site descriptors. This
compares candidate regressors on exactly that task.

**Nesting is the point.** Hyperparameters are selected by an inner grouped CV
run *inside each outer training fold*, never on the fold being scored. Tuning
on pooled data and reporting the best score is the standard way to manufacture
skill that evaporates out of sample, and with ~91 independent groups there is
plenty of room to do it by accident.

The honest baseline is the pooled mean: predicting every well's ``frac_interannual`` as the
donor average. A model that cannot beat that is worse than useless, because the
structured estimator already uses the pooled value for free.

    python -m thresholds.sweep
    python -m thresholds.sweep --models ridge,hgb --folds 20
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from thresholds.benchmark import per_well_variance_fractions
from thresholds.inventory import load_config, load_series
from thresholds.statics import build_features

# Grids are deliberately small. At n ~ 109 wells in ~91 groups, a large grid
# searched by an inner CV of a handful of folds will select on noise; the point
# is to compare model families, not to squeeze the last decimal.
MODELS = {
    "ridge": (Pipeline([("s", StandardScaler()), ("m", Ridge())]),
              {"m__alpha": [0.1, 1, 10, 100, 1000]}),
    "elasticnet": (Pipeline([("s", StandardScaler()), ("m", ElasticNet(max_iter=5000))]),
                   {"m__alpha": [0.01, 0.1, 1], "m__l1_ratio": [0.2, 0.5, 0.9]}),
    "knn": (Pipeline([("s", StandardScaler()), ("m", KNeighborsRegressor())]),
            {"m__n_neighbors": [3, 5, 10, 20], "m__weights": ["uniform", "distance"]}),
    "rf": (RandomForestRegressor(random_state=0, n_jobs=-1, n_estimators=150),
           {"min_samples_leaf": [2, 5, 10], "max_features": [0.5, 1.0]}),
    "extratrees": (ExtraTreesRegressor(random_state=0, n_jobs=-1, n_estimators=150),
                   {"min_samples_leaf": [2, 5, 10]}),
    "hgb": (HistGradientBoostingRegressor(random_state=0),
            {"max_depth": [2, 3, None], "learning_rate": [0.03, 0.1],
             "min_samples_leaf": [5, 10], "max_iter": [200]}),
}


def sd_inflation(frac_interannual, frac_seasonal=0.20, frac_residual=0.28,
                 cycle_frac_seen=0.9):
    """The sd multiplier a given interannual share implies.

    ``frac_interannual`` is not the quantity the estimator uses -- it enters only through
    ``sd_annual = sd_stub / sqrt(observable variance share)``. That map is
    strongly nonlinear: the same 0.10 error in ``frac_interannual`` moves the multiplier by
    0.09 at frac_interannual=0.25 but by 0.95 at 0.80. MAE on the share
    therefore weights
    every well equally while the estimator does not, and a model can win on it
    by being accurate exactly where accuracy is cheap.

    ``mae_inflation`` below reports the error in multiplier units instead, which
    is what actually propagates into the exceedance estimate. Defaults describe
    a single-year Nov-Jun stub (the Odense footprint).
    """
    frac_interannual = np.clip(np.asarray(frac_interannual, dtype=float), 0.0, 0.95)
    observable = ((cycle_frac_seen * frac_seasonal + frac_residual)
                  * (1 - frac_interannual) / max(frac_seasonal + frac_residual, 1e-6))
    return 1.0 / np.sqrt(np.maximum(observable, 1e-6))


def build_dataset(cfg):
    inv = pd.read_parquet(Path(cfg["out_dir"]) / "inventory.parquet")
    donors = inv[inv.is_donor]
    series = {t: s for t, s in load_series(cfg).items() if t in set(donors.index)}
    fr = per_well_variance_fractions(series, list(series))
    X, used = build_features(donors.loc[fr.index], cfg["pool"]["static_csv"],
                             cfg.get("m1", {}).get("features"))
    return X, fr["frac_interannual"].to_numpy(), donors.loc[fr.index, "loc_id"].to_numpy(), used


def outer_splits(X, y, groups, outer_folds):
    """Outer CV splits as boolean masks.

    ``outer_folds=0`` means leave-one-group-out (LOGO): every loc_id group is
    held out in turn, so with 91 groups that is 91 nested grid searches per
    model. ``outer_folds=k`` uses grouped k-fold instead -- groups still never
    straddle a fold boundary, but the cost drops by roughly 91/k. For comparing
    model families k=10 settles the question; LOGO is for the final number.
    """
    if outer_folds and outer_folds > 0:
        splitter = GroupKFold(n_splits=min(outer_folds, len(np.unique(groups))))
        for tr_i, te_i in splitter.split(X, y, groups):
            tr = np.zeros(len(y), bool); tr[tr_i] = True
            te = np.zeros(len(y), bool); te[te_i] = True
            yield tr, te
    else:
        for g in np.unique(groups):
            yield groups != g, groups == g


def evaluate(name, X, y, groups, inner_folds=3, outer_folds=10, progress=True):
    """Grouped outer CV with a grouped GridSearchCV inside each training fold."""
    est, grid = MODELS[name]
    preds = np.full(len(y), np.nan)
    splits = list(outer_splits(X, y, groups, outer_folds))
    # mininterval keeps this readable in a screen logfile: tqdm redraws with \r,
    # so a per-step refresh turns the log into megabytes of control characters.
    bar = tqdm(splits, desc=f"{name:11s}", mininterval=30.0, miniters=1,
               ascii=True, disable=not progress, leave=True)
    for tr, te in bar:
        n_inner = min(inner_folds, len(np.unique(groups[tr])))
        if n_inner < 2:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            search = GridSearchCV(est, grid, cv=GroupKFold(n_splits=n_inner),
                                  scoring="neg_mean_absolute_error", n_jobs=1)
            search.fit(X[tr], y[tr], groups=groups[tr])
            preds[te] = search.best_estimator_.predict(X[te])
    ok = np.isfinite(preds)
    err = preds[ok] - y[ok]
    base = y[ok].mean() - y[ok]
    # Decision-relevant error: the same discrepancy translated into the sd
    # multiplier the estimator actually applies.
    infl_err = sd_inflation(preds[ok]) - sd_inflation(y[ok])
    infl_base = sd_inflation(np.full(ok.sum(), y[ok].mean())) - sd_inflation(y[ok])
    return dict(model=name, n=int(ok.sum()),
                mae=float(np.abs(err).mean()),
                rmse=float(np.sqrt((err ** 2).mean())),
                r2=float(1 - (err ** 2).sum() / (base ** 2).sum()),
                mae_inflation=float(np.abs(infl_err).mean()),
                mae_inflation_base=float(np.abs(infl_base).mean()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--outer-folds", type=int, default=10,
                   help="grouped outer CV folds; 0 = leave-one-group-out (slow)")
    p.add_argument("--inner-folds", type=int, default=3,
                   help="grouped CV folds for hyperparameter search inside each training fold")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    X, y, groups, used = build_dataset(cfg)
    print(f"{len(y)} donor wells, {len(np.unique(groups))} loc_id groups, "
          f"{X.shape[1]} features: {used}")
    base_mae = float(np.abs(y.mean() - y).mean())
    print(f"baseline (pooled mean frac_interannual = {y.mean():.3f}): MAE {base_mae:.4f}\n")

    out = Path(args.out or Path(cfg["out_dir"]) / "m1_regressor_sweep.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = set(names) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown models {sorted(unknown)}; have {sorted(MODELS)}")

    pd.set_option("display.width", 200)
    rows = []
    for name in names:
        rows.append(evaluate(name, X, y, groups, inner_folds=args.inner_folds,
                             outer_folds=args.outer_folds, progress=not args.no_progress))
        # Written after EVERY model, not once at the end: a detached run that is
        # killed or times out should keep whatever finished.
        res = pd.DataFrame(rows).sort_values("mae")
        res["vs_baseline"] = (1 - res.mae / base_mae).map(lambda v: f"{v:+.1%}")
        res["vs_base_infl"] = (1 - res.mae_inflation / res.mae_inflation_base).map(lambda v: f"{v:+.1%}")
        res["base_mae"] = base_mae          # persisted, so plots need not back-derive it
        res.to_parquet(out, index=False)
        print(f"  {rows[-1]['model']:11s} MAE {rows[-1]['mae']:.4f}  "
              f"R2 {rows[-1]['r2']:+.3f}  ({1-rows[-1]['mae']/base_mae:+.1%} vs baseline)",
              flush=True)

    print(f"\n{res.to_string(index=False, float_format=lambda v: f'{v:8.4f}')}")
    print(f"\nwrote {out}")
    return res


if __name__ == "__main__":
    main()
