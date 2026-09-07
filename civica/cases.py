"""Turn long records into (stub -> that well's climatology) training cases.

The protocol: take a well whose own record is long enough to *be* an answer,
truncate it to a short window, hand a model only that window, and score its
predicted long-run distribution against what the well actually did. Each such
truncation is one case.

**Window modes.**

``matched``
    The deployment footprint exactly: 5 November plus seven months, which is
    what the five Odense sensors saw. Not incidental -- that window covers one
    recharge season and no late-summer minimum, so it biases the median up and
    the upper tail down, and no single scaling correction fixes both ends.

``random``
    Uniformly placed starts across several durations. Gives the window
    descriptors something to explain.

``mixed`` (default for training)
    Both. The reason is not volume. With the calendar window fixed, the climate
    anomaly varies almost entirely *across years* -- measured on the Danish
    pool, its spread across years within a well is 1.03 against 0.27 across
    wells within a year -- so in matched-only training ``z_recharge`` is close to
    a "which year did you install in" indicator, and its effective degrees of
    freedom is the number of install years (~20), not the number of cases.
    Varying the window decorrelates the anomaly from the calendar year. Scoring
    still happens on matched-footprint cases, because that is the deployment
    condition.

**The target is the well's own record, minus the stub.** Excluding the stub
shifts the estimand by about -0.03 stub-IQR, which is negligible -- that is not
why it is done. It is done because at deployment nothing outside the stub has
been observed, so the objective should be out-of-sample the same way; and
because the leaked share correlates with record length, which is exactly the
kind of quantity this package refuses to let a model condition on.

**Target values are not stored here.** GER at six windows per well would mean
tens of millions of duplicated observations. Each case instead records a
half-open row range into that well's slice of the pool, and the Dataset
resolves values at sample time.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from tqdm import tqdm

from civica import climate as climate_mod
from civica import dist, features, paths, pool, spatial, statics, wells
from civica.config import Config

#: Quantiles of the standardised target stored per case, for baseline scoring
#: and diagnostics. Not the training target -- that is the raw values.
TRUTH_Q = (0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995)

#: A target sample smaller than this cannot stand in for a climatology.
MIN_TARGET_OBS = 100


def _matched_windows(cfg: Config, start, end) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    w = cfg.window
    out = []
    for year in range(start.year - 1, end.year + 1):
        s = pd.Timestamp(year=year, month=w.matched_start_month, day=w.matched_start_day)
        e = s + pd.DateOffset(months=w.matched_stub_months)
        if s >= start and e <= end:
            out.append((s, e))
    return out


def _random_windows(cfg: Config, start, end, rng, n: int) -> list:
    w = cfg.window
    out = []
    for _ in range(n):
        months = int(rng.choice(w.stub_months))
        latest = end - pd.DateOffset(months=months)
        if latest <= start:
            continue
        s = start + pd.Timedelta(days=int(rng.integers(0, (latest - start).days + 1)))
        out.append((s, s + pd.DateOffset(months=months)))
    return out


def generate_windows(cfg: Config, start, end, rng) -> list:
    """Candidate stub windows for one well, capped at ``windows_per_well``."""
    cap = cfg.window.windows_per_well
    mode = cfg.window.mode

    if mode == "matched":
        cand = _matched_windows(cfg, start, end)
    elif mode == "random":
        cand = _random_windows(cfg, start, end, rng, cfg.window.n_origins)
    elif mode == "mixed":
        # Half the budget on the deployment footprint, half on varied windows,
        # so the model sees the shape it will be asked about and enough others
        # to tell the window apart from the year.
        half = max(cap // 2, 1)
        matched = _matched_windows(cfg, start, end)
        if len(matched) > half:
            idx = rng.choice(len(matched), half, replace=False)
            matched = [matched[i] for i in sorted(idx)]
        cand = matched + _random_windows(cfg, start, end, rng, cfg.window.n_origins)
    else:
        raise ValueError(f"unknown window mode {mode!r}")

    if len(cand) > cap:
        idx = rng.choice(len(cand), cap, replace=False)
        cand = [cand[i] for i in sorted(idx)]
    return cand


def _case_rows(cfg: Config, meta, values: np.ndarray, dates: pd.DatetimeIndex,
               windows) -> list[dict]:
    """One row per usable window of one well."""
    w = cfg.window
    rows = []
    for start, end in windows:
        lo = int(dates.searchsorted(start, "left"))
        hi = int(dates.searchsorted(end, "left"))
        n_stub = hi - lo
        if n_stub < w.min_stub_obs:
            continue

        stub_v = values[lo:hi]
        med = float(np.median(stub_v))
        iqr = float(np.subtract(*np.percentile(stub_v, [75, 25])))
        # A near-flat stub makes y = (x - m)/IQR explode and takes the NLL tail
        # with it. Dropping the case is honest; rescaling it would not be.
        if not np.isfinite(iqr) or iqr < w.min_iqr_stub_m:
            continue

        target = np.concatenate([values[:lo], values[hi:]]) if w.exclude_stub else values
        if len(target) < MIN_TARGET_OBS:
            continue

        y = (target - med) / iqr
        row = {
            "well": meta.well, "source": meta.source, "site_id": meta.site_id,
            "loc_id": getattr(meta, "loc_id", np.nan),
            "block_25km": meta.block_25km, "block_10km": meta.block_10km,
            "dist_odense_km": meta.dist_odense_km,
            "stub_start": dates[lo], "stub_end": dates[hi - 1],
            "n_stub": n_stub, "med_stub_m": med, "iqr_stub_m": iqr,
            "terrain_m": meta.terrain_m,
            "target_lo": lo, "target_hi": hi, "n_well": len(values),
            "n_target": len(target),
            "_stub": pd.Series(stub_v, index=dates[lo:hi]),
        }
        for q in TRUTH_Q:
            row[f"tru_y_q{int(round(q * 1000)):03d}"] = float(np.quantile(y, q))
        row["tru_y_mean"] = float(y.mean())
        row["tru_y_sd"] = float(y.std())
        row["tru_y_iqr"] = float(np.subtract(*np.percentile(y, [75, 25])))
        rows.append(row)
    return rows


def build(cfg: Config, variant: str, *, wells_subset=None, progress: bool = True):
    """Case table, folds and per-well labels for one variant."""
    inv = wells.for_variant(variant)
    inv = inv[inv["eligible_train"]] if wells_subset is None else \
        inv[inv["well"].isin(wells_subset)]
    if wells_subset is None and cfg.quality.dedupe_loc_id:
        n_before = len(inv)
        inv = inv[inv["is_loc_representative"]]
        if len(inv) < n_before:
            print(f"  dedupe by borehole: {len(inv)} of {n_before} wells "
                  "(one time series per loc_id)")
    inv = inv.drop_duplicates("well").reset_index(drop=True)

    df = pool.load_variant(variant, wells=inv["well"].tolist())
    series = pool.as_series(df)

    rows = []
    for meta in tqdm(list(inv.itertuples(index=False)), desc="  windows",
                     disable=not progress, unit="well"):
        s = series.get(meta.well)
        if s is None or len(s) < MIN_TARGET_OBS:
            continue
        # Seeded per well, so adding a well never renumbers another's windows.
        rng = np.random.default_rng(abs(hash((cfg.window.seed, meta.well))) % (2**32))
        wins = generate_windows(cfg, s.index.min(), s.index.max(), rng)
        rows += _case_rows(cfg, meta, s.to_numpy(), pd.DatetimeIndex(s.index), wins)

    if not rows:
        raise RuntimeError(f"{variant}: no usable cases")

    stubs = [r.pop("_stub") for r in rows]
    cases = pd.DataFrame(rows)
    cases.insert(0, "case_id", np.arange(len(cases), dtype=np.int64))
    cases.insert(1, "variant", variant)

    cases = _attach_climate(cases, inv, progress=progress)
    cases = _attach_features(cases, inv, stubs)
    folds = _assign_folds(cfg, cases, inv)
    labels = _well_labels(cfg, series, cases, progress=progress)
    return cases, folds, labels


def _attach_climate(cases: pd.DataFrame, inv: pd.DataFrame, *, progress=True) -> pd.DataFrame:
    coords = inv.set_index("well")[["lon", "lat"]]
    win = cases[["well", "source", "stub_start", "stub_end"]].copy()
    win = win.join(coords, on="well")
    anom = climate_mod.Climate().frame(win, progress=progress)
    keep = ["z_recharge", "value_mm", "n_ref_years", "pct", "backend"]
    keep += [c for c in anom.columns if c.startswith(("z_ante_", "pct_ante_"))]
    return cases.join(anom[keep])


def _attach_features(cases: pd.DataFrame, inv: pd.DataFrame, stubs) -> pd.DataFrame:
    cadence = inv.set_index("well")["cadence_days_median"].to_dict()
    from civica.climate import ANTECEDENT_YEARS

    feats = [
        features.stub_features(
            stub, terrain_m=row.terrain_m, z_recharge=row.z_recharge,
            cadence_days=cadence.get(row.well, 1.0),
            antecedent={y: getattr(row, f"z_ante_{y}y", np.nan)
                        for y in ANTECEDENT_YEARS})
        for stub, row in zip(stubs, cases.itertuples(index=False))
    ]
    fdf = pd.DataFrame(feats).add_prefix("f_")
    return pd.concat([cases, fdf], axis=1)


def _assign_folds(cfg: Config, cases: pd.DataFrame, inv: pd.DataFrame) -> pd.DataFrame:
    used = inv[inv["well"].isin(cases["well"])].copy()
    used["block"] = used["block_25km"]
    folds = spatial.buffered_folds(
        used[["well", "block", "E3035", "N3035"]],
        n_folds=cfg.splits.n_folds, block_km=cfg.splits.block_km,
        buffer_km=cfg.splits.buffer_km, seed=cfg.splits.seed)
    return folds.merge(cases[["case_id", "well", "source"]], on="well", how="inner")


def _well_labels(cfg: Config, series, cases: pd.DataFrame, *, progress=True) -> pd.DataFrame:
    """Fit the family **once per well**, in the well's own robust space.

    Per well, not per case: the shape of a well's climatology is a property of
    the well, so refitting it for every stub would inject stub noise into the
    label. The per-case label the regressor actually sees is derived from this
    one by an exact affine map, which is available because every family here is
    location-scale in its first two parameters.
    """
    families = tuple(dict.fromkeys((*cfg.model.label_families, cfg.model.family)))
    rows = []
    for fam in families:
        for well in tqdm(sorted(cases["well"].unique()), desc=f"  labels[{fam}]",
                         disable=not progress, unit="well"):
            x = series[well].to_numpy()
            med = float(np.median(x))
            iqr = float(np.subtract(*np.percentile(x, [75, 25])))
            if iqr <= 0:
                continue
            p, cost, ok = dist.fit_by_crps(fam, (x - med) / iqr, seed=cfg.window.seed)
            row = {"well": well, "family": fam, "n_obs_used": len(x),
                   "med_well_m": med, "iqr_well_m": iqr, "fit_ok": ok,
                   "fit_crps_y": cost}
            for i, v in enumerate(p):
                row[f"p{i}"] = float(v)
            rows.append(row)
    return pd.DataFrame(rows)


def label_names(family: str) -> tuple[str, ...]:
    return ("shift", "log_ratio") + tuple(
        f"p{i}" for i in range(dist.FAMILIES[family]["n_params"]))


def case_labels(cases: pd.DataFrame, labels: pd.DataFrame, family: str) -> pd.DataFrame:
    """Per-case regression targets, derived exactly from the per-well fit.

    ``shift`` and ``log_ratio`` are the affine map from the well's own robust
    space into this case's stub-anchored space:

        y = (x - med_stub)/iqr_stub = a * (x - med_well)/iqr_well + b
        a = iqr_well/iqr_stub = exp(log_ratio),   b = (med_well - med_stub)/iqr_stub

    so predicting them, plus the well-space family parameters, determines the
    stub-space distribution exactly. They are also the two error modes the
    truncation problem is made of -- how far the stub's median sits from the
    truth, and how much the stub understates the spread -- so their individual
    out-of-sample R-squared says *which* correction the features can support.
    """
    have = set(labels["family"].unique())
    if family not in have:
        raise KeyError(
            f"no per-well labels for family {family!r}; the case table was built with "
            f"{sorted(have)}. Add it to model.label_families and rebuild the cases, "
            "or set model.family to one that is present.")
    # Filter first: the table is long over families, so indexing by well alone
    # would silently pick an arbitrary one.
    lab = labels[labels["family"] == family].drop(columns="family").set_index("well")
    j = cases[["case_id", "well", "med_stub_m", "iqr_stub_m"]].join(lab, on="well")
    out = pd.DataFrame({"case_id": j["case_id"].to_numpy()})
    out["shift"] = ((j["med_well_m"] - j["med_stub_m"]) / j["iqr_stub_m"]).to_numpy()
    out["log_ratio"] = np.log(j["iqr_well_m"].to_numpy() / j["iqr_stub_m"].to_numpy())
    for i in range(dist.FAMILIES[family]["n_params"]):
        out[f"p{i}"] = j[f"p{i}"].to_numpy()
    out["ok"] = j["fit_ok"].fillna(False).to_numpy()
    return out


def write(cfg: Config, variant: str, *, force: bool = False, progress: bool = True):
    tag = paths.tag(variant, cfg.window.mode)
    if paths.cases(tag).exists() and not force:
        print(f"  cases[{tag}]: cached")
        return load(tag)

    paths.ensure_dirs()
    cases, folds, labels = build(cfg, variant, progress=progress)
    cases.to_parquet(paths.cases(tag), index=False)
    folds.to_parquet(paths.folds(tag), index=False)
    labels.to_parquet(paths.well_labels(tag), index=False)

    scheme = {
        "variant": variant, "window_mode": cfg.window.mode,
        "windows_per_well": cfg.window.windows_per_well,
        "exclude_stub": cfg.window.exclude_stub,
        "n_folds": cfg.splits.n_folds, "block_km": cfg.splits.block_km,
        "buffer_km": cfg.splits.buffer_km, "seed": cfg.splits.seed,
        "family": cfg.model.family, "config_hash": cfg.hash(),
        "climate_df": climate_mod.year_effective_df(cases),
    }
    paths.folds_scheme(tag).write_text(json.dumps(scheme, indent=2, default=str))
    _report(cases, folds, labels, scheme)
    return cases, folds, labels


def _report(cases, folds, labels, scheme) -> None:
    by = cases.groupby("source")
    print(f"  {len(cases)} cases over {cases['well'].nunique()} wells "
          f"({cases['block_25km'].nunique()} blocks), mode={scheme['window_mode']}")
    for src, g in by:
        ratio = (g["tru_y_iqr"]).median()
        print(f"    {src}: {len(g):6d} cases, {g['well'].nunique():5d} wells | "
              f"median tru_y_q50 {g['tru_y_q500'].median():+.3f}, "
              f"tru_y_iqr {ratio:.3f}")
    cdf = scheme["climate_df"]
    print(f"    climate: {cdf['n_years']} distinct install years, "
          f"sd within-well {cdf['sd_within_well']:.2f} vs within-year "
          f"{cdf['sd_within_year']:.2f}")
    for fam, g in labels.groupby("family"):
        print(f"    labels[{fam}]: {g['fit_ok'].mean():.1%} converged, "
              f"median fit CRPS {g['fit_crps_y'].median():.4f}")
    for k in range(scheme["n_folds"]):
        f = folds[folds["fold"] == k]
        n_val = (f["role"] == "val").sum()
        n_buf = (f["role"] == "buffered_out").sum()
        print(f"    fold {k}: {n_val:6d} val cases, {n_buf:5d} buffered out")


def load(case_tag: str):
    return (pd.read_parquet(paths.cases(case_tag)),
            pd.read_parquet(paths.folds(case_tag)),
            pd.read_parquet(paths.well_labels(case_tag)))


def design_matrix(cases: pd.DataFrame, cfg: Config | None = None):
    return features.assemble(cases, statics.load(cfg))
