"""The deliverable: distributions for the six Odense wells.

Five sensors installed 2025-11-05..20 with seven months of record, plus
``DK_28399`` nearby, which ran 2019-2021. Everything upstream exists to make this
one prediction defensible.

**The production model uses every well, including the neighbours.** That is the
right default and it took a correction to get to. Cross-validation already
answers "can this generalise to a location it has never seen" -- buffered spatial
blocks, neighbours within 5 km dropped from each training fold. Making the
production model re-prove it costs 48 of 130 Danish wells, including several
within 3-4 km of the targets in the same aquifer, and buys nothing: the targets
have no measured climatology, so a neighbour's record is information, not
leakage. Excluding it is the opposite of what a hydrologist would do.

The neighbour-free model is still fitted, and the **gap between the two is
reported**, because it answers a question a reader should ask: how much of this
estimate rests on local data? If they agree, the prediction is carried by the
regional signal and would transfer to a new site. If they diverge, it is carried
by the neighbours -- still valid, but it means a sensor somewhere new would be
predicted less well.

**``DK_28399`` is a free holdout.** Its 2.74-year record is below the training
gate, so it was never a training well. Truncating it to the Odense footprint and
scoring the remainder is the only end-to-end check available on a real well that
the model has genuinely never seen -- with the caveat, stated in the output, that
2.74 years is itself an uncertain estimate of a climatology.

Predictions are inverted back to metres and then to depth below terrain, which is
the form a decision is actually made in. Intervals ship with every number: a
point estimate of exceedance without a width is the failure mode this package
exists to avoid.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from civica import batching, features, paths, pool, scoring, statics, wells
from civica import cases as cases_mod
from civica.config import Config

#: The five 2025 installations plus the nearby 2019-2021 well.
TARGETS = ("DK_35230", "DK_35262", "DK_35229", "DK_35163", "DK_35196", "DK_28399")


def _footprint(cfg: Config, s: pd.Series) -> pd.Series:
    """Truncate a record to the deployment footprint if it is longer than one.

    This is not tidying. A model trained on seven-month windows is being asked
    about a seven-month window; handing it ``DK_28399``'s full 2.74 years puts
    ``frac_year`` and ``duration_days`` five times outside anything in training,
    and the model extrapolates -- observed directly, it predicted a q98 water
    level 12.6 m *above* terrain. Every target is presented in the regime the
    model was actually fitted for, and for ``DK_28399`` the remainder of its
    record then becomes the holdout truth.
    """
    w = cfg.window
    span_months = (s.index.max() - s.index.min()).days / 30.44
    if span_months <= w.matched_stub_months * 1.25:
        return s

    start = pd.Timestamp(year=s.index.min().year, month=w.matched_start_month,
                         day=w.matched_start_day)
    if start < s.index.min():
        start = start + pd.DateOffset(years=1)
    end = start + pd.DateOffset(months=w.matched_stub_months)
    cut = s[(s.index >= start) & (s.index < end)]
    return cut if len(cut) >= w.min_stub_obs else s.iloc[:int(len(s) * 0.25)]


def build_target_cases(cfg: Config, variant: str, targets=TARGETS,
                       *, truncate: bool = True) -> pd.DataFrame:
    """One case per target well, whose stub is that well's observed record."""
    inv = wells.for_variant(variant).drop_duplicates("well").set_index("well")
    df = pool.load_variant(variant, wells=list(targets))
    series = pool.as_series(df)

    from civica.climate import ANTECEDENT_YEARS, Climate
    climate = Climate()

    rows = []
    for well in targets:
        s = series.get(well)
        if s is None or len(s) < cfg.window.min_stub_obs:
            print(f"  {well}: only {0 if s is None else len(s)} observations, skipped")
            continue
        full_n = len(s)
        if truncate:
            s = _footprint(cfg, s)
            if len(s) < full_n:
                print(f"  {well}: {full_n} obs truncated to the {cfg.window.matched_stub_months}"
                      f"-month footprint ({len(s)} obs, {s.index.min().date()}"
                      f"..{s.index.max().date()})")
        meta = inv.loc[well]
        lo = int(pd.DatetimeIndex(series[well].index).searchsorted(s.index.min(), "left"))
        med = float(s.median())
        iqr = float(np.subtract(*np.percentile(s.to_numpy(), [75, 25])))
        anom = climate.anomaly(well, meta["source"], meta["lon"], meta["lat"],
                               s.index.min(), s.index.max())
        ante = {y: climate.antecedent(well, meta["source"], meta["lon"], meta["lat"],
                                      s.index.min(), y).z
                for y in ANTECEDENT_YEARS}
        feats = features.stub_features(
            s, terrain_m=meta["terrain_m"], z_recharge=anom.z,
            cadence_days=meta["cadence_days_median"], antecedent=ante)
        rows.append({
            "case_id": -abs(hash(well)) % (2**31), "variant": variant, "well": well,
            "source": meta["source"], "site_id": meta["site_id"],
            "block_25km": meta["block_25km"], "terrain_m": meta["terrain_m"],
            "stub_start": s.index.min(), "stub_end": s.index.max(),
            "n_stub": len(s), "med_stub_m": med, "iqr_stub_m": iqr,
            "target_lo": int(lo), "target_hi": int(lo + len(s)),
            # What is left to score against once the stub is taken out: zero for
            # the five 2025 sensors, 113 for DK_28399. It is NOT len(s) -- that
            # is the stub -- and getting it wrong makes a well with no truth at
            # all look like it has as much as it was given.
            "n_well": full_n,
            "n_target": (full_n - len(s)) if cfg.window.exclude_stub else full_n,
            "z_recharge": anom.z, "pct": anom.pct, "n_ref_years": anom.n_ref_years,
            **{f"z_ante_{y}y": v for y, v in ante.items()},
            **{f"f_{k}": v for k, v in feats.items()},
        })
    return pd.DataFrame(rows)


def training_cases(cfg: Config, case_tag: str, *, exclude_odense: bool):
    """Training cases, optionally with the Odense neighbourhood removed."""
    cases, folds, labels = cases_mod.load(case_tag)
    if not exclude_odense:
        return cases, folds, labels

    keep = ~(cases["dist_odense_km"] <= cfg.splits.holdout_radius_km).fillna(False)
    dropped_wells = cases.loc[~keep, "well"].nunique()
    print(f"  Odense holdout: dropping {int((~keep).sum())} cases from "
          f"{dropped_wells} wells within {cfg.splits.holdout_radius_km:g} km")
    return cases[keep].reset_index(drop=True), folds, labels


def _manifest(cfg: Config, case_tag: str, model_name: str, cases, exclude_odense):
    from civica.models import registry

    return {
        "model": model_name, "case_tag": case_tag,
        "config_hash": cfg.hash(),
        "case_fingerprint": registry.case_fingerprint(cases),
        "exclude_odense": bool(exclude_odense),
        "holdout_radius_km": cfg.splits.holdout_radius_km if exclude_odense else None,
        "n_cases": len(cases), "n_wells": int(cases["well"].nunique()),
        "saved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def fit_production(cfg: Config, case_tag: str, model_name: str,
                   *, exclude_odense: bool = False, save: bool = True):
    """Fit the production model on the whole (optionally Odense-free) set.

    This is a different model from anything cross-validation produced: each CV
    fit is missing a different fold, so none of them is the one whose numbers get
    published. This one sees every eligible well except the target
    neighbourhood -- a training set that matches no fold -- so it has to be
    fitted separately, and therefore ought to be *kept*.
    """
    from civica.models import registry

    cases, _, _ = training_cases(cfg, case_tag, exclude_odense=exclude_odense)
    batch = batching.build_batch(cases, cfg, case_tag)
    model = registry.build(model_name, cfg).fit(batch, cfg)

    if save:
        out = paths.final_model(case_tag, model_name
                                + ("__no_neighbours" if exclude_odense else ""))
        model.save(out)
        (out / "manifest.json").write_text(json.dumps(
            _manifest(cfg, case_tag, model_name, cases, exclude_odense), indent=2))
        print(f"  saved production model -> {out.relative_to(paths.ROOT)}")
    return model, batch


def load_production(cfg: Config, case_tag: str, model_name: str,
                    *, exclude_odense: bool = False):
    """Load a saved production model, or None if absent or stale.

    Stale means: built from a different case table, a different config, or a
    different holdout. Silently reusing a model fitted before the cases were
    rebuilt is exactly the failure the prediction artefacts must not have, so a
    mismatch reports why and returns nothing rather than guessing.
    """
    from civica.models import registry

    out = paths.final_model(case_tag, model_name
                            + ("__no_neighbours" if exclude_odense else ""))
    man_path = out / "manifest.json"
    if not man_path.exists():
        return None

    man = json.loads(man_path.read_text())
    cases, _, _ = training_cases(cfg, case_tag, exclude_odense=exclude_odense)
    want = _manifest(cfg, case_tag, model_name, cases, exclude_odense)
    for key in ("config_hash", "case_fingerprint", "exclude_odense",
                "holdout_radius_km"):
        if man.get(key) != want[key]:
            print(f"  saved production model is stale ({key}: "
                  f"{man.get(key)!r} != {want[key]!r}) -- refitting")
            return None
    try:
        model = registry.build(model_name, cfg).restore(out, cfg)
    except Exception as exc:                       # torch/lightning version drift
        print(f"  could not load saved production model ({exc}) -- refitting")
        return None
    print(f"  loaded production model from {out.relative_to(paths.ROOT)} "
          f"(fitted {man['saved_utc']}, {man['n_wells']} wells)")
    return model


def production_model(cfg: Config, case_tag: str, model_name: str,
                     *, exclude_odense: bool = False, refit: bool = False):
    """The production model: loaded if it is there and fresh, else fitted once."""
    if not refit:
        model = load_production(cfg, case_tag, model_name,
                                exclude_odense=exclude_odense)
        if model is not None:
            return model
    return fit_production(cfg, case_tag, model_name,
                          exclude_odense=exclude_odense)[0]


def predict(cfg: Config, case_tag: str, model_name: str, targets=TARGETS,
            *, exclude_odense: bool = False, refit: bool = False
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantile curves and depth-exceedance curves for the target wells."""
    variant = paths.pool_variant(case_tag)
    model = production_model(cfg, case_tag, model_name,
                             exclude_odense=exclude_odense, refit=refit)

    tcases = build_target_cases(cfg, variant, targets)
    if tcases.empty:
        raise RuntimeError("no target wells had a usable record")

    x, columns = features.assemble(tcases, statics.load(cfg))
    batch = batching.Batch(
        case_id=tcases["case_id"].to_numpy(),
        x=x.to_numpy(dtype=np.float32),
        y=np.zeros((len(tcases), 1)), mask=np.ones((len(tcases), 1), dtype=bool),
        med_stub=tcases["med_stub_m"].to_numpy(dtype=float),
        iqr_stub=tcases["iqr_stub_m"].to_numpy(dtype=float),
        terrain=tcases["terrain_m"].to_numpy(dtype=float),
        source=tcases["source"].to_numpy(), well=tcases["well"].to_numpy(),
        weight=np.ones(len(tcases)), columns=columns,
    )
    # The stub's own shape, for the "do nothing" comparison in the report.
    ragged = batching.RaggedPool(pool.load_variant(variant, wells=list(targets)))
    batch.stub_q_levels = batching.STUB_Q
    batch.stub_q_curve = np.asarray([
        np.quantile(
            (ragged.stub(r.well, int(r.target_lo), int(r.target_hi)) - r.med_stub_m)
            / r.iqr_stub_m, batching.STUB_Q)
        for r in tcases.itertuples(index=False)])

    q = np.asarray(cfg.scoring.report_quantiles)
    curve_y = model.predict_quantiles(batch, q)
    gwl = scoring.quantiles_to_metres(curve_y, batch.med_stub, batch.iqr_stub)
    depth = scoring.quantiles_to_depth(gwl, batch.terrain)

    est = tcases[["well", "site_id", "stub_start", "stub_end", "n_stub",
                  "med_stub_m", "iqr_stub_m", "terrain_m",
                  "z_recharge", "pct", "n_ref_years"]].copy()
    est["model"] = model_name
    est["variant"] = case_tag
    est["odense_excluded"] = exclude_odense
    for i, level in enumerate(q):
        est[f"gwl_q{int(round(level * 100)):02d}_m"] = gwl[:, i]
        est[f"depth_q{int(round(level * 100)):02d}_m"] = depth[:, i]

    # Fine curve: P(water table within d of the surface), the decision output.
    fine_q = scoring.q_grid(cfg.scoring.crps_grid_k)
    fine_gwl = scoring.quantiles_to_metres(model.predict_quantiles(batch, fine_q),
                                           batch.med_stub, batch.iqr_stub)
    fine_depth = scoring.quantiles_to_depth(fine_gwl, batch.terrain)
    grid = np.round(np.arange(0.0, 3.001, 0.05), 3)
    prob = scoring.exceedance_from_quantiles(fine_q, fine_depth, grid)

    curves = pd.DataFrame({
        "well": np.repeat(batch.well, len(grid)),
        "depth_m": np.tile(grid, len(batch.well)),
        "p_within": prob.ravel(),
    })
    curves["model"] = model_name
    curves["variant"] = case_tag
    return est, curves


def local_data_value(cfg: Config, case_tag: str, model_name: str,
                     targets=TARGETS, *, refit: bool = False) -> pd.DataFrame:
    """How much of each target's estimate rests on nearby wells.

    Predicts twice -- once with every well, once with the target neighbourhood
    removed -- and reports the difference per well and quantile. Small
    differences mean the estimate is carried by the regional and German signal
    and would transfer to a new site; large ones mean it leans on the
    neighbours, which is legitimate but bounds how well a sensor somewhere new
    could be predicted.
    """
    with_all, _ = predict(cfg, case_tag, model_name, targets,
                          exclude_odense=False, refit=refit)
    without, _ = predict(cfg, case_tag, model_name, targets,
                         exclude_odense=True, refit=refit)
    cols = [c for c in with_all.columns if c.startswith("depth_q")]
    a = with_all.set_index("well")[cols]
    b = without.set_index("well")[cols].reindex(a.index)
    out = (a - b).add_suffix("_delta")
    out.insert(0, "max_abs_delta_m", (a - b).abs().max(axis=1))
    return out.round(4)


def holdout_report(cfg: Config, case_tag: str, model_name: str,
                   well: str = "DK_28399", *, exclude_odense: bool = False,
                   refit: bool = False) -> pd.DataFrame:
    """Score one real well end-to-end: truncate to the footprint, predict, compare.

    The only genuinely out-of-sample check on a Danish well. Its record is below
    the training gate, so it was never a training case by construction rather
    than by any radius -- which is what keeps it usable however the production
    model is fitted.

    One row per stub window, and the window is *identified*: matched mode
    generates one per feasible install year, so a bare row of metrics cannot be
    read without knowing which seven months produced it.
    """
    from civica.models import base

    variant = paths.pool_variant(case_tag)
    inv = wells.for_variant(variant).drop_duplicates("well").set_index("well")
    if well not in inv.index:
        return pd.DataFrame()

    model = production_model(cfg, case_tag, model_name,
                             exclude_odense=exclude_odense, refit=refit)
    holdout = cases_mod.build(cfg, variant, wells_subset=[well], progress=False)[0]
    if holdout.empty:
        return pd.DataFrame()

    batch = batching.build_batch(holdout, cfg, case_tag)
    scored = base.score(model, batch, cfg)

    # Which window each row is. Without these the rows are unreadable.
    ident = holdout.set_index("case_id")[
        ["stub_start", "stub_end", "n_stub", "n_target",
         "med_stub_m", "iqr_stub_m", "z_recharge"]]
    scored = scored.join(ident, on="case_id")
    scored.insert(1, "neighbours_used", not exclude_odense)
    scored["span_years"] = float(inv.loc[well, "span_years"])
    return scored


def holdout_comparison(cfg: Config, case_tag: str, model_name: str,
                       well: str = "DK_28399", *, refit: bool = False) -> pd.DataFrame:
    """``DK_28399`` scored with and without the target neighbourhood.

    The only place where truth and the neighbour question exist together. The
    six Odense targets have no measured climatology, so comparing predictions
    there bounds how much the answer *depends* on local data but cannot say
    which answer is better. This well has 2.74 years of real record and sits
    ~300 m from the targets, so here the difference is an accuracy difference.

    Read it with the caveat that 2.74 years is itself an uncertain estimate of a
    climatology -- the sign is informative, the third decimal is not.
    """
    frames = []
    for excl in (False, True):
        f = holdout_report(cfg, case_tag, model_name, well,
                           exclude_odense=excl, refit=refit)
        if not f.empty:
            frames.append(f)
    if not frames:
        return pd.DataFrame()

    d = pd.concat(frames, ignore_index=True)
    keep = ["stub_start", "n_stub", "neighbours_used", "crps_m", "nll_y",
            "cover80", "cover90"] + [c for c in d.columns if c.startswith("err_q")]
    wide = d[[c for c in keep if c in d.columns]].copy()
    wide["stub_start"] = pd.to_datetime(wide["stub_start"]).dt.date
    return wide.sort_values(["stub_start", "neighbours_used"]).reset_index(drop=True)


def write(est: pd.DataFrame, curves: pd.DataFrame) -> None:
    paths.ensure_dirs()
    est.to_parquet(paths.ODENSE_ESTIMATES, index=False)
    curves.to_parquet(paths.ODENSE_CURVES, index=False)
