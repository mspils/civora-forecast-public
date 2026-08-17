#!/usr/bin/env python
"""Transfer evaluation for newly-instrumented DK wells (project goal 2).

Loads a model trained with ``gemsdk_main.py`` (which holds out a fraction of DK
wells as stand-ins for newly-installed sensors) and reports held-out-well
forecast skill, plus the per-(origin, member, step) predictions that stitch
into a continuous expected-GWL estimate.

Pipeline (all reuse, no new modelling):

  1. ``LightningModule_GEMS.from_disk(run_dir)`` restores the trained model and
     its ``args`` (including ``holdout_wells`` / ``holdout_history_days``).
  2. Build the shift-mode train dataset once so the per-well ``StandardScaler``s
     land on ``args.dynamic_scalers`` exactly as during training (held-out
     wells get the honest first-N-days scaler from dataset.py), then build the
     real-ECMWF-forecast test set which reads them back.
  3. ``predict_per_member`` produces per-(well, origin, member, step)
     predictions in meters; ``ensemble_to_series`` reduces the ensemble to a
     median + 10/90% band; ``per_well_step_metrics`` scores the median against
     observed GWL *per forecast step* (the forecastlib metrics are built to
     report quality at each lead time, which a single 215-step average would
     hide), and ``skill_by_step`` pools that into a lead-time skill curve.

Run (after a training run exists):

    python transfer_eval.py --run-dir logs/gemsdk_tft/dk_transfer/dynamic/version_0
    python transfer_eval.py --run-dir <dir> --wells DK_12 DK_47 --out skill.csv

ZERO-SHOT GER -> HUSUM: pass ``--husum`` with a GER-trained run to evaluate on
the harmonized Husum wells instead (all of them held out; requires the run to
have an explicit ``dynamic_cols_ger`` - runs from before evap_ref was dropped
from the GER source are rejected):

    python transfer_eval.py --run-dir logs/gemsdk_tft/ger_transfer/dynamic/version_0 --husum

ZERO-SHOT is implemented and is the recommended first validation. FEW-SHOT
fine-tuning is available as a building block (``lightning_module.finetune_on_well``)
but is intentionally NOT wired into a one-shot CLI here yet - see
``few_shot_notes()`` for the two things that need a trained checkpoint to settle
(per-well scaler consistency and the seq_len+pred_len data-age requirement).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import forecastlib.utils.metrics as mt
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.utils.tools import load_model_settings
from dataset import (
    HUS_DYNAMIC_CANONICAL,
    _Dataset_GEMS_DK_Forecast,
    _Dataset_GEMS_DK_GER_Forecast,
    _Dataset_GEMS_DK_GER_HUS_Forecast,
    _Dataset_GEMS_GER_Forecast,
    _Dataset_GEMS_GER_HUS_Forecast,
    _GER_KW,
    _HUS_KW,
    Dataset_GEMS,
    random_holdout_wells,
)
from lightning_module import LightningModule_GEMS, predict_per_member

DEFAULT_METRICS = ["mae", "rmse", "r2", "nse", "bias"]


# ---------------------------------------------------------------------------
# Loading + dataset construction
# ---------------------------------------------------------------------------
def load_run(run_dir, device=None):
    """Restore a trained ``LightningModule_GEMS`` from a run directory (the
    folder holding ``checkpoints/`` and the saved settings). ``from_disk``
    repairs ``args.timeenc`` (not saved in the checkpoint - see its docstring)."""
    return LightningModule_GEMS.from_disk(Path(run_dir), device=device)


def resolve_holdout_wells(args):
    """The held-out ts_ids the model never trained on. Prefer the list stored
    on ``args``; otherwise recompute deterministically from the same
    fraction/seed gemsdk_main used."""
    held = getattr(args, "holdout_wells", None)
    if held:
        return sorted(held)
    frac = getattr(args, "holdout_fraction", 0.1) #TODO this is brittle over different versions of torch/numpy
    seed = getattr(args, "holdout_seed", 42)
    return random_holdout_wells(
        "static/static_features_dk.csv",
        fraction=frac, seed=seed,
        root_path=getattr(args, "root_path", "dataset/denmark_data"),
    )


def forecast_class_for(run_dir, device=None):
    """Pick the real-ECMWF-forecast dataset class matching how the run was
    trained, inferred from the saved ``args.data`` class name. So DK runs get
    ``_Dataset_GEMS_DK_Forecast``, GER runs ``_Dataset_GEMS_GER_Forecast`` (its
    train pass uses shift-mode so the per-well scalers fit on the full pre-2013
    range), and combined runs ``_Dataset_GEMS_DK_GER_Forecast``."""
    name = str(load_model_settings(Path(run_dir), device).data)
    has_dk, has_ger = "DK" in name, "GER" in name
    if has_dk and has_ger:
        return _Dataset_GEMS_DK_GER_Forecast
    if has_ger:
        return _Dataset_GEMS_GER_Forecast
    return _Dataset_GEMS_DK_Forecast


def build_forecast_set(run_dir, flag="test", full_series=False, device=None, forecast_cls=None):
    """Rebuild the data side from the checkpoint via ``CustomDataModule`` and
    return the real-ECMWF-forecast dataset for ``flag`` (default "test").

    The real-forecast dataset class is auto-detected from the run's saved
    ``args.data`` (DK / GER / combined) via :func:`forecast_class_for`, unless
    ``forecast_cls`` is given. Passing it as ``dataset_class`` makes ``setup``
    build all three splits accordingly: the train pass fits the per-well scalers
    (the base ``__read_data__`` runs before the forecast windows are laid down),
    and val/test become the ECMWF-forecast sets ``predict_per_member`` needs.
    ``CustomDataModule`` also restores ``args`` and sets ``timeenc`` from
    ``embed`` - the value the model never saves. ``dataset_class=`` is required
    because the saved ``args.data`` is the class *name*, absent from
    forecastlib's ``data_dict``.

    Held-out wells appear only in the **test** split - they're skipped in val
    and contribute no train windows - so use flag="test" for the held-out
    zero-shot evaluation. (A benign "Forecast is intended for evaluation"
    warning fires during the train build.)

    ``full_series=True`` sets ``args.eval_full_series`` so the test split keeps
    every well's WHOLE record instead of the last chronological slice: forecast
    origins then span all years and far more wells survive the seq+pred window
    filter. Deliberately leaky (test overlaps the training period), so use it
    for zero-/few-shot exploration and continuous-series inference, not for
    reporting test skill.

    ``device`` (e.g. "cpu", "cuda:1") overrides the device pickled in the
    checkpoint; pass the same value to ``load_run`` so the model and the data
    agree.
    """
    run_dir = Path(run_dir)
    if forecast_cls is None:
        forecast_cls = forecast_class_for(run_dir, device=device)
    if not full_series:
        # Canonical path: from_disk handles device + dataset_class for us.
        dm = CustomDataModule.from_disk(
            run_dir, device=device, dataset_class=forecast_cls)
    else:
        # from_disk has no hook for the extra eval_full_series flag, so mirror
        # its load_model_settings + load_from_checkpoint path and set the
        # attribute on args before setup() builds the datasets.
        dm_args = load_model_settings(run_dir, device)
        dm_args.data = forecast_cls
        dm_args.eval_full_series = True
        checkpoint_path = next((run_dir / "checkpoints").iterdir())
        dm = CustomDataModule.load_from_checkpoint(
            checkpoint_path, map_location=device, args=dm_args)
    return {"train": dm.train_set, "val": dm.val_set, "test": dm.test_set}[flag]


# ---------------------------------------------------------------------------
# Zero-shot GER -> Husum
# ---------------------------------------------------------------------------
def husum_wells(hus_root="dataset/groundwater/husum", hus_data="dynamic"):
    """All Husum ts_ids that have a dynamic CSV (HUS_<id>)."""
    return sorted(p.stem for p in (Path(hus_root) / hus_data).glob("HUS_*.csv"))


def _check_husum_compat(dm_args, hus_root, ger_root=None):
    """Fail fast on the two silent killers of GER -> Husum transfer.

    1. Dynamic columns: the model's GER feature list must be available in the
       Husum CSVs (DK/ERA5 schema) - otherwise dataset.py would just drop the
       missing column with a warning and the seq_x widths would disagree.
       Catches e.g. evap_ref from checkpoints predating its removal from the
       GER source vocabulary (_GER_KW drop_cols).
    2. Categorical statics: the joint dataset fits LabelEncoders on the
       GER+HUS union. Training fit them on GER alone, so a Husum category
       UNSEEN in GER would shift the integer mapping of every class behind
       it and silently corrupt the static inputs. (With husum_harmonize.py's
       statics this can't happen - the values are verified subsets - but a
       regenerated static file could break it.)

    Returns the validated dynamic-cols list for the Husum source.
    """
    ger_cols = (getattr(dm_args, "dynamic_cols_ger", None)
                or getattr(dm_args, "dynamic_cols", None))
    if not ger_cols:
        raise ValueError(
            "The run has no dynamic_cols_ger / dynamic_cols in its saved args, "
            "so it was trained on ALL GER csv columns (incl. GWL_flag), which "
            "Husum cannot supply. Retrain with an explicit dynamic_cols_ger."
        )
    missing = [c for c in ger_cols if c not in HUS_DYNAMIC_CANONICAL]
    if missing:
        raise ValueError(
            f"Model was trained with dynamic cols {missing} that the Husum "
            f"source cannot supply (available: {sorted(HUS_DYNAMIC_CANONICAL)}). "
            "Retrain the GER model without them (yaml dynamic_cols_ger)."
        )

    if ger_root is None:
        ger_root = getattr(dm_args, "root_path", "dataset/GEMS-GER_data")
    ger_static = pd.read_csv(Path(ger_root) / _GER_KW["static_filename"], index_col=0)
    hus_static = pd.read_csv(Path(hus_root) / _HUS_KW["static_filename"], index_col=0)
    for col in Dataset_GEMS.CATEGORICAL_COLS:
        if col not in ger_static.columns or col not in hus_static.columns:
            continue
        new = set(hus_static[col].astype(str)) - set(ger_static[col].astype(str))
        if new:
            raise ValueError(
                f"Husum static column {col} has categories unseen in GER: "
                f"{sorted(new)}. The joint LabelEncoder would remap the GER "
                "classes and corrupt the model's static inputs."
            )
    return list(ger_cols)


def build_husum_eval_set(run_dir, device=None, full_series=False,
                         hus_root="dataset/groundwater/husum", hus_data="dynamic"):
    """Real-ECMWF-forecast test set for zero-shot evaluation of a GER- or
    combined(DK+GER)-trained run on the Husum wells.

    The Husum source is appended to the run's own training sources
    (auto-detected from the saved ``args.data`` class name) so the
    categorical encoders / static scaler are fit on the same union as during
    training plus Husum - after :func:`_check_husum_compat` this reproduces
    the training encoding exactly, up to the (negligible: 4 wells among
    thousands) shift the extra Husum rows add to the static scaler.

    Every HUS_* well is appended to ``holdout_wells``: the train pass then
    only fits their per-well scalers (on their own history - the honest
    "newly-instrumented well" semantics; ``holdout_history_days`` from the
    saved args applies if the run used it) and the test split carries their
    full series. The run's original holdout wells stay held out, so its own
    numbers from the same dataset remain comparable.

    Mirrors the ``full_series`` construction path of :func:`build_forecast_set`
    (load settings, override args, restore via ``load_from_checkpoint``).
    """
    run_dir = Path(run_dir)
    dm_args = load_model_settings(run_dir, device)

    hus_ids = husum_wells(hus_root, hus_data)
    if not hus_ids:
        raise FileNotFoundError(
            f"No HUS_*.csv under {hus_root}/{hus_data} - run "
            "preprocessing_scripts/husum_harmonize.py first."
        )

    name = str(getattr(dm_args, "data", ""))
    is_combined = "DK" in name and "GER" in name
    if is_combined:
        # combined runs already carry gems_dk_root / gems_ger_root (or their
        # defaults); the GER static path for the compat check comes from there.
        ger_root = getattr(dm_args, "gems_ger_root", "dataset/GEMS-GER_data")
        dm_args.data = _Dataset_GEMS_DK_GER_HUS_Forecast
    else:
        # single-source GER run: its root_path doubles as the GER source root.
        ger_root = getattr(dm_args, "root_path", "dataset/GEMS-GER_data")
        dm_args.gems_ger_root = ger_root
        dm_args.gems_ger_data = getattr(dm_args, "data_path", "dynamic")
        dm_args.data = _Dataset_GEMS_GER_HUS_Forecast

    dm_args.dynamic_cols_hus = _check_husum_compat(dm_args, hus_root, ger_root)
    dm_args.gems_hus_root = str(hus_root)
    dm_args.gems_hus_data = hus_data
    held = set(getattr(dm_args, "holdout_wells", None) or [])
    dm_args.holdout_wells = sorted(held | set(hus_ids))
    if full_series:
        dm_args.eval_full_series = True

    checkpoint_path = next((run_dir / "checkpoints").iterdir())
    dm = CustomDataModule.load_from_checkpoint(
        checkpoint_path, map_location=device, args=dm_args)
    return dm.test_set


# ---------------------------------------------------------------------------
# Aggregation + scoring (pure; unit-tested without a checkpoint)
# ---------------------------------------------------------------------------
def ensemble_to_series(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce a ``predict_per_member`` frame (indexed by ts_id / forecast_origin
    / member / forecast_step, columns pred,true) to an ensemble summary per
    (ts_id, forecast_origin, forecast_step): median prediction, 10/90%
    quantile band, full member min/max envelope, and the (member-invariant)
    observed value. This is both the scoring input and the substrate for a
    continuous expected-GWL plot.

    ``in_envelope`` flags whether the observation falls inside the ensemble's
    full min/max range (1.0/0.0 per forecast point); averaged in the metric
    tables it gives the share of forecasts the ensemble envelope contains."""
    g = df.groupby(level=["ts_id", "forecast_origin", "forecast_step"])
    out = g["pred"].median().to_frame("pred_median")
    out["pred_q10"] = g["pred"].quantile(0.10)
    out["pred_q90"] = g["pred"].quantile(0.90)
    out["pred_min"] = g["pred"].min()
    out["pred_max"] = g["pred"].max()
    out["true"] = g["true"].first()
    out["in_envelope"] = (
        (out["true"] >= out["pred_min"]) & (out["true"] <= out["pred_max"])
    ).astype(float)
    return out


def per_well_step_metrics(series_df: pd.DataFrame, metric_names=DEFAULT_METRICS) -> pd.DataFrame:
    """Per-well, *per-forecast-step* skill.

    The forecastlib metrics reduce over samples (axis 0) and return one value
    per lead time - the quantity that actually matters here, i.e. how fast skill
    decays with horizon; a single average over all 215 steps hides that. For
    each well we pivot the ensemble-median prediction and the observed value
    into (forecast_origin x forecast_step) matrices and apply each metric,
    yielding a value per step. Returns a DataFrame indexed by
    (ts_id, forecast_step) with one column per metric, ``in_envelope`` (the
    share of issuances whose observation lies within the ensemble min/max
    range at that lead) and ``n_origins`` (the number of issuances scored).

    Note: NSE / R^2 normalise by variance across origins, so they need >= 2
    issuances; with a single origin they are undefined (nan/inf). mae / rmse /
    bias are fine with one origin.
    """
    metric_fns = mt.get_metric_dict(metric_names)
    frames = []
    for ts_id, sub in series_df.groupby(level="ts_id"):
        # rows = issuances, cols = lead step; aligned pred/true matrices.
        pred = sub["pred_median"].unstack("forecast_step")
        true = sub["true"].unstack("forecast_step").reindex(columns=pred.columns)
        env = sub["in_envelope"].unstack("forecast_step").reindex(columns=pred.columns)
        steps = pred.columns.to_numpy()
        pred_arr = pred.to_numpy(dtype=float)
        true_arr = true.to_numpy(dtype=float)
        env_arr = env.to_numpy(dtype=float)
        # Drop any incomplete issuance rows so a stray gap can't poison a step.
        valid = ~(np.isnan(pred_arr).any(axis=1) | np.isnan(true_arr).any(axis=1))#TODO print warning in this case
        pred_arr, true_arr, env_arr = pred_arr[valid], true_arr[valid], env_arr[valid]
        if len(pred_arr) == 0:
            continue
        # Each metric reduces over axis 0 (issuances) -> one value per step.
        cols = {name: np.asarray(fn(true_arr, pred_arr)).reshape(-1) for name, fn in metric_fns.items()}
        # Share of issuances within the ensemble min/max envelope at each lead.
        cols["in_envelope"] = np.nanmean(env_arr, axis=0)
        f = pd.DataFrame(cols, index=pd.Index(steps, name="forecast_step"))
        f.insert(0, "ts_id", ts_id)
        f["n_origins"] = len(pred_arr)
        frames.append(f.reset_index().set_index(["ts_id", "forecast_step"]))
    return pd.concat(frames).sort_index() if frames else pd.DataFrame()


def skill_by_step(step_metrics: pd.DataFrame, metric_names=DEFAULT_METRICS) -> pd.DataFrame:
    """Pool the per-well, per-step metrics into a lead-time skill curve: mean of
    each metric (and the ensemble envelope coverage) over wells, indexed by
    forecast_step. This is the headline - forecast quality as a function of
    horizon, across the held-out wells."""
    cols = [m for m in (*metric_names, "in_envelope") if m in step_metrics.columns]
    return step_metrics.groupby(level="forecast_step")[cols].mean()


def per_well_aggregate_metrics(series_df: pd.DataFrame, metric_names=DEFAULT_METRICS) -> pd.DataFrame:
    """Aggregate skill per well over ALL (issuance x lead-step) forecast points
    pooled together: one value per well per metric (plus ``n`` points).

    Complements the per-step curve and, unlike it, stays defined for a well with
    only a single issuance: NSE / R^2 then normalise by the variance of the
    (multi-step) GWL trajectory rather than by across-issuance variance at a
    fixed step, which would be zero. Useful as an overall summary, but note it
    mixes lead times - read it together with ``skill_by_step``."""
    metric_fns = mt.get_metric_dict(metric_names)
    rows = {}
    for ts_id, sub in series_df.groupby(level="ts_id"):
        true = sub["true"].to_numpy(dtype=float)
        pred = sub["pred_median"].to_numpy(dtype=float)
        env = sub["in_envelope"].to_numpy(dtype=float)
        mask = ~(np.isnan(true) | np.isnan(pred))
        true, pred, env = true[mask], pred[mask], env[mask]
        if len(true) == 0:
            continue
        # 1-D pooled arrays -> each metric reduces to a single scalar.
        row = {name: float(np.asarray(fn(true, pred)).reshape(-1)[0]) for name, fn in metric_fns.items()}
        # Share of this well's forecasts inside the ensemble min/max envelope.
        row["in_envelope"] = float(np.nanmean(env))
        row["n"] = int(len(true))
        rows[ts_id] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


# ---------------------------------------------------------------------------
# Zero-shot evaluation
# ---------------------------------------------------------------------------
def zero_shot_eval(model, test_ds, wells=None, metric_names=DEFAULT_METRICS,
                   batch_size=None, num_workers=0):
    """Run the pretrained model on the held-out (or requested) wells with no
    per-well training. Returns ``(per_member_df, series_df, step_metrics_df,
    agg_metrics_df)``: ``step_metrics_df`` is indexed by (ts_id, forecast_step);
    ``agg_metrics_df`` is one pooled row per ts_id."""
    target_wells = list(wells) if wells else resolve_holdout_wells(model.args)
    df = predict_per_member(model, test_ds, batch_size=batch_size,
                            num_workers=num_workers, wells=target_wells)
    series = ensemble_to_series(df)
    step_metrics = per_well_step_metrics(series, metric_names)
    agg_metrics = per_well_aggregate_metrics(series, metric_names)
    return df, series, step_metrics, agg_metrics


def predict_well(model, ts_id, *, dataset=None, run_dir=None, flag="test",
                 full_series=True, batch_size=None, num_workers=0):
    """Ensemble predictions for a single well.

    Pass either a pre-built *dataset* (a :class:`~dataset.Dataset_GEMS_Forecast`
    that was already set up — no data re-read) **or** a *run_dir* to load one
    via :func:`build_forecast_set`.

    The static scaler and label encoders must be fitted on the full set of
    wells (as done during training) to keep normalisation consistent with what
    the model saw. Building the dataset therefore still reads every well's
    static CSV row, but only *ts_id*'s samples are passed through the model
    (via :func:`~lightning_module.predict_per_member`'s ``wells=`` filter).
    When ``dataset`` is supplied that loading work is avoided entirely, making
    repeated single-well queries essentially free.

    Parameters
    ----------
    model : LightningModule_GEMS
        Trained model (on the same dataset family as *dataset*).
    ts_id : str
        Well identifier — must appear in ``dataset.mw_list``.
    dataset : Dataset_GEMS_Forecast, optional
        Pre-built forecast dataset. Pass this to skip dataset construction.
    run_dir : path-like, optional
        Checkpoint directory; used when *dataset* is ``None``.
    flag : str
        Which split to use when building from *run_dir* (default ``"test"``).
    full_series : bool
        When building from *run_dir*: expose the whole well record across all
        years so forecast origins span the full timeline (default ``True``).
        Set ``False`` for strict held-out evaluation.
    batch_size, num_workers : passed to the DataLoader.

    Returns
    -------
    pd.DataFrame
        Output of :func:`~lightning_module.predict_per_member` restricted to
        *ts_id*. Index levels:
        ``(ts_id, forecast_origin, member, forecast_step)``; columns ``pred``
        and ``true`` in metres of GWL.  Compatible with
        :func:`ensemble_to_series`.
    """
    if dataset is None and run_dir is None:
        raise ValueError("Supply either dataset= or run_dir=.")
    if dataset is None:
        dataset = build_forecast_set(run_dir, flag=flag, full_series=full_series)
    return predict_per_member(
        model, dataset, batch_size=batch_size, num_workers=num_workers, wells=[ts_id]
    )


def few_shot_notes() -> str:
    return (
        "Few-shot fine-tuning building block: lightning_module.finetune_on_well\n"
        "(freezes the TFT backbone, adapts only the decoder out_projection).\n"
        "Two things to settle against a real checkpoint before wiring a CLI:\n"
        "  1. Data age: forming one fine-tune window needs seq_len + pred_len\n"
        "     rows of on-site data. With pred_len=215 a well needs ~215 + seq_len\n"
        "     days, so a sensor with exactly 215 days is zero-shot only.\n"
        "  2. Scaler consistency: the per-well StandardScaler used to fine-tune\n"
        "     must be the SAME one used at predict time (test_ds.dynamic_scalers),\n"
        "     not a separately fit copy, or normalised spaces won't match.\n"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _representative_steps(max_step: int) -> list[int]:
    """A readable subset of lead steps (1..max_step) for console display."""
    cand = [1, 7, 14, 30, 60, 90, 120, 150, 180, 215, max_step]
    return sorted({s for s in cand if 1 <= s <= max_step})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path,
                   help="Trained run dir (contains checkpoints/ and settings).")
    p.add_argument("--wells", nargs="*", default=None,
                   help="ts_ids to evaluate (default: the run's holdout wells).")
    p.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None,
                   help="Device for the model and data (e.g. 'cpu', 'cuda', "
                        "'cuda:1'). Overrides the device saved in the checkpoint; "
                        "defaults to the saved one.")
    p.add_argument("--full-series", action="store_true",
                   help="Evaluate over every well's WHOLE record instead of the "
                        "test slice (leaky: overlaps the training period; for "
                        "exploration / continuous-series inference).")
    p.add_argument("--husum", action="store_true",
                   help="Zero-shot GER -> Husum: build the joint GER+HUS "
                        "forecast set with every HUS_* well held out and "
                        "evaluate on the Husum wells (requires a GER-trained "
                        "run with an explicit dynamic_cols_ger).")
    p.add_argument("--husum-root", default="dataset/groundwater/husum",
                   help="Root of the harmonized Husum source (default: "
                        "dataset/groundwater/husum).")
    p.add_argument("--out", type=Path, default=None,
                   help="Optional CSV for the per-(well, forecast_step) metrics.")
    p.add_argument("--curve-out", type=Path, default=None,
                   help="Optional CSV for the pooled skill-vs-lead-time curve.")
    p.add_argument("--agg-out", type=Path, default=None,
                   help="Optional CSV for the per-well aggregated metrics.")
    p.add_argument("--series-out", type=Path, default=None,
                   help="Optional CSV path for the continuous (median+band) series.")
    args = p.parse_args()

    model = load_run(args.run_dir, device=args.device)
    model.eval()
    print(f"[transfer_eval] loaded {args.run_dir} on {model.device}; "
          f"seq_len={model.args.seq_len} pred_len={model.args.pred_len} "
          f"data={model.args.data}")

    if args.husum:
        ds = build_husum_eval_set(args.run_dir, device=args.device,
                                  full_series=args.full_series,
                                  hus_root=args.husum_root)
        target_wells = args.wells or husum_wells(args.husum_root)
        with_windows = [w for w in target_wells if w in ds.mw_list]
        print(f"[transfer_eval] GER -> Husum zero-shot: {len(with_windows)}/"
              f"{len(target_wells)} Husum wells have forecast windows in the test set.")
    else:
        ds = build_forecast_set(args.run_dir, flag="test",
                                full_series=args.full_series, device=args.device)
        target_wells = args.wells
        held = resolve_holdout_wells(ds.args)
        print(f"[transfer_eval] {len(held)} holdout wells; "
              f"{len(ds.mw_list)} wells have forecast windows in the test set.")

    _df, series, step_metrics, agg_metrics = zero_shot_eval(
        model, ds, wells=target_wells, metric_names=args.metrics,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    curve = skill_by_step(step_metrics, args.metrics)
    n_wells = step_metrics.index.get_level_values("ts_id").nunique()

    print(f"\n=== Zero-shot skill vs forecast lead time (mean over {n_wells} held-out wells) ===")
    reps = _representative_steps(int(curve.index.max()))
    with pd.option_context("display.width", 140):
        print(curve.loc[reps].round(4))
    print("(one row per lead step; full per-step x per-well detail via --out)")

    print(f"\n=== Aggregated per-well skill (all issuances x lead steps pooled) ===")
    print("Mean over wells:")
    print(agg_metrics.drop(columns=["n"]).mean().round(4).to_string())
    print(f"(defined even for single-issuance wells; per-well detail via --agg-out)")

    if args.out:
        step_metrics.to_csv(args.out)
        print(f"\nwrote per-(well, step) metrics -> {args.out}")
    if args.curve_out:
        curve.to_csv(args.curve_out)
        print(f"wrote skill-vs-lead curve -> {args.curve_out}")
    if args.agg_out:
        agg_metrics.to_csv(args.agg_out)
        print(f"wrote per-well aggregated metrics -> {args.agg_out}")
    if args.series_out:
        series.to_csv(args.series_out)
        print(f"wrote continuous series -> {args.series_out}")


if __name__ == "__main__":
    main()
