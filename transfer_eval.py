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
import warnings
from pathlib import Path

import forecastlib.utils.metrics as mt
import numpy as np
import pandas as pd
import torch
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.utils.tools import load_model_settings
from tqdm import tqdm

from dataset import (
    DATASET_MODES,
    _DK_KW,
    _GER_KW,
    _HUS_KW,
    HUS_DYNAMIC_CANONICAL,
    Dataset_GEMS,
    _Dataset_GEMS_DK_Forecast,
    _Dataset_GEMS_DK_GER_Forecast,
    _Dataset_GEMS_DK_GER_HUS_Forecast,
    _Dataset_GEMS_GER_Forecast,
    _Dataset_GEMS_GER_HUS_Forecast,
    random_holdout_wells,
    static_scaler_from_args,
)
from lightning_module import LightningModule_GEMS, level_index, predict_per_member

# KGE alongside NSE on purpose: NSE penalises variance and bias through one
# squared term, so a model that damps the amplitude and one that is biased score
# alike. KGE splits the same information into correlation, variance ratio and
# bias ratio, and on these forecasts it reads far less pessimistically at long
# leads (0.33 vs -0.08 at 30 weeks) precisely because the decomposition shows
# the timing is still right while the amplitude has collapsed toward climatology.
# Report both; a KGE-only or NSE-only story is a choice about which failure mode
# to hide.
DEFAULT_METRICS = ["mae", "rmse", "r2", "nse", "kge", "bias"]


# ---------------------------------------------------------------------------
# Loading + dataset construction
# ---------------------------------------------------------------------------
def resolve_device(device=None):
    """Turn ``None`` into a device that actually exists on THIS machine.

    Checkpoints remember the CUDA index they were written on. A run trained
    with ``--gpu 2`` on a 4-GPU host fails to load on a 2-GPU host with
    "Attempting to deserialize object on CUDA device 2 but
    torch.cuda.device_count() is 2" -- every downstream call passes ``device``
    straight through as ``map_location``, so ``None`` means "trust the pickle"
    and the pickle is wrong.

    Resolving to cuda:0 (or CPU) makes the default portable. An explicit
    ``device`` is always honoured, so running two evaluations on separate GPUs
    still works via ``--device cuda:1``.
    """
    if device is not None:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_run(run_dir, device=None):
    """Restore a trained ``LightningModule_GEMS`` from a run directory (the
    folder holding ``checkpoints/`` and the saved settings). ``from_disk``
    repairs ``args.timeenc`` (not saved in the checkpoint - see its docstring)."""
    return LightningModule_GEMS.from_disk(Path(run_dir), device=resolve_device(device))


# Per-source static file + id prefix, for runs that have to have their holdout
# recomputed. Keyed by what appears in the saved `args.data` class name.
_SOURCE_KW = {"HUS": _HUS_KW, "GER": _GER_KW, "DK": _DK_KW}


def resolve_holdout_wells(args):
    """The held-out ts_ids the model never trained on, or None if it held out
    nothing.

    Prefer the list stored on ``args``; otherwise recompute deterministically
    from the same fraction/seed gemsdk_main used.

    Two things this used to get wrong, both hit by hus_local:

    * The static file was hard-coded to the DK one and combined with the run's
      own ``root_path``, so a Husum run went looking for
      ``dataset/groundwater/husum/static/static_features_dk.csv``. The filename
      now follows the run's source.
    * ``holdout_fraction`` of None meant "no location holdout was configured"
      -- hus_local trains on every Husum well -- and the old default of 0.1
      invented a holdout that the run never had. Returning None says so, and
      the callers read it as "score every well", which for such a run is right:
      its test split is by TIME, not by location.
    """
    held = getattr(args, "holdout_wells", None)
    if held:
        return sorted(held)
    frac = getattr(args, "holdout_fraction", None)
    if not frac:
        return None
    seed = getattr(args, "holdout_seed", 42)
    name = str(getattr(args, "data", ""))
    kw = next((v for k, v in _SOURCE_KW.items() if k in name), _DK_KW)
    return random_holdout_wells(
        kw["static_filename"],
        fraction=frac, seed=seed,
        static_id_col=kw.get("static_id_col", "ts_id"),
        id_prefix=kw.get("id_prefix", "DK_"),
        root_path=getattr(args, "root_path", "dataset/denmark_data"),
    )


def forecast_class_for(run_dir, device=None):
    """Pick the real-ECMWF-forecast dataset class matching how the run was
    trained, inferred from the saved ``args.data`` class name. So DK runs get
    ``_Dataset_GEMS_DK_Forecast``, GER runs ``_Dataset_GEMS_GER_Forecast`` (its
    train pass uses shift-mode so the per-well scalers fit on the full pre-2013
    range), and combined runs ``_Dataset_GEMS_DK_GER_Forecast``."""
    name = str(load_model_settings(Path(run_dir), device).data)
    has_dk, has_ger, has_hus = "DK" in name, "GER" in name, "HUS" in name
    if has_dk and has_ger:
        return _Dataset_GEMS_DK_GER_Forecast
    if has_ger:
        return _Dataset_GEMS_GER_Forecast
    if has_hus:
        # A Husum-only run (hus_local) scored on its OWN test set. Without this
        # it fell through to the DK class and would have been built against a
        # source it never saw.
        return DATASET_MODES["hus_forecast"]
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
    agree. (This used to route through ``CustomDataModule.from_disk``, which
    takes no such argument - that call raised TypeError for every non
    full_series build.)
    """
    device = resolve_device(device)
    run_dir = Path(run_dir)
    if forecast_cls is None:
        forecast_cls = forecast_class_for(run_dir, device=device)
    # Mirror what CustomDataModule.from_disk does instead of calling it. Its
    # signature is (model_dir, root_path, data_path, dataset_class) - there is
    # no `device` parameter and no map_location, so it can honour neither a
    # device override nor the extra eval_full_series flag. Doing it here gives
    # one path for both cases and makes --device actually take effect.
    dm_args = load_model_settings(run_dir, device)
    dm_args.data = forecast_cls
    if full_series:
        dm_args.eval_full_series = True
    checkpoint_path = next((run_dir / "checkpoints").iterdir())
    dm = CustomDataModule.load_from_checkpoint(
        checkpoint_path, map_location=device, args=dm_args)
    return {"train": dm.train_set, "val": dm.val_set, "test": dm.test_set}[flag]


# ---------------------------------------------------------------------------
# Dense evaluation: a window at EVERY test row, not only at ECMWF issuances
# ---------------------------------------------------------------------------
def build_dense_set(run_dir, flag="test", device=None, full_series=False):
    """The SHIFT-MODE test set, i.e. one window per valid row.

    The issuance-anchored sets score only the ~monthly origins an ECMWF file
    exists for. That sparse, regularly spaced origin grid is what makes every
    skill-vs-lead curve ripple on a ~4.35-step cycle (PLAN.md Phase 3e): the
    pooled target dates at step j occupy a 7-day window that walks through the
    month and wraps every 30.44/7 steps. A dense grid has no such comb, so this
    is also the control for that explanation.

    Only meaningful for the two cases where no real forecast is needed:

    * a run trained with ``use_forecasts: false`` -- the shift-mode window IS
      its input, nothing is missing;
    * a forecast-trained run, in which case shift mode fills
      evaporation_pred / precipitation_pred with the MEASURED values shifted
      forward, i.e. this is the PERFECT-foresight pass.

    It cannot represent a real ECMWF forecast: outside the issuance dates
    there is no forecast to inject.
    """
    run_dir = Path(run_dir)
    dm_args = load_model_settings(run_dir, device)
    name = str(dm_args.data)
    has_dk, has_ger, has_hus = "DK" in name, "GER" in name, "HUS" in name
    key = ("combined_hus" if (has_dk and has_ger and has_hus) else
           "combined" if (has_dk and has_ger) else
           "ger_hus" if (has_ger and has_hus) else
           "ger" if has_ger else "dk" if has_dk else "hus")
    dm_args.data = DATASET_MODES[key]
    if full_series:
        dm_args.eval_full_series = True
    checkpoint_path = next((run_dir / "checkpoints").iterdir())
    dm = CustomDataModule.load_from_checkpoint(
        checkpoint_path, map_location=resolve_device(device), args=dm_args)
    return {"train": dm.train_set, "val": dm.val_set, "test": dm.test_set}[flag]


def predict_dense(model, dataset, batch_size=None, num_workers=0, wells=None):
    """``predict_per_member`` for a plain :class:`Dataset_GEMS`.

    Same long format -- (ts_id, forecast_origin, member, forecast_step, pred,
    true) -- so everything downstream (``ensemble_to_series``,
    ``per_well_step_metrics``, ``skill_by_step``) applies unchanged. Two
    differences from the forecast case, both structural rather than optional:

    * ``window_starts`` holds plain ``s_begin`` ints, not (s_begin, R, m)
      triples, so the origin is not an ECMWF issuance. It is the date of the
      LAST ENCODER ROW, ``s_begin + seq_len - 1`` -- the same convention the
      issuance-anchored path uses, where R is snapped onto that row.
    * there is exactly one "member" (0). Nothing is injected, so an ensemble
      dimension would be identical copies.
    """
    from torch.utils.data import DataLoader, Subset

    if hasattr(dataset, "_issuance_dates"):
        raise TypeError(
            "predict_dense expects a plain Dataset_GEMS; this is a "
            f"{type(dataset).__name__}. Use predict_per_member for those.")

    selected, well_walk, last = [], [], 0
    keep = set(wells) if wells is not None else None
    if keep is not None:
        unknown = keep - set(dataset.mw_list)
        if unknown:
            warnings.warn(f"predict_dense: dropping {sorted(unknown)} - not in "
                          "dataset.mw_list", stacklevel=2)
            keep -= unknown
    for cut_off, ts_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
        if keep is None or ts_id in keep:
            selected.extend(range(last, cut_off))
            well_walk.append((ts_id, dataset.well_data[ts_id]["window_starts"]))
        last = cut_off
    if not selected:
        raise ValueError(f"No wells selected; requested {sorted(keep or [])[:5]}")

    sub = Subset(dataset, selected) if keep is not None else dataset
    bs = int(batch_size) if batch_size is not None else int(
        getattr(model.args, "batch_size", 256))
    loader = DataLoader(sub, batch_size=bs, shuffle=False, num_workers=num_workers)

    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="dense"):
            moved = [t.to(model.device) if torch.is_tensor(t) else t for t in batch]
            _x, p, t = model.predict_step(moved, 0)
            if p.ndim == 3 and p.shape[-1] == 1:
                p = p.squeeze(-1)
            if t.ndim == 3 and t.shape[-1] == 1:
                t = t.squeeze(-1)
            preds.append(p.cpu())
            trues.append(t.cpu())
    preds, trues = torch.cat(preds), torch.cat(trues)
    n_samples, pred_len = preds.shape

    target_idx = level_index(model)

    ts_ids, origins = [], []
    up, ut = preds.clone(), trues.clone()
    pos = 0
    for ts_id, starts in well_walk:
        n = len(starts)
        sc = dataset.dynamic_scalers.get(ts_id)
        if sc is not None:
            mean, scale = float(sc.mean_[target_idx]), float(sc.scale_[target_idx])
            up[pos:pos + n] = preds[pos:pos + n] * scale + mean
            ut[pos:pos + n] = trues[pos:pos + n] * scale + mean
        idx = dataset.well_data[ts_id]["data_x_raw"].index
        for s_begin in starts:
            ts_ids.append(ts_id)
            origins.append(idx[int(s_begin) + dataset.seq_len - 1])
        pos += n

    sample_long = np.repeat(np.arange(n_samples), pred_len)
    return pd.DataFrame({
        "ts_id": np.asarray(ts_ids)[sample_long],
        "forecast_origin": np.asarray(origins, dtype="datetime64[ns]")[sample_long],
        "member": 0,
        "forecast_step": np.tile(np.arange(1, pred_len + 1), n_samples),
        "pred": up.numpy().ravel(),
        "true": ut.numpy().ravel(),
    }).set_index(["ts_id", "forecast_origin", "member", "forecast_step"])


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
    # The reference source is whatever the run TRAINED on, not GER by
    # assumption: a DK-only run stores dynamic_cols_dk, and looking only for
    # dynamic_cols_ger made it fail with "the run has no dynamic_cols_ger",
    # which points at the wrong thing entirely.
    ger_cols = (getattr(dm_args, "dynamic_cols_ger", None)
                or getattr(dm_args, "dynamic_cols_dk", None)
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
    # Which static file to read follows the source root, so a DK reference is
    # read with the DK filename rather than the GER one.
    ref_kw = _DK_KW if "denmark" in str(ger_root) else _GER_KW
    ger_static = pd.read_csv(Path(ger_root) / ref_kw["static_filename"], index_col=0)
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
                         hus_root="dataset/groundwater/husum", hus_data="dynamic",
                         dense=False):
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
    device = resolve_device(device)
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
    if "HUS" in name and not is_combined and "DK" not in name and "GER" not in name:
        # hus_local: the run already trained on Husum, so its OWN test set is
        # the Husum eval set -- there is no second source to pool in, no
        # encoder union to reproduce and nothing to hold out (its split is by
        # time, not by location). Falling through to the else-branch pointed
        # gems_ger_root at the Husum directory and built _Dataset_GEMS_GER_HUS,
        # i.e. the same wells loaded twice under two prefixes; before that it
        # died in _check_husum_compat looking for a dynamic_cols_ger that a
        # Husum run has no reason to carry.
        return (build_dense_set(run_dir, device=device, full_series=full_series)
                if dense else
                build_forecast_set(run_dir, full_series=full_series, device=device,
                                   forecast_cls=forecast_class_for(run_dir, device)))
    if "DK" in name and not is_combined:
        # DK-only run. The else-branch below assumes any non-combined run is a
        # GER one and would point gems_ger_root at the Danish directory. Husum
        # was harmonized ONTO the DK/ERA5 schema, so this is the closest of the
        # three pairings, not a stretch -- it simply had no class until now.
        ger_root = getattr(dm_args, "gems_dk_root", None) or getattr(
            dm_args, "root_path", "dataset/denmark_data")
        dm_args.gems_dk_root = ger_root
        dm_args.gems_dk_data = getattr(dm_args, "data_path", "dynamic")
        dm_args.data = (DATASET_MODES["dk_hus"] if dense
                        else DATASET_MODES["dk_hus_forecast"])
    elif is_combined:
        # combined runs already carry gems_dk_root / gems_ger_root (or their
        # defaults); the GER static path for the compat check comes from there.
        ger_root = getattr(dm_args, "gems_ger_root", "dataset/GEMS-GER_data")
        dm_args.data = (DATASET_MODES["combined_hus"] if dense
                        else _Dataset_GEMS_DK_GER_HUS_Forecast)
    else:
        # single-source GER run: its root_path doubles as the GER source root.
        ger_root = getattr(dm_args, "root_path", "dataset/GEMS-GER_data")
        dm_args.gems_ger_root = ger_root
        dm_args.gems_ger_data = getattr(dm_args, "data_path", "dynamic")
        dm_args.data = (DATASET_MODES["ger_hus"] if dense
                        else _Dataset_GEMS_GER_HUS_Forecast)

    dm_args.dynamic_cols_hus = _check_husum_compat(dm_args, hus_root, ger_root)
    dm_args.gems_hus_root = str(hus_root)
    dm_args.gems_hus_data = hus_data
    held = set(getattr(dm_args, "holdout_wells", None) or [])
    dm_args.holdout_wells = sorted(held | set(hus_ids))
    # The encoders need no restriction here (_check_husum_compat guarantees
    # Husum's classes are a subset), but the static scaler used to be refit
    # with the Husum wells pooled in.
    _reuse_training_statics(dm_args, "HUS_")
    if full_series:
        dm_args.eval_full_series = True

    checkpoint_path = next((run_dir / "checkpoints").iterdir())
    dm = CustomDataModule.load_from_checkpoint(
        checkpoint_path, map_location=device, args=dm_args)
    return dm.test_set


# ---------------------------------------------------------------------------
# GER -> DK: the Danish test set for the 3-way GER / GER+DK / DK comparison
# ---------------------------------------------------------------------------
def dk_wells(dk_root="dataset/denmark_data", dk_data="dynamic"):
    """All DK ts_ids that have a dynamic CSV (DK_<id>)."""
    return sorted(p.stem for p in (Path(dk_root) / dk_data).glob("DK_*.csv"))


def _dk_static_by_ts_id(dk_root):
    """DK static table re-indexed by prefixed ts_id, so it joins against the
    DK_<id> names the datasets and holdout lists use."""
    df = pd.read_csv(Path(dk_root) / _DK_KW["static_filename"], index_col=0)
    ids = df[_DK_KW["static_id_col"]].astype(str).radd(_DK_KW["id_prefix"])
    return df.set_index(ids)


def dk_clc_compatible(dk_root="dataset/denmark_data",
                      ger_root="dataset/GEMS-GER_data", ref_kw=None):
    """DK ts_ids whose categorical statics only use values GER also has.

    Denmark's CORINE land cover carries classes that never occur around the
    German wells (27/30/36/37/39/44/9 - coastal, wetland and water types). A
    GER-trained model's LabelEncoders were fit on GER alone; pooling those wells
    into its eval set would mint new integers and shift the mapping of every
    class behind them, silently corrupting the static inputs of a model that
    cannot be retrained. This is the same failure `_check_husum_compat` raises
    on - Husum only escapes it because husum_harmonize.py enforces subsets.

    Restricting is far cheaper than dropping the columns: ~96% of DK wells are
    unaffected, and of the wells `sample_holdout` picks (the actual eval
    targets) only 2 of 47 are lost. Dropping CLC instead would force a retrain
    of all three arms.
    """
    # `ref_kw` names the static FILE of the reference source. It defaults to
    # GER because that is the transfer this was written for, but the same
    # question is asked of a Husum-trained model -- and there the answer is far
    # harsher: 11 wells span 4-5 CLC classes, so only 842/2067 DK wells (and
    # 13/30 of the eval targets) are encodable at all.
    ger = pd.read_csv(Path(ger_root) / (ref_kw or _GER_KW)["static_filename"],
                      index_col=0)
    dk = _dk_static_by_ts_id(dk_root)
    ok = pd.Series(True, index=dk.index)
    for col in Dataset_GEMS.CATEGORICAL_COLS:
        if col in dk.columns and col in ger.columns:
            ok &= dk[col].astype(str).isin(set(ger[col].astype(str)))
    return sorted(dk.index[ok])


def dk_eval_targets(dm_args, dk_root="dataset/denmark_data", dk_data="dynamic",
                    ger_root="dataset/GEMS-GER_data"):
    """The DK wells all three arms must be scored on.

    ``sample_holdout`` draws the SAME Danish wells in ``dk`` and ``combined``
    mode (same static file, fraction and seed), so the GER+DK and DK-only runs
    already hold these out by construction and the GER-only run has never seen
    any of them. Intersecting with :func:`dk_clc_compatible` keeps the three
    arms on one identical, encoder-safe well set.
    """
    frac = getattr(dm_args, "holdout_fraction", 0.1) or 0.1
    seed = getattr(dm_args, "holdout_seed", 42)
    sampled = random_holdout_wells(
        _DK_KW["static_filename"], fraction=frac, seed=seed,
        static_id_col=_DK_KW["static_id_col"], id_prefix=_DK_KW["id_prefix"],
        root_path=dk_root, data_path=dk_data,
    )
    return sorted(set(sampled) & set(dk_clc_compatible(dk_root, ger_root)))


def _check_dk_compat(dm_args):
    """Dynamic-column half of the GER -> DK compatibility check.

    The categorical half is handled by restricting the source to
    :func:`dk_clc_compatible` rather than by raising, because unlike Husum the
    Danish statics genuinely do carry unseen classes and failing would make the
    comparison impossible rather than safe.

    ``HUS_DYNAMIC_CANONICAL`` is exactly the DK vocabulary (Husum was
    harmonized into the DK/ERA5 schema), so it is the right set to check
    against here despite the name.
    """
    ger_cols = (getattr(dm_args, "dynamic_cols_ger", None)
                or getattr(dm_args, "dynamic_cols", None))
    if not ger_cols:
        raise ValueError(
            "The run has no dynamic_cols_ger / dynamic_cols in its saved args, "
            "so it was trained on ALL GER csv columns (incl. GWL_flag), which "
            "the DK source cannot supply. Retrain with an explicit "
            "dynamic_cols_ger."
        )
    missing = [c for c in ger_cols if c not in HUS_DYNAMIC_CANONICAL]
    if missing:
        raise ValueError(
            f"Model was trained with dynamic cols {missing} that the DK source "
            f"cannot supply (available: {sorted(HUS_DYNAMIC_CANONICAL)}). "
            "Retrain the GER model without them (yaml dynamic_cols_ger)."
        )
    return list(ger_cols)


def _reuse_training_statics(dm_args, foreign_prefix):
    """Give the pooled foreign wells the static encoding the run trained with.

    Two things went wrong when a foreign source was pooled into an eval set:

    * Excluding the CLC-incompatible wells from ``wells`` only kept them from
      being SCORED: the LabelEncoders are fit on every row of every static
      table, so the full Danish table still minted Denmark-only CORINE
      classes. For the 45 scored DK wells of ger_transfer that recoded 8 of
      495 categorical inputs (3 wells, each off by one class index).
    * The static scaler was refit on the pooled well set, which moved every
      static column: all 45 wells had an input off by > 0.1 std.

    Restricting the foreign table's rows to the listed wells (a no-op when
    ``wells`` is unset) leaves the encoders exactly as trained, and the run's
    own static scaler replaces the refit.
    """
    dm_args.restrict_statics_to_wells = [foreign_prefix]
    dm_args.static_scaler = static_scaler_from_args(dm_args)


def build_dk_eval_set(run_dir, device=None, full_series=False,
                      dk_root="dataset/denmark_data", dk_data="dynamic",
                      dense=False):
    """Danish forecast test set for zero-shot GER -> DK, or the run's own set.

    Two paths, chosen from the run's saved ``args.data``:

    * **GER-only run** - genuinely cross-source. The DK source is appended, the
      joint class becomes ``_Dataset_GEMS_DK_GER_Forecast``, and every DK well
      is added to ``holdout_wells`` so the train pass only fits their per-well
      scalers (the honest newly-instrumented-sensor semantics, exactly as in
      :func:`build_husum_eval_set`). The well list is pinned to all GER wells
      plus the CLC-compatible DK wells: ``args.wells`` is a global filter, so
      passing the union is how a per-source restriction is expressed.

    * **A run that already trained on DK** (``combined`` or ``dk`` mode) -
      nothing to rebuild, and rebuilding would be wrong: its encoders and static
      scaler were fit on a particular source union during training, and a
      reconstructed set would refit them on a different one. Its own forecast
      test set already holds out the sampled DK wells, so this falls through to
      :func:`build_forecast_set`.

    Score the result on :func:`dk_eval_targets` in both cases - that is what
    puts the three arms on identical wells, windows and issuance origins.
    """
    device = resolve_device(device)
    run_dir = Path(run_dir)
    dm_args = load_model_settings(run_dir, device)
    name = str(getattr(dm_args, "data", ""))

    if "DK" in name:
        print(f"[transfer_eval] {name} already includes the DK source; using "
              "the run's own "
              f"{'dense (every row)' if dense else 'forecast'} test set "
              "(its sampled DK wells are already held out).")
        # This branch delegates, so it has to honour `dense` too -- otherwise a
        # DK-trained run (dk_local, combined_weekly) silently comes back as a
        # *_Forecast set and predict_dense rejects it. The GER-trained branch
        # below picks the class itself and was already covered.
        if dense:
            return build_dense_set(run_dir, flag="test",
                                   full_series=full_series, device=device)
        return build_forecast_set(run_dir, flag="test",
                                  full_series=full_series, device=device)

    if "HUS" in name and "GER" not in name:
        # Husum -> DK. Schema-wise the cheapest of the three transfers: _DK_KW
        # and _HUS_KW carry the IDENTICAL rename map, so the run's
        # dynamic_cols_hus are already the DK canonical names and the joint
        # dk_hus class (built for the reverse direction) serves unchanged.
        #
        # Statically it is the most expensive. The encoders were fit on 11
        # wells, and Denmark's CORINE classes mostly are not among them, so the
        # same subset rule that protects GER -> DK here removes most of the
        # country. What survives is reported, not silently scored.
        hus_root = getattr(dm_args, "root_path", "dataset/groundwater/husum")
        hus_cols = getattr(dm_args, "dynamic_cols_hus", None) or getattr(
            dm_args, "dynamic_cols", None)
        dm_args.gems_hus_root = hus_root
        dm_args.gems_hus_data = getattr(dm_args, "data_path", "dynamic")
        dm_args.dynamic_cols_hus = hus_cols
        dm_args.dynamic_cols_dk = hus_cols
        dm_args.gems_dk_root = str(dk_root)
        dm_args.gems_dk_data = dk_data
        dm_args.data = (DATASET_MODES["dk_hus"] if dense
                        else DATASET_MODES["dk_hus_forecast"])

        compatible = dk_clc_compatible(dk_root, hus_root, ref_kw=_HUS_KW)
        all_dk = dk_wells(dk_root, dk_data)
        compatible = [w for w in compatible if w in set(all_dk)]
        print(f"[transfer_eval] HUS -> DK: {len(all_dk) - len(compatible)}/"
              f"{len(all_dk)} DK wells excluded for categorical statics unseen "
              f"in Husum's 11 wells; see dk_clc_compatible().")
        dm_args.wells = husum_wells(hus_root, dm_args.gems_hus_data) + compatible
        held = set(getattr(dm_args, "holdout_wells", None) or [])
        dm_args.holdout_wells = sorted(held | set(compatible))
        _reuse_training_statics(dm_args, "DK_")
        if full_series:
            dm_args.eval_full_series = True
        checkpoint_path = next((run_dir / "checkpoints").iterdir())
        return CustomDataModule.load_from_checkpoint(
            checkpoint_path, map_location=device, args=dm_args).test_set

    if "GER" not in name:
        raise ValueError(
            f"--dk expects a GER-, HUS- or DK-trained run, got data={name!r}."
        )

    ger_root = getattr(dm_args, "root_path", "dataset/GEMS-GER_data")
    dm_args.dynamic_cols_dk = _check_dk_compat(dm_args)
    dm_args.gems_ger_root = ger_root
    dm_args.gems_ger_data = getattr(dm_args, "data_path", "dynamic")
    dm_args.gems_dk_root = str(dk_root)
    dm_args.gems_dk_data = dk_data
    dm_args.data = (DATASET_MODES["combined"] if dense
                    else _Dataset_GEMS_DK_GER_Forecast)

    compatible = dk_clc_compatible(dk_root, ger_root)
    all_dk = dk_wells(dk_root, dk_data)
    dropped = sorted(set(all_dk) - set(compatible))
    if dropped:
        print(f"[transfer_eval] GER -> DK: {len(dropped)}/{len(all_dk)} DK wells "
              f"excluded for categorical statics unseen in GER (e.g. "
              f"{dropped[:3]}); see dk_clc_compatible().")

    ger_ids = sorted(
        p.stem for p in (Path(ger_root) / dm_args.gems_ger_data).glob("MW_*.csv")
    )
    # args.wells is applied to every source, so the union IS the per-source
    # restriction: all of GER (encoders must match training) + the safe DK wells.
    dm_args.wells = ger_ids + [w for w in compatible if w in set(all_dk)]

    held = set(getattr(dm_args, "holdout_wells", None) or [])
    dm_args.holdout_wells = sorted(held | (set(dm_args.wells) & set(all_dk)))
    _reuse_training_statics(dm_args, "DK_")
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
    # A ladder, not just the 80% band: one nominal level gives a reliability
    # POINT, several give the curve Phase 4 wants. Cheap - four more columns on
    # a frame that already exists - but only present in series files written
    # after 2026-09-01, so poster/uncertainty.py degrades to whatever it finds.
    for q in (0.05, 0.10, 0.25, 0.75, 0.90, 0.95):
        out[f"pred_q{int(q * 100):02d}"] = g["pred"].quantile(q)
    out["pred_mean"] = g["pred"].mean()
    out["pred_min"] = g["pred"].min()
    out["pred_max"] = g["pred"].max()
    out["true"] = g["true"].first()
    # Model quantiles (pinball head), carried through only where they are
    # unambiguous. Under perfect foresight the members are deduplicated, so
    # there is exactly one sample per (well, origin, step) and the groupby is
    # an identity -- that is the case this is for, and it is the only interval
    # that survives perfect_view() at all.
    #
    # With a real ensemble there are 51 different quantile sets, and averaging
    # them is NOT the quantile of the mixture: it silently drops the
    # between-member spread, i.e. exactly the weather uncertainty the ensemble
    # exists to express. Combining the two properly means pooling the member
    # mixture, not averaging its quantiles, so this does not pretend to.
    q_cols = [c for c in df.columns if c.startswith("model_q")]
    if q_cols:
        n_members = df.index.get_level_values("member").nunique()
        if n_members > 1:
            warnings.warn(
                f"model_q* present with {n_members} distinct members: the mean "
                "over members is not the mixture quantile and understates the "
                "spread. Emit them from a perfect-foresight pass instead.",
                stacklevel=2)
        for c in q_cols:
            out[c] = g[c].mean()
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
        # Raw sums so skill_by_step can POOL across wells instead of averaging
        # per-well ratios. NSE is a ratio, and its denominator is a per-well
        # quantity, so a plain mean is dominated by whichever well has the
        # smallest observation variance. Carrying the sums costs two columns
        # and makes the honest aggregate available.
        cols["sse"] = np.sum((true_arr - pred_arr) ** 2, axis=0)
        cols["sst"] = np.sum((true_arr - true_arr.mean(axis=0)) ** 2, axis=0)
        f = pd.DataFrame(cols, index=pd.Index(steps, name="forecast_step"))
        f.insert(0, "ts_id", ts_id)
        f["n_origins"] = len(pred_arr)
        frames.append(f.reset_index().set_index(["ts_id", "forecast_step"]))
    return pd.concat(frames).sort_index() if frames else pd.DataFrame()


def per_member_step_metrics(member_df: pd.DataFrame,
                            metric_names=DEFAULT_METRICS) -> pd.DataFrame:
    """Skill of EACH ensemble member on its own, indexed (ts_id, member,
    forecast_step).

    ``per_well_step_metrics`` scores the ensemble *summary* (its median). This
    scores the 51 ECMWF members separately, which answers a different question:
    what would you have got from ONE weather forecast rather than from the
    ensemble? The spread across members at a given lead is the honest picture of
    how much the weather forecast, not the groundwater model, drives the error.

    Cheap to keep: 4 Husum wells x 51 members x 30 steps = 6,120 rows (~0.4 MB).
    It scales with wells, so do not hand it a 321-well holdout set unthinkingly.
    """
    metric_fns = mt.get_metric_dict(metric_names)
    frames = []
    for (ts_id, member), sub in member_df.groupby(level=["ts_id", "member"]):
        pred = sub["pred"].unstack("forecast_step")
        true = sub["true"].unstack("forecast_step").reindex(columns=pred.columns)
        steps = pred.columns.to_numpy()
        pred_arr = pred.to_numpy(dtype=float)
        true_arr = true.to_numpy(dtype=float)
        valid = ~(np.isnan(pred_arr).any(axis=1) | np.isnan(true_arr).any(axis=1))
        pred_arr, true_arr = pred_arr[valid], true_arr[valid]
        if len(pred_arr) == 0:
            continue
        cols = {n: np.asarray(fn(true_arr, pred_arr)).reshape(-1)
                for n, fn in metric_fns.items()}
        f = pd.DataFrame(cols, index=pd.Index(steps, name="forecast_step"))
        f.insert(0, "ts_id", ts_id)
        f.insert(1, "member", member)
        f["n_origins"] = len(pred_arr)
        frames.append(f.reset_index().set_index(["ts_id", "member", "forecast_step"]))
    return pd.concat(frames).sort_index() if frames else pd.DataFrame()


def member_variants(member_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The competing answers to "which weather forecast do you actually use?".

    Each value is shaped like :func:`ensemble_to_series` output (columns
    ``pred_median`` / ``true`` / ``in_envelope``) so
    :func:`per_well_step_metrics` scores them unchanged and every variant lands
    on identical windows and origins:

    ``ens_median``  the ensemble median - what the pipeline reports today.
    ``ens_mean``    the ensemble mean. Differs from the median under skew, and
                    MSE-trained models are mean predictors, so this is arguably
                    the fairer summary for them.
    ``member_best`` per (well, origin, step) the member closest to the
                    observation. An ORACLE: it needs the answer to pick, so it
                    is a ceiling on what perfect member selection could buy,
                    never an achievable score. Report it as such.
    ``member_worst``the same with the furthest member - the other end of the
                    envelope, useful to show how wide the weather uncertainty
                    really is.

    The "typical single member" is deliberately NOT here: averaging member
    predictions is just ``ens_mean``, whereas averaging member *metrics* is the
    quantity you want, and that comes from
    ``per_member_step_metrics(...).groupby(level=["ts_id","forecast_step"]).mean()``.
    """
    g = member_df.groupby(level=["ts_id", "forecast_origin", "forecast_step"])
    true = g["true"].first()
    lo, hi = g["pred"].min(), g["pred"].max()
    in_env = ((true >= lo) & (true <= hi)).astype(float)

    err = (member_df["pred"] - member_df["true"]).abs()
    keyed = err.groupby(level=["ts_id", "forecast_origin", "forecast_step"])
    best = member_df.loc[keyed.idxmin(), "pred"].droplevel("member")
    worst = member_df.loc[keyed.idxmax(), "pred"].droplevel("member")

    def frame(pred):
        return pd.DataFrame({"pred_median": pred, "true": true, "in_envelope": in_env})

    return {
        "ens_median": frame(g["pred"].median()),
        "ens_mean": frame(g["pred"].mean()),
        "member_best": frame(best),
        "member_worst": frame(worst),
    }


def skill_by_step(step_metrics: pd.DataFrame, metric_names=DEFAULT_METRICS) -> pd.DataFrame:
    """Pool the per-well, per-step metrics into a lead-time skill curve, indexed
    by forecast_step. This is the headline - forecast quality as a function of
    horizon, across the held-out wells.

    Two aggregations, and the difference between them matters:

    * ``<metric>`` - the plain MEAN over wells, kept as the historical default
      so older curve files stay comparable.
    * ``nse_pooled`` / ``rmse_pooled`` - computed from the summed SSE/SST over
      all wells, i.e. one ratio from pooled sums rather than a mean of per-well
      ratios.

    Prefer the pooled figures for NSE and RMSE. NSE's denominator is a per-well
    observation variance, so a mean of per-well NSEs lets the well with the
    flattest record dominate: on the 4 Husum wells at lead 30 the mean reads
    0.274 while the pooled value is 0.214 and the median 0.401 - a spread wide
    enough to change what a poster claims. RMSE has the same problem in
    miniature (a mean of RMSEs is not the RMSE of the pool).

    The pooled columns appear only when ``per_well_step_metrics`` supplied the
    ``sse``/``sst`` sums, so curve files written before they existed still load.
    """
    cols = [m for m in (*metric_names, "in_envelope") if m in step_metrics.columns]
    out = step_metrics.groupby(level="forecast_step")[cols].mean()
    if {"sse", "sst", "n_origins"}.issubset(step_metrics.columns):
        g = step_metrics.groupby(level="forecast_step")
        sse, sst, n = g["sse"].sum(), g["sst"].sum(), g["n_origins"].sum()
        out["nse_pooled"] = 1 - sse / sst
        out["rmse_pooled"] = np.sqrt(sse / n)
    return out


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
        row["n"] = len(true)
        rows[ts_id] = row
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


# ---------------------------------------------------------------------------
# Zero-shot evaluation
# ---------------------------------------------------------------------------
def zero_shot_eval(model, test_ds, wells=None, metric_names=DEFAULT_METRICS,
                   batch_size=None, num_workers=0, model_quantiles=False):
    """Run the pretrained model on the held-out (or requested) wells with no
    per-well training. Returns ``(per_member_df, series_df, step_metrics_df,
    agg_metrics_df)``: ``step_metrics_df`` is indexed by (ts_id, forecast_step);
    ``agg_metrics_df`` is one pooled row per ts_id."""
    target_wells = list(wells) if wells else resolve_holdout_wells(model.args)
    df = predict_per_member(model, test_ds, batch_size=batch_size,
                            num_workers=num_workers, wells=target_wells,
                            model_quantiles=model_quantiles)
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
    p.add_argument("--dk", action="store_true",
                   help="Evaluate on the Danish holdout wells, for the 3-way "
                        "GER / GER+DK / DK comparison. A GER-trained run is "
                        "scored zero-shot (the DK source is appended, every DK "
                        "well held out, wells with statics unseen in GER "
                        "excluded); a run that already trained on DK uses its "
                        "own test set. Target wells default to the ones "
                        "sample_holdout draws, which are identical across dk "
                        "and combined mode.")
    p.add_argument("--dk-root", default="dataset/denmark_data",
                   help="Root of the DK source (default: dataset/denmark_data).")
    p.add_argument("--dense", action="store_true",
                   help="Score EVERY window in the test split, not only the "
                        "~monthly ECMWF issuances: one origin per row. Only "
                        "meaningful without a real forecast -- for a "
                        "use_forecasts:false run it is simply its own input, "
                        "for a forecast-trained run shift mode supplies the "
                        "measured weather, i.e. the PERFECT-foresight pass. "
                        "Its purpose is the control for the ~4.35-step ripple "
                        "(PLAN.md Phase 3e): a dense origin grid has no "
                        "monthly comb to alias against, so a curve that is "
                        "still wavy here would refute that explanation. "
                        "Combines with --husum / --dk / --ger for the target "
                        "source; the target's own holdout logic is unchanged.")
    p.add_argument("--ger", action="store_true",
                   help="Evaluate on the run's held-out GERMAN wells (MW_*), "
                        "the in-domain counterpart to --husum / --dk. Requires "
                        "a run whose data includes the GER source. This is what "
                        "the no-flag default already does for a GER-only run, "
                        "but naming it buys two things: the run is CHECKED for a "
                        "GER source instead of silently scoring whatever it "
                        "trained on, and on a combined run the target list is "
                        "narrowed to the GER wells -- the no-flag default there "
                        "pools the 321 GER and 47 DK holdouts into one "
                        "unlabelled number.")
    p.add_argument("--perfect", action="store_true",
                   help="Score the PERFECT-FORESIGHT twin instead of the real "
                        "ECMWF ensemble: same wells, same issuance-anchored "
                        "windows, but the forecast columns keep their measured "
                        "values (Dataset_GEMS_Forecast.perfect_view()). This is "
                        "the skill ceiling, and the only TFT number that may be "
                        "compared against the pastas perfectfc baselines -- the "
                        "default output is a REAL-forecast score and comparing "
                        "the two measures weather-forecast error, not models.")
    p.add_argument("--model-quantiles", action="store_true",
                   help="Also emit the model's OWN predictive interval "
                        "(model_q10/q50/q90) from a pinball head, alongside the "
                        "ensemble quantiles. Independent of the weather "
                        "ensemble, and the only interval that survives "
                        "--perfect, where members are deduplicated and the "
                        "ensemble spread is zero. Silently ignored for point "
                        "models.")
    p.add_argument("--members-out", type=Path, default=None,
                   help="Optional CSV of per-(well, member, step) skill: how "
                        "good ONE ECMWF member is, rather than the ensemble.")
    p.add_argument("--variants-out", type=Path, default=None,
                   help="Optional CSV comparing ens_median / ens_mean / "
                        "member_best (oracle) / member_worst on identical "
                        "windows, indexed (variant, ts_id, forecast_step).")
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

    picked = [f"--{n}" for n in ("husum", "dk", "ger") if getattr(args, n)]
    if len(picked) > 1:
        p.error(f"{', '.join(picked)} are mutually exclusive: pick one target "
                "source.")

    if args.husum:
        ds = build_husum_eval_set(args.run_dir, device=args.device,
                                  full_series=args.full_series,
                                  hus_root=args.husum_root, dense=args.dense)
        target_wells = args.wells or husum_wells(args.husum_root)
        with_windows = [w for w in target_wells if w in ds.mw_list]
        print(f"[transfer_eval] GER -> Husum zero-shot: {len(with_windows)}/"
              f"{len(target_wells)} Husum wells have forecast windows in the test set.")
    elif args.dk:
        ds = build_dk_eval_set(args.run_dir, device=args.device,
                               full_series=args.full_series, dk_root=args.dk_root,
                               dense=args.dense)
        target_wells = args.wells or dk_eval_targets(ds.args, dk_root=args.dk_root)
        with_windows = [w for w in target_wells if w in ds.mw_list]
        print(f"[transfer_eval] DK evaluation: {len(with_windows)}/"
              f"{len(target_wells)} target DK wells have forecast windows in the "
              f"test set. Score every arm on this same list.")
    elif args.ger:
        if "GER" not in str(model.args.data):
            p.error(f"--ger needs a run whose data includes the GER source, but "
                    f"{args.run_dir} trained on {model.args.data}. Use --dk or "
                    "--husum, or drop the flag to score its own test set.")
        ds = (build_dense_set(args.run_dir, flag="test",
                              full_series=args.full_series, device=args.device)
              if args.dense else
              build_forecast_set(args.run_dir, flag="test",
                                 full_series=args.full_series, device=args.device))
        held = resolve_holdout_wells(ds.args) or []
        # Narrow to MW_* explicitly. On a combined run `held` also carries the 47
        # DK holdouts, and pooling them into a "GER" number would misreport a
        # cross-source average as in-domain skill.
        target_wells = args.wells or [w for w in held if w.startswith("MW_")]
        with_windows = [w for w in target_wells if w in ds.mw_list]
        skipped = len(held) - len(target_wells) if not args.wells else 0
        print(f"[transfer_eval] GER in-domain: {len(with_windows)}/"
              f"{len(target_wells)} held-out GER wells have forecast windows in "
              f"the test set"
              + (f" ({skipped} non-GER holdouts excluded)." if skipped else "."))
    else:
        ds = (build_dense_set(args.run_dir, flag="test",
                              full_series=args.full_series, device=args.device)
              if args.dense else
              build_forecast_set(args.run_dir, flag="test",
                                 full_series=args.full_series, device=args.device))
        target_wells = args.wells
        held = resolve_holdout_wells(ds.args) or []
        print(f"[transfer_eval] {len(held)} holdout wells; "
              f"{len(ds.mw_list)} wells have forecast windows in the test set.")

    if args.perfect:
        if not hasattr(ds, "perfect_view"):
            p.error(f"--perfect needs a Dataset_GEMS_Forecast, got {type(ds).__name__}")
        ds = ds.perfect_view()
        print("[transfer_eval] PERFECT-FORESIGHT view: same windows and origins, "
              "measured weather instead of ECMWF members (members deduplicated).")

    if args.dense:
        # Same wells, same splits -- only the ORIGIN GRID changes, from the
        # ~monthly issuances to every row. Built from the run itself rather
        # than from `ds`, because the issuance anchoring is baked into the
        # forecast set's window_starts and cannot be widened after the fact.
        if getattr(model.args, "use_forecasts", True) and not args.perfect:
            print("[transfer_eval] NOTE: --dense on a forecast-trained run is "
                  "the PERFECT-foresight pass (shift mode fills the forecast "
                  "columns with measured values). There is no real ECMWF "
                  "forecast outside the issuance dates.")
        # `ds` was ALREADY built dense by the target branch above -- rebuilding
        # here would throw the target away and silently score the run on its
        # own source instead of on Husum / DK.
        _df = predict_dense(model, ds, batch_size=args.batch_size,
                            num_workers=args.num_workers, wells=target_wells)
        series = ensemble_to_series(_df)
        step_metrics = per_well_step_metrics(series, args.metrics)
        agg_metrics = per_well_aggregate_metrics(series, args.metrics)
        n_org = series.index.get_level_values("forecast_origin").nunique()
        print(f"[transfer_eval] DENSE: {n_org} origins (one per test row) "
              f"instead of the ~monthly issuances.")
    else:
        _df, series, step_metrics, agg_metrics = zero_shot_eval(
            model, ds, wells=target_wells, metric_names=args.metrics,
            batch_size=args.batch_size, num_workers=args.num_workers,
            model_quantiles=args.model_quantiles and getattr(model, "quantiles", None) is not None,
        )
    curve = skill_by_step(step_metrics, args.metrics)
    n_wells = step_metrics.index.get_level_values("ts_id").nunique()

    print(f"\n=== Zero-shot skill vs forecast lead time (mean over {n_wells} held-out wells) ===")
    reps = _representative_steps(int(curve.index.max()))
    with pd.option_context("display.width", 140):
        print(curve.loc[reps].round(4))
    print("(one row per lead step; full per-step x per-well detail via --out)")

    print("\n=== Aggregated per-well skill (all issuances x lead steps pooled) ===")
    print("Mean over wells:")
    print(agg_metrics.drop(columns=["n"]).mean().round(4).to_string())
    print("(defined even for single-issuance wells; per-well detail via --agg-out)")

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
    if args.members_out:
        per_member_step_metrics(_df, args.metrics).to_csv(args.members_out)
        print(f"wrote per-member skill -> {args.members_out}")
    if args.variants_out:
        parts = []
        for name, frame in member_variants(_df).items():
            m = per_well_step_metrics(frame, args.metrics)
            m.insert(0, "variant", name)
            parts.append(m)
        pd.concat(parts).set_index("variant", append=True).reorder_levels(
            ["variant", "ts_id", "forecast_step"]).sort_index().to_csv(args.variants_out)
        print(f"wrote forecast-variant comparison -> {args.variants_out}")


if __name__ == "__main__":
    main()
