"""Lightning wrapper aware of Dataset_GEMS's per-well scaling.

``Dataset_GEMS`` z-scores each well's dynamic features with its own
``StandardScaler`` (stored in ``args.dynamic_scalers``). The "combined"
scaler on ``args.scaler`` is intentionally an identity transform for the
dynamic block (mean = 0, scale = 1 there) so that the per-well scaling
already applied to ``data_x`` isn't double-counted. The static block of
``args.scaler`` is the only part that carries non-trivial parameters.

That makes the parent ``CustomLightningModule.predict_step``'s call to
``self.scaler.inverse_transform(...)`` a no-op for the dynamic columns:
the returned ``outputs`` / ``batch_y`` look "un-scaled" by name but are
still in per-well-z-scored space. Metrics computed downstream are
therefore in z-score units, not in meters of GWL.

This module subclasses ``CustomLightningModule`` and overrides
``predict_step`` to drop the misleading inverse-transform entirely. The
returned tensors are explicitly in per-well-scaled space; downstream
code (``GemsGerCallback``) iterates samples per well via
``dataset.cutoffs`` / ``dataset.mw_list`` and can apply
``dataset.dynamic_scalers[ts_id]`` itself when absolute-unit metrics are
wanted.
"""

import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from forecastlib.models.LightningWrapper import CustomLightningModule


class LightningModule_GEMS(CustomLightningModule):
    """CustomLightningModule variant that doesn't pretend to inverse-
    transform per-well-scaled outputs.

    See module docstring for the rationale.
    """

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        outputs, batch_x, batch_y = self._common_step(batch, batch_idx)
        # Slice to the prediction horizon and pick the target column.
        # No inverse_transform: the values stay in per-well-scaled space,
        # so per-well metric computation is implicitly in z-score units.
        # (Per-well slices in the callback can be un-scaled with
        # dataset.dynamic_scalers[mw_id] when absolute units are needed.)
        outputs = outputs[:, -self.args.pred_len:, self.target_idx]
        batch_y = batch_y[:, -self.args.pred_len:, self.base_idx]
        return batch_x, outputs, batch_y


def predict_per_member(model, dataset, batch_size=None, num_workers=0, wells=None):
    """Run a trained ``LightningModule_GEMS`` over a
    :class:`Dataset_GEMS_Forecast` and return per-(well, issuance,
    ensemble member, step) predictions in long-format.

    Each sample in ``Dataset_GEMS_Forecast`` is anchored at a triple
    ``(s_begin, R_idx, m_idx)``; the model returns a ``pred_len``-step
    prediction per sample. This helper walks the dataset's
    ``mw_list`` / ``cutoffs`` / ``window_starts`` in lock-step with the
    (shuffle=False) DataLoader so each prediction row can be associated
    with the right ``(ts_id, forecast_origin, member)``. Values are
    un-scaled into the target's original units (meters of GWL) using
    each well's ``dynamic_scalers`` entry.

    Args:
        model: a ``LightningModule_GEMS`` (or subclass) that's been
            fit on the matching dataset family.
        dataset: a constructed ``Dataset_GEMS_Forecast`` instance,
            usually built with ``flag="test"``.
        batch_size: optional override; defaults to ``model.args.batch_size``.
        num_workers: passed straight to the DataLoader.
        wells: optional iterable of ts_ids to restrict the prediction to
            (e.g. ``["MW_42", "MW_77"]``). When set, the DataLoader is
            wrapped in a ``Subset`` selecting just those wells' sample
            ranges - no need to rebuild the dataset. Unknown ids are
            silently dropped (with a warning); an empty intersection
            raises ``ValueError``.

    Returns:
        keep = set(wells)
        unknown = keep - set(dataset.mw_list)
        if unknown:
            warnings.warn(
                f"predict_per_member: dropping {sorted(unknown)} - not in dataset.mw_list "
                f"(filtered out by min_length / window restrictions)."
            )
        keep -= unknown
    # Continue with the rest of the function...
    ``pd.DataFrame`` with MultiIndex levels
    ``(ts_id, forecast_origin, member, forecast_step)`` and columns
    ``pred`` and ``true``. ``forecast_origin`` is the ECMWF
    issuance timestamp R; ``forecast_step`` is the lead in dataset
    units (days for daily, weeks for weekly), starting at 1.
    """
    if not hasattr(dataset, "_issuance_dates"):
        raise TypeError(
            "predict_per_member requires a Dataset_GEMS_Forecast (this "
            f"dataset has no _issuance_dates: {type(dataset).__name__})"
        )

    # Resolve the well subset against the dataset's actual mw_list. Build
    # ``well_walk`` in the order the DataLoader will iterate samples so
    # the per-sample metadata stays in lockstep with the predictions.
    selected_indices: list[int] = []
    well_walk: list[tuple[str, list]] = []  # (ts_id, window_starts)
    last = 0
    if wells is not None:
        keep = set(wells)
        unknown = keep - set(dataset.mw_list)
        if unknown:
            warnings.warn(
                f"predict_per_member: dropping {sorted(unknown)} - not in dataset.mw_list "
                f"(filtered out by min_length / window restrictions)."
            )
    for cut_off, ts_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
        if wells is None or ts_id in keep:
            selected_indices.extend(range(last, cut_off))
            well_walk.append((ts_id, dataset.well_data[ts_id]["window_starts"]))
        last = cut_off
    if not selected_indices:
        raise ValueError(
            f"No wells selected for prediction. Requested wells={list(wells) if wells else None}, "
            f"dataset.mw_list={dataset.mw_list[:5]}..."
        )

    sub_dataset = Subset(dataset, selected_indices) if wells is not None else dataset
    bs = int(batch_size) if batch_size is not None else int(getattr(model.args, "batch_size", 256))
    loader = DataLoader(sub_dataset, batch_size=bs, shuffle=False, num_workers=num_workers)

    model.eval()
    device = model.device
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            moved = [t.to(device) if torch.is_tensor(t) else t for t in batch]
            _x, p, t = model.predict_step(moved, 0)
            # predict_step indexes target/base via a 1-element list, so
            # outputs may carry a trailing feature dim of size 1.
            if p.ndim == 3 and p.shape[-1] == 1:
                p = p.squeeze(-1)
            if t.ndim == 3 and t.shape[-1] == 1:
                t = t.squeeze(-1)
            preds.append(p.cpu())
            trues.append(t.cpu())
    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)
    n_samples, pred_len = preds.shape

    # Per-well un-scale (target's original units) and collect per-sample
    # (ts_id, origin, member) triples in the same order ``well_walk``
    # (and the Subset-wrapped DataLoader) emits them.
    target_idx = model.target_idx
    if hasattr(target_idx, "__len__"):
        target_idx = int(target_idx[0])
    issuance_np = pd.to_datetime(dataset._issuance_dates).to_numpy()

    ts_ids_per_sample: list[str] = []
    origins_per_sample: list = []
    members_per_sample: list[int] = []
    unscaled_pred = preds.clone()
    unscaled_true = trues.clone()
    pos = 0
    for ts_id, window_starts in well_walk:
        n_well = len(window_starts)
        sc = dataset.dynamic_scalers.get(ts_id)
        if sc is not None:
            mean = float(sc.mean_[target_idx])
            scale = float(sc.scale_[target_idx])
            unscaled_pred[pos:pos + n_well] = preds[pos:pos + n_well] * scale + mean
            unscaled_true[pos:pos + n_well] = trues[pos:pos + n_well] * scale + mean
        for (s_begin, R_idx, m_idx) in window_starts:
            ts_ids_per_sample.append(ts_id)
            origins_per_sample.append(issuance_np[R_idx])
            members_per_sample.append(int(m_idx))
        pos += n_well

    # Build the long-format DataFrame in one shot (vectorised).
    sample_idx_long = np.repeat(np.arange(n_samples), pred_len)
    step_long = np.tile(np.arange(1, pred_len + 1), n_samples)
    ts_ids_arr  = np.asarray(ts_ids_per_sample)
    origins_arr = np.asarray(origins_per_sample, dtype="datetime64[ns]")
    members_arr = np.asarray(members_per_sample, dtype=int)

    df = pd.DataFrame({
        "ts_id":           ts_ids_arr[sample_idx_long],
        "forecast_origin": origins_arr[sample_idx_long],
        "member":          members_arr[sample_idx_long],
        "forecast_step":   step_long,
        "pred":            unscaled_pred.numpy().ravel(),
        "true":            unscaled_true.numpy().ravel(),
    })
    return df.set_index(["ts_id", "forecast_origin", "member", "forecast_step"]).sort_index()
