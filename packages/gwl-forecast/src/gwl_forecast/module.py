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

Because the override replaces the parent's ``predict_step`` wholesale, it
also has to re-implement the parent's quantile handling: with ``loss:
pinball`` the model emits ``[B, pred_len, c_out, n_quantiles]``, and the
override returns the median as the point forecast plus the full band when
``set_return_quantiles(True)`` has been called -- matching
``CustomLightningModule``'s contract, minus the scaler round-trip.
"""

import warnings

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from forecastlib.models.LightningWrapper import CustomLightningModule
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


class LightningModule_GEMS(CustomLightningModule):
    """CustomLightningModule variant that doesn't pretend to inverse-
    transform per-well-scaled outputs.

    See module docstring for the rationale.
    """

    @classmethod
    def from_disk(cls, model_dir, device=None):
        """Restore the model and repair ``args.timeenc``.

        ``CustomDataModule`` derives ``timeenc`` from ``embed`` at train time
        (``0 if embed != "timeF" else 1``), but the model never reads it, so it
        isn't saved in the checkpoint hparams and the base ``from_disk`` leaves
        it unset. Any dataset rebuilt for evaluation (e.g. by ``transfer_eval``)
        would then get the wrong time features - and ``timeenc=0`` also trips a
        pandas-2 bug in forecastlib's ``get_data_stamp``. Recompute it here so
        every ``from_disk`` consumer agrees with how the model was trained.
        """
        model = super().from_disk(model_dir, device=device)
        model.args.timeenc = 0 if getattr(model.args, "embed", "timeF") != "timeF" else 1
        return model

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        outputs, batch_x, batch_y = self._common_step(batch, batch_idx)
        # Slice to the prediction horizon and pick the target column.
        # No inverse_transform: the values stay in per-well-scaled space,
        # so per-well metric computation is implicitly in z-score units.
        # (Per-well slices in the callback can be un-scaled with
        # dataset.dynamic_scalers[mw_id] when absolute units are needed.)
        outputs = outputs[:, -self.args.pred_len:, self.target_idx]
        batch_y = batch_y[:, -self.args.pred_len:, self.base_idx]

        if self.diff and not self.diff_comb:
            # Undifference: the model predicts first differences (target_idx
            # points at `<target>_d1`), the metrics want levels, and batch_y is
            # already sliced at base_idx, i.e. the level.
            #
            # The parent does this AFTER inverse_transform, because in general
            # the level and the difference carry different scalers and adding a
            # cumulative sum of one onto the other would mix units. This class
            # deliberately stays in per-well scaled space (see the module
            # docstring), so the identity has to hold THERE -- which it does,
            # because gwl_forecast.data now fits every `_d1` column on its base
            # column's scale with zero mean. Verified on a built dataset:
            # level_z = base_z + cumsum(diff_z) to 5e-07 over 145 steps.
            x_base = batch_x[:, -1, self.base_idx][:, None]
            if outputs.ndim == 4:      # [B, pred_len, n_targets, n_quantiles]
                # Cumulate per quantile, BEFORE the median is picked below.
                # Caveat inherited from the parent: the cumulative sum of a
                # per-step quantile is the quantile of the sum only if the step
                # errors are perfectly rank-correlated, so these bands are an
                # upper bound on the true width.
                outputs = x_base.unsqueeze(-1) + outputs.cumsum(axis=1)
            else:
                outputs = x_base + outputs.cumsum(axis=1)

        if self.quantiles is None:
            return batch_x, outputs, batch_y

        # Quantile (pinball) models: ``outputs`` is [B, pred_len, n_targets,
        # n_quantiles] -- target_idx indexes the channel axis, which the
        # quantile axis sits behind, so the slicing above already carried it
        # through. Mirror the parent's contract so every existing consumer
        # (predict_per_member, GemsGerCallback, transfer_eval) keeps seeing a
        # 3-tuple of point predictions, and the bands are opt-in via
        # ``set_return_quantiles(True)``.
        #
        # Without this branch the raw 4-D tensor leaks out and
        # ``predict_per_member`` dies unpacking ``preds.shape`` into two
        # values -- so this is required for the pinball arm, not just a nicety.
        point = outputs[..., self.median_idx]
        if self.return_quantiles:
            return batch_x, point, batch_y, outputs
        return batch_x, point, batch_y


def level_index(model) -> int:
    """The data column whose per-well scaler maps ``predict_step`` output
    back to metres.

    ``predict_step`` always returns LEVELS in the level column's z-space:
    ``batch_y`` is sliced at ``base_idx``, and a diff model's differences are
    integrated onto the last observed level there. So the un-scaling must use
    ``base_idx`` -- which forecastlib sets equal to ``target_idx`` for every
    non-diff run. Using ``target_idx`` instead picked the ``<target>_d1``
    scaler for diff runs: observed and predicted levels both came out near
    zero and every error metric in metres was shrunk by
    scale(diff) / scale(level) per well (about 6x on HUS_beo02).
    """
    idx = model.base_idx
    if hasattr(idx, "__len__"):
        if len(idx) != 1:
            raise ValueError(f"Per-well un-scaling assumes a single target column; got {list(idx)}")
        idx = idx[0]
    return int(idx)


def predict_per_member(model, dataset, batch_size=None, num_workers=0, wells=None,
                       model_quantiles=False):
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

    # A pinball-trained model carries its OWN predictive interval in its
    # quantile head, which is a different and independent source of uncertainty
    # from the weather ensemble. It matters most exactly where the ensemble
    # says nothing: under perfect foresight the members are deduplicated, the
    # ensemble spread is identically zero, and the model quantiles are the only
    # interval there is. predict_step drops them unless asked (it returns the
    # median as `pred`), so opt in and carry them alongside.
    want_q = bool(model_quantiles) and getattr(model, "quantiles", None) is not None
    if model_quantiles and not want_q:
        warnings.warn(
            "model_quantiles=True on a point model (no quantile head); "
            "returning the point prediction only.", stacklevel=2)
    if want_q:
        model.set_return_quantiles(True)

    model.eval()
    device = model.device
    preds, trues, quants = [], [], []
    try:
        with torch.no_grad():
            for batch in tqdm(loader):
                moved = [t.to(device) if torch.is_tensor(t) else t for t in batch]
                out = model.predict_step(moved, 0)
                if want_q:
                    _x, p, t, q = out
                    # [B,pred_len,n_targets,n_q] -> [B,pred_len,n_q]
                    if q.ndim == 4 and q.shape[2] == 1:
                        q = q.squeeze(2)
                    quants.append(q.cpu())
                else:
                    _x, p, t = out
                # predict_step indexes target/base via a 1-element list, so
                # outputs may carry a trailing feature dim of size 1.
                if p.ndim == 3 and p.shape[-1] == 1:
                    p = p.squeeze(-1)
                if t.ndim == 3 and t.shape[-1] == 1:
                    t = t.squeeze(-1)
                preds.append(p.cpu())
                trues.append(t.cpu())
    finally:
        if want_q:
            model.set_return_quantiles(False)  # leave the model as we found it
    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)
    quants = torch.cat(quants, dim=0) if want_q else None
    n_samples, pred_len = preds.shape

    # Per-well un-scale (target's original units) and collect per-sample
    # (ts_id, origin, member) triples in the same order ``well_walk``
    # (and the Subset-wrapped DataLoader) emits them.
    target_idx = level_index(model)
    issuance_np = pd.to_datetime(dataset._issuance_dates).to_numpy()

    ts_ids_per_sample: list[str] = []
    origins_per_sample: list = []
    members_per_sample: list[int] = []
    unscaled_pred = preds.clone()
    unscaled_true = trues.clone()
    unscaled_q = quants.clone() if quants is not None else None
    pos = 0
    for ts_id, window_starts in well_walk:
        n_well = len(window_starts)
        sc = dataset.dynamic_scalers.get(ts_id)
        if sc is not None:
            mean = float(sc.mean_[target_idx])
            scale = float(sc.scale_[target_idx])
            unscaled_pred[pos:pos + n_well] = preds[pos:pos + n_well] * scale + mean
            unscaled_true[pos:pos + n_well] = trues[pos:pos + n_well] * scale + mean
            if unscaled_q is not None:
                # Every quantile lives on the same per-well scale as the point
                # prediction, so the same affine un-scaling applies to all of
                # them; broadcasting over the trailing quantile axis.
                unscaled_q[pos:pos + n_well] = quants[pos:pos + n_well] * scale + mean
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
    if unscaled_q is not None:
        # Named by the model's own levels, and prefixed `model_` so nothing
        # confuses them with the ENSEMBLE quantiles ensemble_to_series derives
        # by spreading over members. The two answer different questions.
        for i, q in enumerate(model.quantiles):
            df[f"model_q{int(round(q * 100)):02d}"] = unscaled_q[..., i].numpy().ravel()
    return df.set_index(["ts_id", "forecast_origin", "member", "forecast_step"]).sort_index()


def freeze_backbone(model, *, unfreeze=("out_projection",)):
    """Freeze every parameter of ``model.model`` except those whose qualified
    name contains one of ``unfreeze`` (default: the TFT decoder's
    ``out_projection`` head, i.e. ``temporal_fusion_decoder.out_projection``).

    Use before few-shot fine-tuning so a handful of new-well windows can
    recalibrate the output head without disturbing the backbone learned across
    many wells. ``configure_optimizers`` builds Adam over all parameters, but
    frozen ones never receive a gradient and are therefore skipped, so flipping
    ``requires_grad`` is all that's needed.

    Returns ``(n_trainable, n_total)`` parameter counts.
    """
    n_train = n_total = 0
    for name, p in model.model.named_parameters():
        train = any(tok in name for tok in unfreeze)
        p.requires_grad_(train)
        n_total += p.numel()
        n_train += p.numel() if train else 0
    return n_train, n_total


def finetune_on_well(
    model,
    train_dataset,
    val_dataset=None,
    *,
    lr=1e-5,
    max_epochs=20,
    patience=2,
    batch_size=None,
    num_workers=0,
    freeze=True,
    unfreeze=("out_projection",),
    accelerator="auto",
    devices=1,
    log_dir=None,
):
    """Few-shot fine-tune a pretrained ``LightningModule_GEMS`` on one new
    well's available windows.

    ``train_dataset`` / ``val_dataset`` are ``Dataset_GEMS`` instances built
    for the single new well over the data it actually has. By default the TFT
    backbone is frozen (see :func:`freeze_backbone`) and only the decoder output
    projection is adapted, with a low LR and early stopping on ``val_loss`` to
    resist overfitting the few windows a recently-installed sensor provides.

    Note: forming even one training window needs ``seq_len + pred_len`` rows of
    on-site data, so a well with only ``seq_len`` days (zero-shot territory)
    cannot be fine-tuned at a long horizon yet - wait for more data or shorten
    ``pred_len``. An empty ``train_dataset`` raises ``ValueError``.

    Returns the fine-tuned model (best checkpoint reloaded when a val set is
    given, else the last-step weights).
    """
    if len(train_dataset) == 0:
        raise ValueError(
            "finetune_on_well: train_dataset is empty - the well has too little "
            "history to form a (seq_len + pred_len) window. Wait for more data "
            "or shorten seq_len/pred_len."
        )

    # Steer configure_optimizers (which reads these plain attributes) toward a
    # short, low-LR fine-tune without modifying forecastlib.
    model.learning_rate = float(lr)
    model.num_epochs = int(max_epochs)

    if freeze:
        n_train, n_total = freeze_backbone(model, unfreeze=unfreeze)
        pct = 100.0 * n_train / max(n_total, 1)
        print(f"[finetune] trainable params: {n_train}/{n_total} ({pct:.1f}%); "
              f"unfreeze={list(unfreeze)}")

    bs = int(batch_size) if batch_size is not None else int(getattr(model.args, "batch_size", 256))
    train_loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=num_workers)
    val_loader = (
        DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=num_workers)
        if val_dataset is not None and len(val_dataset) > 0 else None
    )

    callbacks = []
    ckpt = None
    if val_loader is not None:
        ckpt = ModelCheckpoint(dirpath=log_dir, save_top_k=1, monitor="val_loss",
                               mode="min", save_weights_only=True)
        callbacks = [ckpt, EarlyStopping(monitor="val_loss", mode="min", patience=patience)]

    trainer = pl.Trainer(
        logger=False,
        accelerator=accelerator,
        devices=devices,
        max_epochs=max_epochs,
        enable_checkpointing=val_loader is not None,
        callbacks=callbacks,
        log_every_n_steps=1,
        deterministic=False,
    )
    trainer.fit(model, train_loader, val_loader)

    if ckpt is not None and ckpt.best_model_path:
        # Reload best weights into the same module, keeping args / scaler intact.
        state = torch.load(ckpt.best_model_path, map_location=model.device)
        model.load_state_dict(state["state_dict"])
    model.eval()
    return model
