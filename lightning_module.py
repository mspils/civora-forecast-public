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
