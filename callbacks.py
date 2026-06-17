"""Project-local callbacks.

``GemsGerCallback`` originally lived in ``forecastlib.utils.callbacks``
but it's tightly coupled to ``Dataset_GEMS`` (per-location metrics,
real-forecast comparison, per-well un-scaling) and to
``LightningModule_GEMS``'s predict_step contract, so it's moved here.
forecastlib stays an unmodified dependency.
"""

from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import Callback, TQDMProgressBar
from torch.utils.data import DataLoader

import forecastlib.utils.metrics as mt
from forecastlib.models.LightningWrapper import CustomLightningModule


class GemsGerCallback(Callback):
    """Per-location metric logging + optional real-forecast comparison.

    Runs after ``trainer.fit`` finishes:
      1. Reloads the best checkpoint via ``type(pl_module).from_disk`` so
         subclasses like :class:`LightningModule_GEMS` keep their custom
         ``predict_step``.
      2. Predicts on train / val / test dataloaders. Predictions and
         targets come back in *per-well z-scored* space - LightningModule_GEMS
         skips the misleading parent inverse_transform. This callback
         undoes the per-well scaling using ``dataset.dynamic_scalers``
         and ``pl_module.target_idx`` before computing metrics, so
         numbers are in the target's original units (meters of GWL).
      3. Logs aggregate metrics ``{subset}_{metric}`` and per-well
         metrics ``test_{metric}_{ts_id}`` (using ``dataset.cutoffs`` /
         ``dataset.mw_list``).
      4. If ``real_forecast_factory`` is supplied (or the ``args._dataset_modes``
         fallback resolves), runs the same predict-and-score pipeline
         against the real-ECMWF-forecast variant and logs
         ``realfc_test_{metric}[_{ts_id}]``.
    """

    # Synthetic (shift-mode) dataset modes -> real-ECMWF-forecast
    # counterparts. The gemsdk_main dispatcher builds the
    # ``real_forecast_factory`` off this map.
    SHIFT_TO_REAL = {
        "dk":       "dk_forecast",
        "ger":      "ger_forecast",
        "combined": "combined_forecast",
    }

    def __init__(self, chosen_metrics=None, real_forecast_factory=None,
                 eval_subsets=("train", "val", "test"), per_location=True) -> None:
        """Args:
            chosen_metrics: names of metrics to compute (default:
                mae / rmse / r2 / nse / bias).
            real_forecast_factory: optional callable ``(args) -> Dataset | None``.
                When provided, the callback runs the same predict-and-score
                pipeline on that dataset after the standard train/val/test
                pass, logging metrics under the ``realfc_test_*`` prefix
                with per-location keys.
            eval_subsets: which of train / val / test to predict and score.
                Restrict it (e.g. ``("val",)``) for cheap HPO trials where
                only the validation metric is needed.
            per_location: when True, the test subset additionally logs
                per-well ``test_<metric>_<ts_id>`` entries (and holdout/seen
                splits). Set False to skip that potentially huge breakdown.
        """
        super().__init__()
        default_metrics = ["mae", "rmse","nse","mape","wape"]
        chosen_metrics = chosen_metrics or default_metrics
        self.chosen_metrics = mt.get_metric_dict(chosen_metrics)
        self.real_forecast_factory = real_forecast_factory
        self.eval_subsets = tuple(eval_subsets)
        self.per_location = per_location

    def on_train_start(self, trainer, pl_module) -> None:
        pl_module.logger.log_hyperparams(pl_module.hparams)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _build_eval_trainer(trainer):
        return pl.Trainer(
            logger=False,
            accelerator=trainer.accelerator,
            devices=trainer.device_ids,
            callbacks=[TQDMProgressBar(refresh_rate=20)],
        )

    @staticmethod
    def _load_model_from_disk(trainer, pl_module):
        # Dispatch off the *actual* class on pl_module so subclasses
        # (e.g. LightningModule_GEMS, which overrides predict_step) are
        # reloaded as the right type.
        if isinstance(pl_module, CustomLightningModule):
            return type(pl_module).from_disk(trainer.log_dir)
        msg = f"model is not a CustomLightningModule subclass, but {type(pl_module)}"
        raise TypeError(msg)

    @staticmethod
    def _predict(trainer2, model, dataloader):
        _x, pred, true = zip(*trainer2.predict(model=model, dataloaders=dataloader), strict=True)
        pred = torch.concat(pred).squeeze()
        true = torch.concat(true).squeeze()
        return pred, true

    @staticmethod
    def _target_scalar_index(pl_module):
        """Resolve the single target column index for per-well un-scaling.

        ``args.target_idx`` from ``CustomDataModule.infer_args`` is a list
        in MS / S mode; for our use-case it always has one entry.
        """
        idx = pl_module.target_idx
        if hasattr(idx, "__len__"):
            if len(idx) != 1:
                raise ValueError(
                    f"Per-well un-scaling assumes a single target column; got target_idx={list(idx)}"
                )
            return int(idx[0])
        return int(idx)

    def _unscale_per_well(self, pred, true, dataset, target_idx):
        """Apply ``dataset.dynamic_scalers[mw_id]`` per-well to bring
        ``pred`` and ``true`` back to the target's original units.

        Returns ``(pred_unscaled, true_unscaled)`` of the same shape as the
        inputs. If the dataset doesn't expose ``dynamic_scalers`` /
        ``cutoffs`` / ``mw_list`` the inputs are returned unchanged.
        """
        if not (
            hasattr(dataset, "dynamic_scalers")
            and hasattr(dataset, "cutoffs")
            and hasattr(dataset, "mw_list")
        ):
            return pred, true
        pred_out = pred.clone()
        true_out = true.clone()
        last = 0
        for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
            sc = dataset.dynamic_scalers.get(mw_id)
            if sc is None:
                last = cut_off
                continue
            mean = float(sc.mean_[target_idx])
            scale = float(sc.scale_[target_idx])
            pred_out[last:cut_off] = pred[last:cut_off] * scale + mean
            true_out[last:cut_off] = true[last:cut_off] * scale + mean
            last = cut_off
        return pred_out, true_out

    def _record_metrics(self, metric_dict, prefix, pred, true, dataset, per_location,
                        agg_keys=None):
        """Compute every chosen metric on (true, pred) and store under
        ``{prefix}_{metric}``; additionally record per-location entries
        ``{prefix}_{metric}_{ts_id}`` when ``per_location`` is True and
        the dataset exposes cutoffs / mw_list (Dataset_GEMS-style).

        When the dataset designates holdout wells, an extra aggregate over
        only those wells is recorded under ``{prefix}_holdout_{metric}`` (and
        the complementary in-sample wells under ``{prefix}_seen_{metric}``)."""
        has_locations = (
            per_location
            and hasattr(dataset, "cutoffs")
            and hasattr(dataset, "mw_list")
        )

        # Indices (into the sample axis) of holdout vs seen wells, so we can
        # compute a separate aggregate for the held-out wells when present.
        holdout_wells = getattr(dataset, "holdout_wells", None) or set()
        holdout_idx, seen_idx = [], []
        if has_locations and holdout_wells:
            last = 0
            for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
                target = holdout_idx if mw_id in holdout_wells else seen_idx
                target.append(torch.arange(last, cut_off))
                last = cut_off
        holdout_idx = torch.cat(holdout_idx) if holdout_idx else None
        seen_idx = torch.cat(seen_idx) if seen_idx else None

        for m_name, m_function in self.chosen_metrics.items():
            agg_key = f"{prefix}_{m_name}"
            metric_dict[agg_key] = m_function(true, pred)
            if agg_keys is not None:
                agg_keys.add(agg_key)
            for split, idx in (("holdout", holdout_idx), ("seen", seen_idx)):
                if idx is None:
                    continue
                split_key = f"{prefix}_{split}_{m_name}"
                metric_dict[split_key] = m_function(true[idx], pred[idx])
                if agg_keys is not None:
                    agg_keys.add(split_key)
            if has_locations:
                last = 0
                for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
                    metric_dict[f"{prefix}_{m_name}_{mw_id}"] = m_function(
                        true[last:cut_off], pred[last:cut_off]
                    )
                    last = cut_off

    def _record_envelope_metrics(self, metric_dict, prefix, pred, true, dataset,
                                 pred_len, agg_keys=None):
        """Ensemble-envelope coverage for the real-forecast set: the share of
        observations falling within the [min, max] range spanned by the ECMWF
        ensemble members, per forecast step.

        Rather than predict a second time, this reuses the (already unscaled)
        predictions from the standard pass. ``_predict`` iterates the dataset
        with ``shuffle=False``, so sample ``i`` maps deterministically to a
        ``(ts_id, forecast_origin, member)`` triple via ``mw_list`` and each
        well's ``window_starts`` - the same walk ``predict_per_member`` does.
        Grouping the matched forecasts by (well, origin, step) collapses the
        member dimension into a min/max envelope and checks the observation
        against it.

        Recorded under ``{prefix}_in_envelope`` plus per-well entries and
        holdout/seen splits, in the same length-``pred_len`` layout as the
        other metrics (index = forecast step 1..pred_len). Returns early if
        the dataset isn't a forecast set (no ``_issuance_dates`` / per-member
        ``window_starts``)."""
        if not (hasattr(dataset, "_issuance_dates") and hasattr(dataset, "well_data")):
            return

        # Reconstruct the per-sample (ts_id, origin, member) triples in the
        # exact order _predict emitted them.
        issuance = pd.to_datetime(dataset._issuance_dates).to_numpy()
        ts_ids, origins, members = [], [], []
        for ts_id in dataset.mw_list:
            for (_s_begin, r_idx, m_idx) in dataset.well_data[ts_id]["window_starts"]:
                ts_ids.append(ts_id)
                origins.append(issuance[r_idx])
                members.append(int(m_idx))

        pred_np = pred.detach().cpu().numpy()
        true_np = true.detach().cpu().numpy()
        n_samples = pred_np.shape[0]
        if n_samples != len(ts_ids):
            raise ValueError(
                f"{prefix}: {n_samples} predicted samples but reconstructed "
                f"{len(ts_ids)} from window_starts; ordering assumption broken."
            )

        long = pd.DataFrame({
            "ts_id": np.repeat(ts_ids, pred_len),
            "origin": np.repeat(np.asarray(origins, dtype="datetime64[ns]"), pred_len),
            "step": np.tile(np.arange(1, pred_len + 1), n_samples),
            "pred": pred_np.ravel(),
            "true": true_np.ravel(),
        })
        # One row per (well, origin, step); collapse members into an envelope.
        env = long.groupby(["ts_id", "origin", "step"], sort=False).agg(
            pred_min=("pred", "min"), pred_max=("pred", "max"), true=("true", "first"),
        )
        env["in_envelope"] = (
            (env["true"] >= env["pred_min"]) & (env["true"] <= env["pred_max"])
        ).astype(float)
        env = env["in_envelope"]

        steps = pd.RangeIndex(1, pred_len + 1, name="step")

        def coverage(series):
            return series.groupby(level="step").mean().reindex(steps).to_numpy()

        agg_key = f"{prefix}_in_envelope"
        metric_dict[agg_key] = coverage(env)
        if agg_keys is not None:
            agg_keys.add(agg_key)

        holdout_wells = getattr(dataset, "holdout_wells", None) or set()
        if holdout_wells:
            is_holdout = env.index.get_level_values("ts_id").isin(holdout_wells)
            for split, mask in (("holdout", is_holdout), ("seen", ~is_holdout)):
                if mask.any():
                    split_key = f"{prefix}_{split}_in_envelope"
                    metric_dict[split_key] = coverage(env[mask])
                    if agg_keys is not None:
                        agg_keys.add(split_key)

        for ts_id, sub in env.groupby(level="ts_id"):
            metric_dict[f"{prefix}_in_envelope_{ts_id}"] = coverage(sub)

    def _resolve_real_forecast_dataset(self, trainer):
        """Build (or fetch) the real-forecast test set if applicable.

        Defers to ``self.real_forecast_factory`` when given. Otherwise
        falls back to ``args.dataset_mode`` + ``args._dataset_modes``
        (a mode-name -> class registry the training script may attach).
        Returns ``None`` for forecast-mode runs or when no mapping exists.
        """
        if self.real_forecast_factory is not None:
            return self.real_forecast_factory(trainer.datamodule.args)

        args = trainer.datamodule.args
        mode = getattr(args, "dataset_mode", None)
        real_mode = self.SHIFT_TO_REAL.get(mode)
        registry = getattr(args, "_dataset_modes", None)
        if real_mode is None or registry is None:
            return None
        cls = registry.get(real_mode)
        if cls is None:
            return None
        try:
            return cls(
                args=args,
                root_path=getattr(args, "root_path", None),
                data_path=getattr(args, "data_path", None),
                size=[args.seq_len, args.label_len, args.pred_len],
                features=args.features,
                target=args.target,
                timeenc=args.timeenc,
                freq=args.freq,
                flag="test",
            )
        except Exception as e:  # noqa: BLE001
            print(f"[GemsGerCallback] failed to build {real_mode!r} test set: {e!r}")
            return None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def on_fit_end(self, trainer, pl_module) -> None:
        train_loader = trainer.datamodule.predict_dataloader()
        val_loader = trainer.datamodule.val_dataloader()
        test_loader = trainer.datamodule.test_dataloader()

        trainer2 = self._build_eval_trainer(trainer)
        model = self._load_model_from_disk(trainer, pl_module)
        model.eval()

        feat = trainer.datamodule.hparams.get("features")
        if feat not in ("MS", "S"):
            raise ValueError("features must be MS or S")

        target_idx = self._target_scalar_index(pl_module)

        metric_dict = {}
        agg_keys = set()
        all_loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        loaders = {name: all_loaders[name] for name in self.eval_subsets}
        for subset_name, dataloader in loaders.items():
            pred, true = self._predict(trainer2, model, dataloader)
            # LightningModule_GEMS returns per-well z-scored values; undo
            # the scaling here so metrics are in the target's real units.
            pred, true = self._unscale_per_well(pred, true, dataloader.dataset, target_idx)
            self._record_metrics(
                metric_dict, prefix=subset_name,
                pred=pred, true=true, dataset=dataloader.dataset,
                per_location=(subset_name == "test" and self.per_location),
                agg_keys=agg_keys,
            )

        # Optional second pass: evaluate the trained model on the real-
        # ECMWF-forecast counterpart of the same source.
        real_test_set = self._resolve_real_forecast_dataset(trainer)
        if real_test_set is not None and len(real_test_set) > 0:
            args = trainer.datamodule.args
            real_loader = DataLoader(
                real_test_set,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=getattr(args, "num_workers", 0),
            )
            print(f"[GemsGerCallback] running real-forecast eval (n={len(real_test_set)})")
            pred, true = self._predict(trainer2, model, real_loader)
            pred, true = self._unscale_per_well(pred, true, real_test_set, target_idx)
            self._record_metrics(
                metric_dict, prefix="realfc_test",
                pred=pred, true=true, dataset=real_test_set,
                per_location=True,
                agg_keys=agg_keys,
            )
            # Ensemble-envelope coverage, reusing the predictions just computed
            # (members are matched back by well/origin, no second pass).
            self._record_envelope_metrics(
                metric_dict, prefix="realfc_test",
                pred=pred, true=true, dataset=real_test_set,
                pred_len=pl_module.hparams.pred_len,
                agg_keys=agg_keys,
            )

        print("Saving metrics")
        # metric_dict has ~32k keys (per-location entries dominate), each a
        # length-pred_len tensor. Logging these as TensorBoard scalars means
        # one distinct tag per key -> a tag explosion TB handles very poorly.
        # Dump them as a single columnar parquet table instead (rows = horizon
        # step, cols = metric key); orders of magnitude faster to write & read.
        df = pd.DataFrame(
            {
                k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                for k, v in metric_dict.items()
            }
        )
        df.index = range(1, pl_module.hparams.pred_len + 1)
        df.index.name = "horizon"

        out = Path(trainer.logger.log_dir) / "metrics.parquet"
        df.to_parquet(out)
        print(f"Saved {df.shape[1]} metrics x {df.shape[0]} horizons -> {out}")

        # Send only the aggregate (non per-location) metrics to TensorBoard so
        # they stay glanceable in the UI without the per-location tag explosion.
        for i in range(pl_module.hparams.pred_len):
            trainer.logger.log_metrics(
                {k: metric_dict[k][i].item() for k in agg_keys}, step=i + 1
            )

        self.metric_dict = metric_dict
