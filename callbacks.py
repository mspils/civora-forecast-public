"""Project-local callbacks.

``GemsGerCallback`` originally lived in ``forecastlib.utils.callbacks``
but it's tightly coupled to ``Dataset_GEMS`` (per-location metrics,
real-forecast comparison, per-well un-scaling) and to
``LightningModule_GEMS``'s predict_step contract, so it's moved here.
forecastlib stays an unmodified dependency.
"""

import lightning.pytorch as pl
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

    def __init__(self, chosen_metrics=None, real_forecast_factory=None) -> None:
        """Args:
            chosen_metrics: names of metrics to compute (default:
                mae / rmse / r2 / nse / bias).
            real_forecast_factory: optional callable ``(args) -> Dataset | None``.
                When provided, the callback runs the same predict-and-score
                pipeline on that dataset after the standard train/val/test
                pass, logging metrics under the ``realfc_test_*`` prefix
                with per-location keys.
        """
        super().__init__()
        default_metrics = ["mae", "rmse", "r2", "nse", "bias"]
        chosen_metrics = chosen_metrics or default_metrics
        self.chosen_metrics = mt.get_metric_dict(chosen_metrics)
        self.real_forecast_factory = real_forecast_factory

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

    def _record_metrics(self, metric_dict, prefix, pred, true, dataset, per_location):
        """Compute every chosen metric on (true, pred) and store under
        ``{prefix}_{metric}``; additionally record per-location entries
        ``{prefix}_{metric}_{ts_id}`` when ``per_location`` is True and
        the dataset exposes cutoffs / mw_list (Dataset_GEMS-style)."""
        has_locations = (
            per_location
            and hasattr(dataset, "cutoffs")
            and hasattr(dataset, "mw_list")
        )
        for m_name, m_function in self.chosen_metrics.items():
            metric_dict[f"{prefix}_{m_name}"] = m_function(true, pred)
            if has_locations:
                last = 0
                for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
                    metric_dict[f"{prefix}_{m_name}_{mw_id}"] = m_function(
                        true[last:cut_off], pred[last:cut_off]
                    )
                    last = cut_off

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
        loaders = {"train": train_loader, "val": val_loader, "test": test_loader}
        for subset_name, dataloader in loaders.items():
            pred, true = self._predict(trainer2, model, dataloader)
            # LightningModule_GEMS returns per-well z-scored values; undo
            # the scaling here so metrics are in the target's real units.
            pred, true = self._unscale_per_well(pred, true, dataloader.dataset, target_idx)
            self._record_metrics(
                metric_dict, prefix=subset_name,
                pred=pred, true=true, dataset=dataloader.dataset,
                per_location=(subset_name == "test"),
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
            )

        print("Saving metrics")
        for i in range(pl_module.hparams.pred_len):
            trainer.logger.log_metrics({k: v[i].item() for k, v in metric_dict.items()}, step=i + 1)

        self.metric_dict = metric_dict
