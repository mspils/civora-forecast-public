"""Project-local callbacks.

``GemsGerCallback`` originally lived in ``forecastlib.utils.callbacks``
but it's tightly coupled to ``Dataset_GEMS`` (per-location metrics,
real-forecast comparison, per-well un-scaling) and to
``LightningModule_GEMS``'s predict_step contract, so it's moved here.
forecastlib stays an unmodified dependency.
"""

from pathlib import Path

import forecastlib.utils.metrics as mt
import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from forecastlib.models.LightningWrapper import CustomLightningModule
from forecastlib.utils.quantile import (
    coverage_series,
    interval_width_series,
    pinball_series,
    quantile_crossing_series,
)
from lightning.pytorch.callbacks import Callback, TQDMProgressBar
from torch.utils.data import DataLoader

from gwl_forecast.module import level_index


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
         at the level column (``gwl_forecast.module.level_index``) before
         computing metrics, so numbers are in the target's original units
         (meters of GWL).
      3. Logs aggregate metrics ``{subset}_{metric}`` and per-well
         metrics ``test_{metric}_{ts_id}`` (using ``dataset.cutoffs`` /
         ``dataset.mw_list``).
      4. If ``real_forecast_factory`` is supplied (or the ``args._dataset_modes``
         fallback resolves), runs the same predict-and-score pipeline
         against the real-ECMWF-forecast variant and logs
         ``realfc_test_{metric}[_{ts_id}]``.
      5. Additionally scores the ``perfect_view()`` of that same set -
         identical issuance-anchored windows, but with the shift-mode
         (perfect-foresight) weather instead of the ECMWF members - under
         ``perfectfc_test_{metric}[_{ts_id}]``. The plain ``test_*`` metrics
         pool ALL chronological test windows, so they aren't directly
         comparable to ``realfc_test_*``; ``perfectfc_test_*`` scores the
         SAME (well, origin) set and thereby isolates the cost of weather-
         forecast error from the choice of forecast origins.
    """

    # Synthetic (shift-mode) dataset modes -> real-ECMWF-forecast
    # counterparts. The gemsdk_main dispatcher builds the
    # ``real_forecast_factory`` off this map.
    SHIFT_TO_REAL = {
        "dk":       "dk_forecast",
        "ger":      "ger_forecast",
        "hus":      "hus_forecast",
        "combined": "combined_forecast",
        "ger_hus":  "ger_hus_forecast",
        "combined_hus": "combined_hus_forecast",
    }

    def __init__(self, chosen_metrics=None, real_forecast_factory=None,
                 eval_subsets=("train", "val", "test"), per_location=True,
                 per_location_subsets=("test",)) -> None:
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
            per_location: master switch for the per-well breakdown; set False
                to skip the potentially huge per-well / holdout-seen entries
                entirely.
            per_location_subsets: which of train / val / test get that
                breakdown (when ``per_location`` is True). Defaults to test
                only; pass ("train", "val", "test") for a full post-hoc eval.
                (realfc_test always gets it.)
        """
        super().__init__()
        # kge: see transfer_eval.DEFAULT_METRICS for why it travels with nse.
        default_metrics = ["mae", "rmse", "nse", "kge", "wape"]
        chosen_metrics = chosen_metrics or default_metrics
        self.chosen_metrics = mt.get_metric_dict(chosen_metrics)
        self.real_forecast_factory = real_forecast_factory
        self.eval_subsets = tuple(eval_subsets)
        self.per_location = per_location
        self.per_location_subsets = tuple(per_location_subsets)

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
        """Returns ``(pred, true, band)``.

        ``band`` is ``None`` for point models. For a quantile (pinball) model
        with ``set_return_quantiles(True)`` the module yields a 4-tuple and
        ``band`` is ``[n_samples, pred_len, n_quantiles]`` (levels ascending)
        while ``pred`` stays the median - so every existing metric path is
        unaffected by the extra arm.
        """
        cols = list(zip(*trainer2.predict(model=model, dataloaders=dataloader), strict=True))
        pred = torch.concat(cols[1]).squeeze()
        true = torch.concat(cols[2]).squeeze()
        band = torch.concat(cols[3]).squeeze() if len(cols) > 3 else None
        return pred, true, band

    @staticmethod
    def _target_scalar_index(pl_module):
        """Resolve the column index for per-well un-scaling: the LEVEL
        column, which is what predict_step returns even for diff runs (see
        lightning_module.level_index)."""
        return level_index(pl_module)

    def _unscale_per_well(self, pred, true, dataset, target_idx, band=None):
        """Apply ``dataset.dynamic_scalers[mw_id]`` per-well to bring
        ``pred`` and ``true`` back to the target's original units.

        Returns ``(pred_unscaled, true_unscaled, band_unscaled)`` of the same
        shapes as the inputs (``band_unscaled`` is ``None`` when no band was
        given). If the dataset doesn't expose ``dynamic_scalers`` / ``cutoffs``
        / ``mw_list`` the inputs are returned unchanged.

        The band carries a trailing quantile axis; since the per-well transform
        is a scalar affine map it applies identically to every level, and
        broadcasting over that axis keeps the quantile ordering intact.
        """
        if not (
            hasattr(dataset, "dynamic_scalers")
            and hasattr(dataset, "cutoffs")
            and hasattr(dataset, "mw_list")
        ):
            return pred, true, band
        pred_out = pred.clone()
        true_out = true.clone()
        band_out = band.clone() if band is not None else None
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
            if band_out is not None:
                band_out[last:cut_off] = band[last:cut_off] * scale + mean
            last = cut_off
        return pred_out, true_out, band_out

    # Metrics normalised by the variance of the target. Computed naively over
    # the samples of ALL wells, that variance is the spread BETWEEN the wells'
    # absolute levels (sea level to hundreds of metres), which pinned every
    # logged {prefix}_nse at 0.99999 whatever the model did -- while the
    # per-well median on the same predictions fell to -2 at week 30. Pooled
    # properly, each well's squared deviations are taken around its OWN mean:
    # 1 - sum_w SSE_w / sum_w SST_w, the definition poster/figures._pooled_nse
    # uses on the eval CSVs.
    _WITHIN_WELL_POOLED = frozenset({"nse", "r2"})
    # No meaningful pooled value across wells at all (its correlation, spread
    # and mean ratios are all dominated by level differences); only the
    # well summaries are recorded.
    _NOT_POOLED = frozenset({"kge"})

    def _record_metrics(self, metric_dict, prefix, pred, true, dataset, per_location,
                        agg_keys=None):
        """Compute every chosen metric on (true, pred).

        Records the pooled aggregate ``{prefix}_{metric}`` over all samples of
        every well -- for NSE / R2 with within-well variance (see
        ``_WITHIN_WELL_POOLED``), and not at all for KGE. When the dataset
        has well boundaries it also records the summaries ACROSS wells, the
        per-well metric averaged over wells:

          * ``{prefix}_{metric}_wellmean`` / ``{prefix}_{metric}_wellmedian``
          * holdout / seen well-summaries
            ``{prefix}_{holdout|seen}_{metric}_well{mean,median}`` when the
            dataset designates holdout wells
          * with ``per_location``, the per-well entries
            ``{prefix}_{metric}_{ts_id}`` (parquet only).

        (median is the robust headline for NSE; mean matches the "average over
        single-well NSE" people usually quote.)"""
        can_split = hasattr(dataset, "cutoffs") and hasattr(dataset, "mw_list")
        holdout_wells = getattr(dataset, "holdout_wells", None) or set()

        def _add(key, value):
            metric_dict[key] = value
            if agg_keys is not None:
                agg_keys.add(key)

        def _well_summaries(prefix_tag, m_name, per_well_vals):
            """Mean / median across wells of the per-well metric (each a
            length-pred_len array). Non-finite per-well values (e.g. NSE on a
            near-constant well) are masked to NaN so one bad well can't swamp
            the summary."""
            if not per_well_vals:
                return
            stacked = torch.stack(
                [torch.as_tensor(v, dtype=torch.float32) for v in per_well_vals]
            )
            stacked = stacked.masked_fill(~torch.isfinite(stacked), float("nan"))
            _add(f"{prefix_tag}{m_name}_wellmean", torch.nanmean(stacked, dim=0))
            _add(f"{prefix_tag}{m_name}_wellmedian", stacked.nanmedian(dim=0).values)

        for m_name, m_function in self.chosen_metrics.items():
            if not can_split:
                _add(f"{prefix}_{m_name}", m_function(true, pred))
                continue
            if m_name not in self._WITHIN_WELL_POOLED | self._NOT_POOLED:
                _add(f"{prefix}_{m_name}", m_function(true, pred))

            per_well, holdout_vals, seen_vals = [], [], []
            sse = sst = 0.0
            last = 0
            for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
                t, p = true[last:cut_off], pred[last:cut_off]
                v = m_function(t, p)
                if per_location:
                    metric_dict[f"{prefix}_{m_name}_{mw_id}"] = v  # per-well: parquet only
                per_well.append(v)
                (holdout_vals if mw_id in holdout_wells else seen_vals).append(v)
                if m_name in self._WITHIN_WELL_POOLED:
                    t64, p64 = t.double(), p.double()
                    sse = sse + torch.sum((t64 - p64) ** 2, dim=0)
                    sst = sst + torch.sum((t64 - t64.mean(dim=0)) ** 2, dim=0)
                last = cut_off
            if m_name in self._WITHIN_WELL_POOLED:
                _add(f"{prefix}_{m_name}", 1 - sse / sst)

            _well_summaries(f"{prefix}_", m_name, per_well)
            if holdout_wells:
                _well_summaries(f"{prefix}_holdout_", m_name, holdout_vals)
                _well_summaries(f"{prefix}_seen_", m_name, seen_vals)

    def _record_quantile_metrics(self, metric_dict, prefix, band, true, dataset,
                                 quantiles, per_location, agg_keys=None):
        """Calibration metrics for a quantile (pinball) model, per horizon step.

        ``band`` is ``[n_samples, pred_len, n_quantiles]`` in the target's real
        units, levels ascending; ``true`` is ``[n_samples, pred_len]``.

        Records, in the same length-``pred_len`` layout as every other metric:

          * ``{prefix}_coverage{NN}`` - share of observations inside the outer
            interval, where NN is the nominal level (q10-q90 -> 80). A well
            calibrated model sits near NN/100; below means over-confident.
          * ``{prefix}_interval_width`` - mean width of that interval, in
            meters of GWL. Coverage is only meaningful read together with it:
            an arbitrarily wide band trivially achieves nominal coverage.
          * ``{prefix}_pinball`` - the training objective itself, as a skill
            score comparable across models.
          * ``{prefix}_quantile_crossing`` - share of adjacent level pairs out
            of order. Quantile regression does not enforce monotonicity, so a
            nonzero value on a converged model is a real finding, not a bug.

        As with the other recorders, per-well entries and holdout/seen splits
        are added when the dataset exposes locations - the holdout split is the
        interesting one here, since it shows whether calibration survives
        transfer to wells the model never saw.
        """
        if band is None:
            return

        # Each entry maps (true, band) -> a length-pred_len series, so the same
        # definitions serve the pooled, per-well and holdout/seen passes below.
        # The outer levels (band[..., 0] / band[..., -1]) bound the interval.
        nominal = int(round((quantiles[-1] - quantiles[0]) * 100))
        series = {
            f"coverage{nominal}": lambda t, b: coverage_series(t, b[..., 0], b[..., -1]),
            "interval_width": lambda t, b: interval_width_series(b[..., 0], b[..., -1]),
            "pinball": lambda t, b: pinball_series(t, b, quantiles),
            "quantile_crossing": lambda t, b: quantile_crossing_series(b),
        }

        def _add(key, value):
            metric_dict[key] = value
            if agg_keys is not None:
                agg_keys.add(key)

        for name, fn in series.items():
            _add(f"{prefix}_{name}", fn(true, band))

        has_locations = (
            per_location
            and hasattr(dataset, "cutoffs")
            and hasattr(dataset, "mw_list")
        )
        if not has_locations:
            return

        holdout_wells = getattr(dataset, "holdout_wells", None) or set()
        holdout_slices, seen_slices = [], []
        last = 0
        for cut_off, mw_id in zip(dataset.cutoffs[1:], dataset.mw_list, strict=False):
            sl = slice(last, cut_off)
            for name, fn in series.items():
                metric_dict[f"{prefix}_{name}_{mw_id}"] = fn(true[sl], band[sl])
            (holdout_slices if mw_id in holdout_wells else seen_slices).append(sl)
            last = cut_off

        if not holdout_wells:
            return
        for split, slices in (("holdout", holdout_slices), ("seen", seen_slices)):
            if not slices:
                continue
            # Pool the split's samples, so coverage is over observations rather
            # than an average of per-well coverages (wells contribute unequal
            # numbers of windows).
            idx = torch.cat([torch.arange(s.start, s.stop) for s in slices])
            for name, fn in series.items():
                _add(f"{prefix}_{split}_{name}", fn(true[idx], band[idx]))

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

    def _resolve_real_forecast_dataset(self, args):
        """Build (or fetch) the real-forecast test set if applicable.

        Defers to ``self.real_forecast_factory`` when given. Otherwise
        falls back to ``args.dataset_mode`` + ``args._dataset_modes``
        (a mode-name -> class registry the training script may attach).
        Returns ``None`` for forecast-mode runs or when no mapping exists.
        """
        # A run with use_forecasts=False has nothing to compare here. Since
        # Dataset_GEMS_Forecast gained windows-only mode, building the forecast
        # set no longer RAISES for such a run -- it succeeds, and the callback
        # then holds a second full copy of the source alongside the training
        # datamodule. On the combined (DK+GER) sources that is what got the
        # process OOM-killed in on_fit_end, after training had finished.
        #
        # Skipping is also the correct result, not just the cheap one: with no
        # forecast input every ensemble member predicts an identical
        # trajectory, so realfc_test_* would equal perfectfc_test_* and equal
        # the plain test_* pass up to the choice of origins, and the envelope
        # coverage would be degenerate. The per-horizon curve these runs DO
        # need comes from poster/eval_batch.py afterwards, which builds the set
        # on its own without a training dataset resident.
        if not getattr(args, "use_forecasts", True):
            print("[GemsGerCallback] use_forecasts=False: skipping the "
                  "real-forecast and perfect-foresight passes (every member "
                  "would predict the same trajectory). Use "
                  "poster/eval_batch.py for the per-horizon curve.")
            return None

        if self.real_forecast_factory is not None:
            return self.real_forecast_factory(args)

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
        # Reload the best checkpoint (not the in-memory last-epoch weights) and
        # score it. The heavy lifting lives in ``evaluate`` so the same pass can
        # be re-run post-hoc on a saved run (see gwl-eval-trial).
        eval_trainer = self._build_eval_trainer(trainer)
        model = self._load_model_from_disk(trainer, pl_module)
        self.evaluate(
            model, trainer.datamodule,
            eval_trainer=eval_trainer,
            log_dir=trainer.logger.log_dir,
            logger=trainer.logger,
        )

    def evaluate(self, model, datamodule, *, eval_trainer, log_dir=None, logger=None):
        """Predict-and-score ``model`` on ``datamodule`` and record the usual
        metric set. Shared by ``on_fit_end`` and post-hoc evaluation of a saved
        run, so a lean HPO trial can be re-scored fully afterwards.

        Writes ``metrics.parquet`` under ``log_dir`` (when given) and logs the
        aggregate metrics to ``logger`` (when given). Returns ``metric_dict``;
        also stored on ``self.metric_dict``.
        """
        model.eval()
        feat = datamodule.hparams.get("features")
        if feat not in ("MS", "S"):
            raise ValueError("features must be MS or S")

        target_idx = self._target_scalar_index(model)
        pred_len = model.hparams.pred_len

        # Quantile (pinball) runs: ask the module for the full band alongside
        # the median. Point runs leave this off and every path below sees
        # band=None, so the two loss arms share one code path.
        quantiles = getattr(model, "quantiles", None)
        if quantiles is not None:
            model.set_return_quantiles(True)

        metric_dict = {}
        agg_keys = set()
        all_loaders = {
            "train": datamodule.predict_dataloader(),
            "val": datamodule.val_dataloader(),
            "test": datamodule.test_dataloader(),
        }
        for subset_name in self.eval_subsets:
            dataloader = all_loaders[subset_name]
            pred, true, band = self._predict(eval_trainer, model, dataloader)
            # LightningModule_GEMS returns per-well z-scored values; undo
            # the scaling here so metrics are in the target's real units.
            pred, true, band = self._unscale_per_well(
                pred, true, dataloader.dataset, target_idx, band=band
            )
            per_loc = self.per_location and subset_name in self.per_location_subsets
            self._record_metrics(
                metric_dict, prefix=subset_name,
                pred=pred, true=true, dataset=dataloader.dataset,
                per_location=per_loc,
                agg_keys=agg_keys,
            )
            self._record_quantile_metrics(
                metric_dict, prefix=subset_name,
                band=band, true=true, dataset=dataloader.dataset,
                quantiles=quantiles, per_location=per_loc,
                agg_keys=agg_keys,
            )

        # Optional second pass: evaluate the trained model on the real-
        # ECMWF-forecast counterpart of the same source.
        real_test_set = self._resolve_real_forecast_dataset(datamodule.args)
        if real_test_set is not None and len(real_test_set) > 0:
            args = datamodule.args
            real_loader = DataLoader(
                real_test_set,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=getattr(args, "num_workers", 0),
            )
            print(f"[GemsGerCallback] running real-forecast eval (n={len(real_test_set)})")
            pred, true, band = self._predict(eval_trainer, model, real_loader)
            pred, true, band = self._unscale_per_well(
                pred, true, real_test_set, target_idx, band=band
            )
            self._record_metrics(
                metric_dict, prefix="realfc_test",
                pred=pred, true=true, dataset=real_test_set,
                per_location=True,
                agg_keys=agg_keys,
            )
            # Model uncertainty on the real-forecast set. Read alongside
            # realfc_test_in_envelope below: the envelope is the spread of the
            # ECMWF *weather* ensemble propagated through the model, whereas
            # these are the model's own predictive intervals at a fixed
            # forecast. Together they separate the two error sources.
            self._record_quantile_metrics(
                metric_dict, prefix="realfc_test",
                band=band, true=true, dataset=real_test_set,
                quantiles=quantiles, per_location=True,
                agg_keys=agg_keys,
            )
            # Ensemble-envelope coverage, reusing the predictions just computed
            # (members are matched back by well/origin, no second pass).
            self._record_envelope_metrics(
                metric_dict, prefix="realfc_test",
                pred=pred, true=true, dataset=real_test_set,
                pred_len=pred_len,
                agg_keys=agg_keys,
            )

            # Third pass: the SAME issuance-anchored windows with the perfect
            # shift-mode weather (members collapsed - no injection means all
            # members are identical). realfc_test vs perfectfc_test therefore
            # differ ONLY in forecast quality; no envelope (single member).
            perfect_set = real_test_set.perfect_view()
            perfect_loader = DataLoader(
                perfect_set,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=getattr(args, "num_workers", 0),
            )
            print(f"[GemsGerCallback] running perfect-forecast eval (n={len(perfect_set)})")
            pred, true, band = self._predict(eval_trainer, model, perfect_loader)
            pred, true, band = self._unscale_per_well(
                pred, true, perfect_set, target_idx, band=band
            )
            self._record_metrics(
                metric_dict, prefix="perfectfc_test",
                pred=pred, true=true, dataset=perfect_set,
                per_location=True,
                agg_keys=agg_keys,
            )
            self._record_quantile_metrics(
                metric_dict, prefix="perfectfc_test",
                band=band, true=true, dataset=perfect_set,
                quantiles=quantiles, per_location=True,
                agg_keys=agg_keys,
            )

        self._save_metrics(metric_dict, agg_keys, pred_len, log_dir, logger)
        self.metric_dict = metric_dict
        return metric_dict

    @staticmethod
    def _save_metrics(metric_dict, agg_keys, pred_len, log_dir, logger):
        """Dump every metric as one columnar parquet table (rows = horizon
        step, cols = metric key) and push only the aggregate metrics to the
        logger. metric_dict has ~32k keys (per-location entries dominate), so
        per-key TensorBoard scalars would be a tag explosion TB handles poorly;
        parquet is orders of magnitude faster to write and read back."""
        print("Saving metrics")
        df = pd.DataFrame(
            {
                k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                for k, v in metric_dict.items()
            }
        )
        df.index = range(1, pred_len + 1)
        df.index.name = "horizon"

        if log_dir is not None:
            out = Path(log_dir) / "metrics.parquet"
            df.to_parquet(out)
            print(f"Saved {df.shape[1]} metrics x {df.shape[0]} horizons -> {out}")

        if logger is not None:
            for i in range(pred_len):
                logger.log_metrics(
                    {k: metric_dict[k][i].item() for k in agg_keys}, step=i + 1
                )
