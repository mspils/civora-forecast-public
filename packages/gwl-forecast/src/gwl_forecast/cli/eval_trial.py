#!/usr/bin/env python
"""Post-hoc full evaluation of a trained run / the best Optuna trial.

HPO trials run lean (val-only, no per-well test / real-forecast pass), so the
final metric set isn't computed during the study. This re-runs the *full*
``GemsGerCallback`` pipeline on a saved checkpoint - train/val/test +
per-location + holdout/seen splits + real-forecast envelope coverage - and
writes ``metrics.parquet`` into the run dir, exactly as a normal training run
would. No retraining: the best checkpoint is reloaded and only scored.

    # best trial of a study
    gwl-eval-trial --study hyper_ger --storage sqlite:///logs/optuna/optuna_main.db
    # a specific run directory
    gwl-eval-trial --run-dir logs/hyper/gemsdk_ger/dynamic/version_3
    # a specific trial number, on a given GPU
    gwl-eval-trial --study hyper_ger --trial 12 --device cuda:1

Importable too: ``evaluate_run(run_dir, device=...)`` returns the metric_dict
(and writes the parquet), e.g. for use from a notebook.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import lightning.pytorch as pl
import torch
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.utils.tools import load_model_settings

from gwl_forecast.callbacks import GemsGerCallback
from gwl_forecast.data import DATASET_MODES, make_real_forecast_factory
from gwl_forecast.module import LightningModule_GEMS


def _resolve_mode(args) -> str:
    """The dataset_mode the run was trained with - prefer the saved value,
    else infer from the saved ``args.data`` class name (DK / GER / combined)."""
    mode = getattr(args, "dataset_mode", None)
    if mode in DATASET_MODES:
        return mode
    name = str(getattr(args, "data", ""))
    has_dk, has_ger = "DK" in name, "GER" in name
    if has_dk and has_ger:
        return "combined"
    if has_ger:
        return "ger"
    return "dk"


def _accelerator_devices(device: str | None):
    """Map a device string to (accelerator, devices, resolved_device)."""
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        idx = int(device.split(":")[1]) if ":" in device else 0
        return "gpu", [idx], device
    return "cpu", 1, "cpu"


def evaluate_run(run_dir, device: str | None = None,
                 eval_subsets=("train", "val", "test"),
                 per_location_subsets=("train", "val", "test"),
                 real_forecast=True, write=True):
    """Reload the best checkpoint in ``run_dir`` and score it with the full
    ``GemsGerCallback`` pipeline. Unlike a training run (which only breaks the
    test subset down per well), this computes the per-well / holdout-seen
    breakdown for every subset in ``per_location_subsets`` - train and val
    included by default. Returns the metric_dict; writes ``metrics.parquet``
    into ``run_dir`` when ``write`` is True."""
    run_dir = Path(run_dir)
    accelerator, devices, device = _accelerator_devices(device)

    # Shift-mode datamodule (train fits the per-well scalers onto args; the
    # real-forecast set reads them back), rebuilt exactly as in training.
    settings = load_model_settings(run_dir, device)
    mode = _resolve_mode(settings)
    datamodule = CustomDataModule.from_disk(
        run_dir,dataset_class=DATASET_MODES[mode]
    )

    model = LightningModule_GEMS.from_disk(run_dir, device=device)
    eval_trainer = pl.Trainer(logger=False, accelerator=accelerator, devices=devices)

    factory = make_real_forecast_factory(mode) if real_forecast else None
    cb = GemsGerCallback(
        real_forecast_factory=factory,
        eval_subsets=eval_subsets,
        per_location=True,
        per_location_subsets=per_location_subsets,
    )
    return cb.evaluate(
        model, datamodule,
        eval_trainer=eval_trainer,
        log_dir=run_dir if write else None,
    )


def _run_dir_from_study(storage, study_name, trial_number):
    import optuna
    study = optuna.load_study(study_name=study_name, storage=storage)
    trial = study.best_trial if trial_number is None else study.trials[trial_number]
    run_dir = trial.user_attrs.get("model_path")
    if run_dir is None:
        raise SystemExit(
            f"trial {trial.number} has no 'model_path' user attr - was it pruned "
            "before fit finished?"
        )
    print(f"[eval_trial] study={study_name} trial={trial.number} "
          f"value={trial.value} -> {run_dir}")
    return run_dir


def parse_args():
    p = argparse.ArgumentParser(description="Full post-hoc eval of a run / best trial")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="Run directory (holds checkpoints/)")
    src.add_argument("--study", type=str, help="Optuna study name (uses its best trial)")
    p.add_argument("--storage", type=str, default="sqlite:///logs/optuna/optuna_main.db",
                   help="Optuna storage (only with --study)")
    p.add_argument("--trial", type=int, default=None,
                   help="Trial number to eval instead of the best (only with --study)")
    p.add_argument("--device", type=str, default=None, help="e.g. cuda:0 / cpu")
    p.add_argument("--no-real-forecast", action="store_true",
                   help="Skip the real-ECMWF-forecast pass")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    run_dir = args.run_dir or _run_dir_from_study(args.storage, args.study, args.trial)
    metrics = evaluate_run(
        run_dir, device=args.device, real_forecast=not args.no_real_forecast,
    )
    # Quick glance at the headline aggregates (mean over horizon).
    print("\n=== aggregate metrics (mean over horizon) ===")
    for k in sorted(metrics):
        if "_MW_" in k or "_DK_" in k:   # skip per-well entries
            continue
        v = metrics[k]
        mean = float(v.mean()) if hasattr(v, "mean") else v
        print(f"  {k:32} {mean:.4f}")


if __name__ == "__main__":
    main()
