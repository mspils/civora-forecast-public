import argparse
from pathlib import Path

import torch
import yaml
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.utils.tools import parse_yaml_combinations, setup_gpu_args
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from tqdm import tqdm

from gwl_forecast.callbacks import GemsGerCallback
from gwl_forecast.data import DATASET_MODES, make_real_forecast_factory, sample_holdout
from gwl_forecast.module import LightningModule_GEMS

MONITOR = "val_loss"
PREFERED_GPU = 1

torch.set_float32_matmul_precision('high')


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train GEMS models defined by a yaml with defaults and combinations"
    )
    parser.add_argument(
        "--yaml", type=Path, required=True,
        help="Path to yaml file containing `defaults` and `combinations`",
    )
    parser.add_argument(
        "--skip", type=int, default=0,
        help="Skip the first n iterations, useful if training crashed",
    )
    parser.add_argument(
        "--gpu", type=int, default=PREFERED_GPU,
        help=f"CUDA device index to train on (default: {PREFERED_GPU}). Pin "
             "different indices to run several configs concurrently. Ignored "
             "when CUDA is unavailable.",
    )
    return parser.parse_args()


def main():
    parsed_args = parse_args()

    with open(parsed_args.yaml, "r", encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    org_config = full_config.get("defaults")
    # --gpu pins this whole invocation to one device, so several configs can
    # be launched concurrently on different cards. setup_gpu_args writes
    # devices/accelerator/device into the config; the yaml never carries them.
    setup_gpu_args(org_config, prefered_gpu=parsed_args.gpu)

    combinations = parse_yaml_combinations(parsed_args.yaml)

    i = 0
    for c in tqdm(combinations):
        i += 1
        if i <= parsed_args.skip:
            continue

        seed_everything(43, workers=True)
        for _ in range(org_config["itr"]):
            config = org_config.copy()
            config.update(c)

            mode = config.get("dataset_mode", "dk")
            if mode not in DATASET_MODES:
                raise ValueError(
                    f"Unknown dataset_mode={mode!r}; pick one of {list(DATASET_MODES)}"
                )
            config["data"] = DATASET_MODES[mode]

            # log_dir tag: data_path for single-source modes, the mode name
            # for combined (where data_path isn't a meaningful identifier).
            tag = mode if mode == "combined" else config["data_path"].split(".")[0]
            config["log_dir"] = f"{config['log_dir']}/{tag}"

            callbacks = [
                ModelCheckpoint(save_top_k=1, monitor=MONITOR, save_weights_only=True),
                EarlyStopping(monitor=MONITOR, mode="min", patience=config["patience"]),
                # GemsGerCallback writes per-location test metrics under
                # ``test_<metric>_<ts_id>``. With ``real_forecast_factory``
                # set, it also runs the real-forecast counterpart and logs
                # ``realfc_test_<metric>[_<ts_id>]`` so models trained on
                # shift-mode synthetic forecasts can be compared 1:1 with
                # their real-forecast performance.
                GemsGerCallback(
                    real_forecast_factory=make_real_forecast_factory(mode, DATASET_MODES),
                ),
            ]

            # Held-out wells stand in for newly-instrumented locations.
            # Fraction + seed are config-driven so the SAME wells are held
            # out across every variant (seq_len sweep, zero-shot vs
            # fine-tune) for a fair comparison; both default to the previous
            # hardcoded values. ``holdout_history_days`` (read by the
            # dataset off args) optionally fits their scaler / forecast
            # origins to only the first N days, matching a recently-installed
            # sensor.
            config["holdout_wells"] = sample_holdout(config)

            data_module = CustomDataModule(config)
            data_module.setup(stage="fit")
            config = data_module.infer_args()

            lightning_module = LightningModule_GEMS(config)

            logger = TensorBoardLogger(config["log_dir"], default_hp_metric=True)

            trainer = Trainer(
                logger=logger,
                accelerator=config["accelerator"],
                devices=config["devices"],
                callbacks=callbacks,
                max_epochs=config["train_epochs"],
                log_every_n_steps=10,
                deterministic=False,
            )
            trainer.fit(lightning_module, data_module)

            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
