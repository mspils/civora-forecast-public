import argparse
from pathlib import Path

import torch
import yaml
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import Dataset
from tqdm import tqdm

from dataset import Dataset_GEMS, Dataset_GEMS_Combined, Dataset_GEMS_Forecast
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.models.LightningWrapper import CustomLightningModule, UncertaintyLightningModule
from forecastlib.utils.callbacks import GemsGerCallback
from forecastlib.utils.tools import ConfigTracker, parse_yaml_combinations, setup_gpu_args

MONITOR = "val_loss"
PREFERED_GPU = 2


# ---------------------------------------------------------------------------
# Per-source defaults. Each dict is the fixed bundle of source-specific
# kwargs (file pattern, static schema, evap/precip column names, coordinate
# handling) that distinguish gems-dk from gems-ger.
# ---------------------------------------------------------------------------
# gems-dk columns ending in "_sum" are accumulated (precip / evap / runoff /
# snow); "_mean" columns and the GWL target are means.
_DK_ACCUMULATED = [
    "evaporation_sum",
    "potential_evaporation_sum",
    "runoff_sum",
    "snowfall_sum",
    "snowmelt_sum",
    "sub_surface_runoff_sum",
    "surface_runoff_sum",
    "total_precipitation_sum",
]

# gems-ger: weekly-aggregation flags from the source data dictionary
# (HYRAS/DWD/ERA5-Land). Categories marked "sum" in the table.
_GER_ACCUMULATED = [
    "HYRAS_pr",
    "DWD_evapo_p",
    "DWD_evapo_r",
    "DWD_evapo_fao",
    "ERA5_sm",
    "ERA5_sf",
    "ERA5_ssro",
    "ERA5_sro",
]

_DK_KW = dict(
    static_filename="static/static_features_dk.csv",
    static_id_col="ts_id", id_prefix="DK_",
    file_pattern="DK_*.csv",
    evap_col="evaporation_sum",
    precip_col="total_precipitation_sum",
    coord_cols=("lon", "lat"),
    coord_crs="EPSG:4326",
    accumulated_cols=_DK_ACCUMULATED,
)

_GER_KW = dict(
    static_filename="static/static_features_MW_1toMW_3207.csv",
    static_id_col="MW_ID", id_prefix="MW_",
    file_pattern="MW_*.csv",
    evap_col="DWD_evapo_p",
    precip_col="HYRAS_pr",
    coord_cols=("Easting (EPSG:3035)", "Northing (EPSG:3035)"),
    coord_crs="EPSG:3035",
    accumulated_cols=_GER_ACCUMULATED,
)


def _shared_kwargs(args, source_dynamic_cols_attr=None):
    """Dataset_GEMS kwargs that come from yaml (with sane defaults)."""
    extra = dict(ext_forecast_length=getattr(args, "ext_forecast_length", 7))
    src_specific = getattr(args, source_dynamic_cols_attr, None) if source_dynamic_cols_attr else None
    dyn = src_specific if src_specific is not None else getattr(args, "dynamic_cols", None)
    if dyn is not None:
        extra["dynamic_cols"] = dyn
    # Optional resampling: yaml passes a pandas freq like "W" (auto-promoted to
    # Monday-anchored "W-MON" by Dataset_GEMS) or any explicit anchor.
    resample = getattr(args, "resample", None)
    if resample is not None:
        extra["resample"] = resample
    # Single- / few-well training: yaml gives a list of ts_ids like
    # ["DK_10"] or ["MW_1", "MW_42"]; all three splits use the same list.
    wells = getattr(args, "wells", None)
    if wells is not None:
        extra["wells"] = wells
    return extra


class _Dataset_GEMS_DK(Dataset_GEMS):
    """Dataset_GEMS pinned to the gems-dk source."""
    def __init__(self, *a, args, **kw):
        kw_dk = {**_DK_KW, **_shared_kwargs(args, "dynamic_cols_dk"), **kw}
        super().__init__(*a, args=args, **kw_dk)


class _Dataset_GEMS_GER(Dataset_GEMS):
    """Dataset_GEMS pinned to the gems-ger source."""
    def __init__(self, *a, args, **kw):
        kw_ger = {**_GER_KW, **_shared_kwargs(args, "dynamic_cols_ger"), **kw}
        super().__init__(*a, args=args, **kw_ger)


class _Dataset_GEMS_DK_Forecast(Dataset_GEMS_Forecast):
    """Real-ECMWF-forecast variant pinned to the gems-dk source."""
    def __init__(self, *a, args, **kw):
        kw_dk = {**_DK_KW, **_shared_kwargs(args, "dynamic_cols_dk")}
        kw_dk["forecast_dir"] = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        super().__init__(*a, args=args, **{**kw_dk, **kw})


class _Dataset_GEMS_GER_Forecast_Pure(Dataset_GEMS_Forecast):
    """Real-ECMWF-forecast on gems-ger for **all** splits (train/val/test).

    Generally unusable on its own: gems-ger data starts in 1991 and the
    forecast files start in 2013, so the train split (~70%) ends before
    forecast coverage and yields zero issuance-aligned windows. Use the
    ``ger_forecast`` mode (a mixed variant) instead unless you have a
    specific reason.
    """
    def __init__(self, *a, args, **kw):
        kw_ger = {**_GER_KW, **_shared_kwargs(args, "dynamic_cols_ger")}
        kw_ger["forecast_dir"] = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        super().__init__(*a, args=args, **{**kw_ger, **kw})


class _Dataset_GEMS_GER_Forecast:
    """Practical real-forecast mode for gems-ger.

    The forecast files only cover 2013+; with train_ratio ~0.7 the GER
    train split ends around 2014, so a strict forecast-window filter
    leaves no train data. This dispatcher uses shift-mode on the train
    split (so per-well scalers are fit on the full pre-2013 range too)
    and real forecasts on val/test (where forecast coverage is dense).
    """

    def __new__(cls, *a, args, flag, **kw):
        if flag == "train":
            return _Dataset_GEMS_GER(*a, args=args, flag=flag, **kw)
        return _Dataset_GEMS_GER_Forecast_Pure(*a, args=args, flag=flag, **kw)


class _Dataset_GEMS_DK_GER(Dataset):
    """Build DK + GER sub-datasets and concatenate them.

    Yaml supplies ``gems_dk_root`` / ``gems_dk_data`` and ``gems_ger_root``
    / ``gems_ger_data`` (the standard ``root_path``/``data_path`` keys are
    ignored in this mode). To keep the sub-datasets shape-compatible, set
    ``dynamic_cols_dk`` and ``dynamic_cols_ger`` in yaml to lists of the
    same length.

    ``_dk_cls`` / ``_ger_cls`` let subclasses swap in forecast-aware
    sub-dataset factories (see :class:`_Dataset_GEMS_DK_GER_Forecast`).
    """
    _dk_cls = _Dataset_GEMS_DK
    _ger_cls = _Dataset_GEMS_GER

    def __init__(self, args, root_path=None, data_path=None, **kw):
        dk_root = getattr(args, "gems_dk_root", "dataset/denmark_data")
        ger_root = getattr(args, "gems_ger_root", "dataset/GEMS-GER_data")
        dk_data = getattr(args, "gems_dk_data", "dynamic")
        ger_data = getattr(args, "gems_ger_data", "dynamic")

        ds_dk = self._dk_cls(args=args, root_path=dk_root, data_path=dk_data, **kw)
        ds_ger = self._ger_cls(args=args, root_path=ger_root, data_path=ger_data, **kw)
        self._impl = Dataset_GEMS_Combined(ds_dk, ds_ger)

        self.scaler = self._impl.scaler
        self.seq_len = self._impl.seq_len
        self.label_len = self._impl.label_len
        self.pred_len = self._impl.pred_len

    @property
    def data_x_raw(self):
        return self._impl.data_x_raw

    def __len__(self):
        return len(self._impl)

    def __getitem__(self, index):
        return self._impl[index]

    def inverse_transform(self, data):
        return data

    def get_pred_index(self):
        return []


class _Dataset_GEMS_DK_GER_Forecast(_Dataset_GEMS_DK_GER):
    """Combined DK + GER with real ECMWF forecasts on val/test.

    Train: shift-mode (DK + GER), so per-well scalers are fit on the full
    chronological range (GER pre-2013 included). Val/test: per-(R, m)
    real forecasts on both halves, restricted to issuance-aligned windows
    (Mondays only in weekly mode). The dispatcher classes for each source
    already select the right sub-class per ``flag``.
    """
    _dk_cls = _Dataset_GEMS_DK_Forecast
    _ger_cls = _Dataset_GEMS_GER_Forecast


_DATASET_MODES = {
    "dk": _Dataset_GEMS_DK,
    "ger": _Dataset_GEMS_GER,
    "dk_forecast": _Dataset_GEMS_DK_Forecast,
    "ger_forecast": _Dataset_GEMS_GER_Forecast,
    "combined": _Dataset_GEMS_DK_GER,
    "combined_forecast": _Dataset_GEMS_DK_GER_Forecast,
}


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
    return parser.parse_args()


def main():
    parsed_args = parse_args()

    with open(parsed_args.yaml, "r", encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    org_config = full_config.get("defaults")
    setup_gpu_args(org_config, prefered_gpu=PREFERED_GPU)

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
            if mode not in _DATASET_MODES:
                raise ValueError(
                    f"Unknown dataset_mode={mode!r}; pick one of {list(_DATASET_MODES)}"
                )
            config["data"] = _DATASET_MODES[mode]

            # log_dir tag: data_path for single-source modes, the mode name
            # for combined (where data_path isn't a meaningful identifier).
            tag = mode if mode == "combined" else config["data_path"].split(".")[0]
            config["log_dir"] = f"{config['log_dir']}/{tag}"

            callbacks = [
                ModelCheckpoint(save_top_k=1, monitor=MONITOR, save_weights_only=True),
                EarlyStopping(monitor=MONITOR, mode="min", patience=config["patience"]),
                GemsGerCallback(),
            ]

            data_module = CustomDataModule(config)
            data_module.setup(stage="fit")
            config = data_module.infer_args()

            if config["model"] == "LSTM_uncertain":
                lightning_module = UncertaintyLightningModule(config)
            else:
                lightning_module = CustomLightningModule(config)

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
