import argparse
from pathlib import Path

import torch
import yaml
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import Dataset
from tqdm import tqdm

from dataset import Dataset_GEMS, Dataset_GEMS_Combined, Dataset_GEMS_Forecast, random_holdout_wells
from forecastlib.data_provider.data_module import CustomDataModule
from callbacks import GemsGerCallback
from forecastlib.utils.tools import ConfigTracker, parse_yaml_combinations, setup_gpu_args
from lightning_module import LightningModule_GEMS

MONITOR = "val_loss"
PREFERED_GPU = 2


# ---------------------------------------------------------------------------
# Per-source defaults. Each dict is the fixed bundle of source-specific
# kwargs (file pattern, static schema, evap/precip column names, coordinate
# handling) that distinguish gems-dk from gems-ger.
# ---------------------------------------------------------------------------
# Canonical dynamic-column names used internally after the per-source
# rename. DK and GER ship the same physical quantities under different
# header names; mapping both into a common vocabulary lets the same
# `dynamic_cols` list / model architecture work on either source.
#
# (Canonical names roughly follow CF / CMIP6 short names: tas/tasmax/
# tasmin for temperature, pr for precipitation, hurs for relative
# humidity, sf/sm/sdwe for snowfall/melt/depth, sro/ssro for runoff.)
_DK_RENAME = {
    "2m_temperature_max":               "tasmax",
    "2m_temperature_mean":              "tas",
    "2m_temperature_min":               "tasmin",
    "total_precipitation_sum":          "pr",
    "relative_humidity_mean":           "hurs",
    "evaporation_sum":                  "evap_act",   # ERA5 'e' = actual evap
    "potential_evaporation_sum":        "evap_pot",
    "volumetric_soil_water_layer_1_mean": "soil_moist",
    "soil_temperature_level_1_mean":    "soil_temp",
    "snowfall_sum":                     "sf",
    "snowmelt_sum":                     "sm",
    "snow_depth_mean":                  "sdwe",
    "runoff_sum":                       "sro",
    "sub_surface_runoff_sum":           "ssro",
    # DK-only: surface_runoff_sum (no GER counterpart, leave un-renamed).
}

_GER_RENAME = {
    "HYRAS_tasmax":      "tasmax",
    "HYRAS_tas":         "tas",
    "HYRAS_tasmin":      "tasmin",
    "HYRAS_pr":          "pr",
    "HYRAS_hurs":        "hurs",
    "DWD_evapo_r":       "evap_act",
    "DWD_evapo_p":       "evap_pot",
    "DWD_evapo_fao":     "evap_ref",   # GER-only (FAO reference evap)
    "DWD_soil_moist":    "soil_moist",
    "DWD_soil_temp5cm":  "soil_temp",
    "ERA5_sm":           "sm",
    "ERA5_sf":           "sf",
    "ERA5_sdwe":         "sdwe",
    "ERA5_sro":          "sro",
    "ERA5_ssro":         "ssro",
}

# Accumulated (= sum when resampling) canonical columns. evap_ref is in
# the list too even though it's only present in GER; it's silently
# ignored on the DK side.
_ACCUMULATED_CANONICAL = [
    "pr", "evap_act", "evap_pot", "evap_ref",
    "sf", "sm", "sro", "ssro",
]

_DK_KW = dict(
    static_filename="static/static_features_dk.csv",
    static_id_col="ts_id", id_prefix="DK_",
    file_pattern="DK_*.csv",
    rename=_DK_RENAME,
    evap_col="evap_act",         # canonical names (post-rename)
    precip_col="pr",
    coord_cols=("lon", "lat"),
    coord_crs="EPSG:4326",
    accumulated_cols=_ACCUMULATED_CANONICAL,
)

_GER_KW = dict(
    static_filename="static/static_features_MW_1toMW_3207.csv",
    static_id_col="MW_ID", id_prefix="MW_",
    file_pattern="MW_*.csv",
    rename=_GER_RENAME,
    evap_col="evap_act",         # canonical (= GER DWD_evapo_r)
    precip_col="pr",             # canonical (= GER HYRAS_pr)
    coord_cols=("Easting (EPSG:3035)", "Northing (EPSG:3035)"),
    coord_crs="EPSG:3035",
    accumulated_cols=_ACCUMULATED_CANONICAL,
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
    min_length = getattr(args, "min_length", None)
    if min_length is not None:
        extra["min_length"] = min_length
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


def _build_combined_sources(args):
    """Construct the (DK, GER) source-config dicts for Dataset_GEMS_Combined.

    Roots/data paths come from yaml (``gems_dk_root`` / ``gems_ger_root`` /
    ``gems_dk_data`` / ``gems_ger_data``). The fixed per-source schema
    (file pattern, evap/precip col names, coord CRS, accumulated cols)
    comes from the ``_DK_KW`` / ``_GER_KW`` bundles defined above. Per-
    source ``dynamic_cols`` come from ``dynamic_cols_dk`` / ``dynamic_cols_ger``
    on yaml; both must give the same final column count so seq_x has a
    uniform width across batches.
    """
    dk_root = getattr(args, "gems_dk_root", "dataset/denmark_data")
    ger_root = getattr(args, "gems_ger_root", "dataset/GEMS-GER_data")
    dk_data = getattr(args, "gems_dk_data", "dynamic")
    ger_data = getattr(args, "gems_ger_data", "dynamic")

    dk_src = dict(_DK_KW, root_path=dk_root, data_path=dk_data,
                  dynamic_cols=getattr(args, "dynamic_cols_dk", None))
    ger_src = dict(_GER_KW, root_path=ger_root, data_path=ger_data,
                   dynamic_cols=getattr(args, "dynamic_cols_ger", None))
    return [dk_src, ger_src]


def _shared_combined_kwargs(args):
    """Globally-shared kwargs (resample, ext_forecast_length, wells) routed
    via the args object to the joint dataset constructor."""
    extra = dict(ext_forecast_length=getattr(args, "ext_forecast_length", 7))
    resample = getattr(args, "resample", None)
    if resample is not None:
        extra["resample"] = resample
    wells = getattr(args, "wells", None)
    if wells is not None:
        extra["wells"] = wells
    min_length = getattr(args, "min_length", None)
    if min_length is not None:
        extra["min_length"] = min_length
    return extra


class _Dataset_GEMS_DK_GER:
    """Joint DK + GER training (no real forecasts). Categorical encoders
    and the static scaler are fit on the union of both sources."""

    def __new__(cls, *, args, **kw):
        sources = _build_combined_sources(args)
        return Dataset_GEMS_Combined(
            args, sources=sources, **{**_shared_combined_kwargs(args), **kw}
        )


class _Dataset_GEMS_DK_GER_Forecast:
    """Joint DK + GER with real ECMWF forecasts on val/test only.

    Train uses shift-mode (so GER's pre-2013 history still contributes to
    scaler fitting and to the trained model); val/test use real per-(R, m)
    forecasts. Categorical encoders / static scaler are fit jointly in
    both halves.
    """

    def __new__(cls, *, args, flag, **kw):
        sources = _build_combined_sources(args)
        shared = _shared_combined_kwargs(args)
        if flag == "train":
            return Dataset_GEMS_Combined(args, sources=sources, flag=flag, **{**shared, **kw})
        forecast_dir = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        return Dataset_GEMS_Forecast(
            args, sources=sources, forecast_dir=forecast_dir, flag=flag,
            **{**shared, **kw},
        )


_DATASET_MODES = {
    "dk": _Dataset_GEMS_DK,
    "ger": _Dataset_GEMS_GER,
    "dk_forecast": _Dataset_GEMS_DK_Forecast,
    "ger_forecast": _Dataset_GEMS_GER_Forecast,
    "combined": _Dataset_GEMS_DK_GER,
    "combined_forecast": _Dataset_GEMS_DK_GER_Forecast,
}


def _make_real_forecast_factory(synth_mode: str, dataset_modes: dict):
    """Build the ``real_forecast_factory`` argument for GemsGerCallback.

    Looks up the shift-mode -> real-ECMWF-forecast pairing for the current
    training run. Returns a callable that takes the (post-infer_args) args
    object and constructs a flag='test' instance of the real-forecast
    dataset, or ``None`` if the current run is already a forecast-mode
    one (then the callback's real-forecast pass is a no-op).
    """
    real_mode = GemsGerCallback.SHIFT_TO_REAL.get(synth_mode)
    if real_mode is None:
        return None
    cls = dataset_modes.get(real_mode)
    if cls is None:
        return None

    def factory(args):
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
            print(f"[real-forecast eval] failed to build {real_mode!r} test set: {e!r}")
            return None
    return factory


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
                # GemsGerCallback writes per-location test metrics under
                # ``test_<metric>_<ts_id>``. With ``real_forecast_factory``
                # set, it also runs the real-forecast counterpart and logs
                # ``realfc_test_<metric>[_<ts_id>]`` so models trained on
                # shift-mode synthetic forecasts can be compared 1:1 with
                # their real-forecast performance.
                GemsGerCallback(
                    real_forecast_factory=_make_real_forecast_factory(mode, _DATASET_MODES),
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
            holdout_fraction = config.get("holdout_fraction", 0.1)
            holdout_seed = config.get("holdout_seed", 42)
            dk_h = random_holdout_wells("static/static_features_dk.csv",
                             fraction=holdout_fraction, seed=holdout_seed,
                             root_path="dataset/denmark_data")
            #ger_h = random_holdout_wells("static/static_features_MW_1toMW_3207.csv",
            #                 fraction=0.05,
            #                 static_id_col="MW_ID", id_prefix="MW_",
            #                 root_path="dataset/GEMS-GER_data")
            config["holdout_wells"] = dk_h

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
