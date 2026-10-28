"""Hyperparameter optimization entrypoint using Optuna.

Usage example:
  gwl-hyper --yaml packages/gwl-forecast/configs/gemsdk_hyper_dk.yaml --trials 20

The yaml should contain a `defaults` section and optionally `combinations` section
(similar to main_yaml.py). If combinations are provided, separate studies will be created
for each (data_path, model) combination.
"""
import argparse
from pathlib import Path

import optuna
import torch
import yaml
from forecastlib.data_provider.data_module import CustomDataModule
from forecastlib.utils.tools import (
    ConfigTracker,
    parse_yaml_combinations,
    setup_gpu_args,
)
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
from optuna.integration import PyTorchLightningPruningCallback

from gwl_forecast.callbacks import GemsGerCallback
from gwl_forecast.data import DATASET_MODES, make_real_forecast_factory, sample_holdout
from gwl_forecast.module import LightningModule_GEMS

MONITOR = "val_loss"
PREFERED_GPU = 2


def mode_tag(cfg):
    """log_dir / study tag, mirroring gemsdk_main: the dataset_mode name for
    combined sources (where data_path isn't a meaningful identifier), else
    the data_path stem. Keeps HPO and training logs under the same layout."""
    mode = cfg.get("dataset_mode", "dk")
    if mode.startswith("combined"):
        return mode
    data_path = cfg.get("data_path")
    return data_path.split(".")[0] if data_path else mode


class _Namespaced:
    """Trial proxy that prefixes every suggested parameter name with the model
    name (e.g. ``Autoformer/d_model``).

    TPE builds its density for a parameter only from past trials that contain
    that parameter *name*, so namespacing keeps each model's identically-named
    but differently-meaning hyperparameters in separate densities - while the
    returned ``config`` still uses the bare names the model expects. Non-suggest
    attributes (report / should_prune / set_user_attr) pass straight through."""

    def __init__(self, trial, prefix):
        self._trial = trial
        self._prefix = prefix

    def __getattr__(self, attr):
        target = getattr(self._trial, attr)
        if attr.startswith("suggest_"):
            def wrapped(name, *a, **kw):
                return target(f"{self._prefix}/{name}", *a, **kw)
            return wrapped
        return target


def get_model_specific_search_space(trial, model_name, seq_len=None):
    """
    Returns model-specific hyperparameter search space.

    Args:
        trial: Optuna trial object
        model_name: str, name of the model architecture
        seq_len: int, encoder length - only needed to bound WPMixer's patch_len

    Returns:
        dict with model-specific hyperparameter suggestions
    """
    config = {}

    # Common hyperparameters for all models - kept *global* (un-namespaced) so
    # TPE pools their observations across every model: lr / dropout mean the
    # same thing everywhere.
    config['learning_rate'] = trial.suggest_loguniform('learning_rate', 1e-5, 1e-3)
    #config['batch_size'] = int(trial.suggest_categorical('batch_size', [128, 256]))
    config['dropout'] = trial.suggest_uniform('dropout', 0.0, 0.5)

    # Everything below is architecture-specific, so suggest it under a
    # per-model namespace (Autoformer/d_model vs LSTM/d_model, ...). One trial
    # only ever enters a single branch, so there's no name clash within a trial.
    trial = _Namespaced(trial, model_name)

    # Model-specific search spaces
    transformer_models = ['Transformer', 'Informer', 'Autoformer', 'FEDformer',
                         'Nonstationary_Transformer', 'Reformer', 'iTransformer']
    attention_models = transformer_models + ['PatchTST', 'CrossFormer', 'ETSformer',
                                            'TemporalFusionTransformer', 'TimeMixer', 'MICN']#, 'WPMixer']
    linear_models = ['DLinear', 'NLinear', 'LightTS', 'TSMixer']
    rnn_models = ['LSTM', 'LSTM_uncertain']


    if model_name == "SegRNN":
        config['seg_len'] = trial.suggest_categorical('seg_len', [48,96])

    if model_name == "Informer":
        config['distil'] = trial.suggest_categorical('distil', [True, False])

    if model_name == "ETSformer" or model_name == "TimeMixer" or model_name == "TimesNet":
        config['top_k'] = trial.suggest_categorical('top_k', [5,10,20])

    if model_name == "Nonstationary_Transformer":
        config['p_hidden_layers'] = int(trial.suggest_int('p_hidden_layers', 1, 3))
        config['p_hidden_dim'] = int(trial.suggest_categorical('p_hidden_dim', [64,128,256]))
        config['p_hidden_dims'] = config['p_hidden_layers'] * [config['p_hidden_dim']]

    if model_name == "FreTS":
        config['channel_independence'] = trial.suggest_categorical('channel_independence', ['0','1'])
    if model_name == "TimeMixer":
        config['channel_independence'] = trial.suggest_categorical('channel_independence', [True, False])

    if model_name == "TimesNet":
        config['num_kernels'] = trial.suggest_categorical('num_kernels', [6,12])
        config['d_model'] = int(trial.suggest_categorical('d_model', [8,16,32]))
        config['d_ff'] = int(trial.suggest_categorical('d_ff', [8,16,32]))

    elif model_name in transformer_models or model_name in attention_models:
        # Transformer-based models with attention
        config['d_model'] = int(trial.suggest_categorical('d_model', [64, 128, 256]))
        config['n_heads'] = int(trial.suggest_categorical('n_heads', [2, 4, 8]))
        config['e_layers'] = int(trial.suggest_int('e_layers', 1, 4))
        if model_name == "ETSformer":
            config['d_layers'] = config['e_layers']
        else:
            config['d_layers'] = int(trial.suggest_int('d_layers', 0, 3))
        config['d_ff'] = int(trial.suggest_categorical('d_ff', [512, 1024, 2048]))

    elif model_name in linear_models:
        # Linear models have simpler architecture
        config['d_model'] = int(trial.suggest_categorical('d_model', [16, 32, 64, 128]))
        # Linear models typically don't have layers parameter
        if model_name != 'LightTS':
            config['individual'] = trial.suggest_categorical('individual', [True, False])

    elif model_name in rnn_models:
        # RNN-based models
        config['d_model'] = int(trial.suggest_categorical('d_model', [32, 64, 128, 256]))
        config['num_layers'] = int(trial.suggest_int('num_layers', 1, 3))
        if model_name == 'LSTM':
            config['hidden_size'] = int(trial.suggest_categorical('hidden_size', [64, 128, 256]))
            config['bidirectional'] = trial.suggest_categorical('bidirectional', [True, False])
            if config["bidirectional"]:
                config["use_residual"] =False
            else:
                config['use_residual'] = trial.suggest_categorical("use_residual", [True, False])

            config['use_layernorm'] = trial.suggest_categorical("use_layernorm", [True, False])
            config['output_activation'] = trial.suggest_categorical('output_activation', ['sigmoid','tanh',None])#softmax also possible

    elif model_name == 'WPMixer':
        # WPMixer-specific hyperparameters
        #config['d_model'] = int(128)
        #config['tfactor'] = int(6)  # expansion factor for patch mixer
        #config['dfactor'] = int(6)  # expansion factor for embedding mixer
        #config['wavelet'] = trial.suggest_categorical('wavelet', ['db3'])#'db4', 'haar', 'sym2'])
        #config['level'] = int(3)  # decomposition level
        #config['patch_len'] = int(trial.suggest_categorical('patch_len', [48]))
        #config['patch_stride'] = int(trial.suggest_categorical('patch_stride', [8]))
        #config['no_decomposition'] = trial.suggest_categorical('no_decomposition', [False])


        config['d_model'] = trial.suggest_categorical('d_model', [64, 128, 256])
        config['tfactor'] = trial.suggest_int('tfactor', 3, 8)  # expansion factor for patch mixer
        config['dfactor'] = trial.suggest_int('dfactor', 3, 8)  # expansion factor for embedding mixer
        config['wavelet'] = trial.suggest_categorical('wavelet', ['db2','db3','bior3.1'])#'db4', 'haar', 'sym2'])
        config['level'] = int(trial.suggest_int('level', 1, 3))  # decomposition level
        temp = seq_len
#        self.patch_num = int((self.input_seq - self.patch_len) / self.patch_stride + 2) This part of WPMixer needs a restraint
        for _ in range(config['level']):
            temp = int(temp/2 +2)
        max_patch_len = temp-1
        config['patch_len'] = int(trial.suggest_int('patch_len',16,max_patch_len,16))
        config['patch_stride'] = int(trial.suggest_categorical('patch_stride', [4, 8, 16]))
        config['no_decomposition'] = trial.suggest_categorical('no_decomposition', [True, False])






    else:
        # Default fallback for unknown models
        config['d_model'] = int(trial.suggest_categorical('d_model', [16, 32, 64, 128, 256]))
        config['e_layers'] = int(trial.suggest_int('e_layers', 1, 3))
        config['d_layers'] = int(trial.suggest_int('d_layers', 0, 2))

    return config


def parse_args():
    parser = argparse.ArgumentParser(description='Hyperparameter optimization with Optuna')
    parser.add_argument('--yaml', type=Path, required=True, help='Path to yaml with minimal defaults')
    parser.add_argument('--trials', type=int, default=20, help='Number of Optuna trials')
    parser.add_argument('--storage', type=str, default="sqlite:///logs/optuna/optuna_main.db", help='Optuna storage (e.g. sqlite:///example.db)')
    #parser.add_argument('--study-name', type=str, default='hyper_study', help='Optuna study name')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    return parser.parse_args()


def objective(trial, base_config, args):
    # Copy base config and sample hyperparameters
    config = base_config.copy()

    # Let TPE pick the architecture from the allowed list, then sample that
    # model's (namespaced) hyperparameters. ``model`` is a global categorical
    # so its choice is optimised jointly across trials.
    allowed_models = config.get('models') or [config.get('model', 'LSTM')]
    model_name = trial.suggest_categorical('model', allowed_models)
    config['model'] = model_name
    hyperparams = get_model_specific_search_space(trial, model_name, config.get('seq_len'))
    config.update(hyperparams)


    # gems-dk dataset selection. dataset_mode (yaml) picks the source-pinned
    # dataset class; holdout wells stand in for newly-instrumented locations.
    # Done on the plain dict before ConfigTracker (which has no __setitem__).
    mode = config.get("dataset_mode", "dk")
    if mode not in DATASET_MODES:
        raise ValueError(
            f"Unknown dataset_mode={mode!r}; pick one of {list(DATASET_MODES)}"
        )
    config["data"] = DATASET_MODES[mode]
    config["holdout_wells"] = sample_holdout(config)

    config = ConfigTracker(config)

    # Setup callbacks. GemsGerCallback computes the (correctly per-well
    # unscaled) metrics this objective optimises on. By default HPO trials
    # run lean: only the validation subset is scored and the per-well test
    # breakdown / real-forecast pass are skipped. Set ``hpo_full_eval: true``
    # in yaml for the full train/val/test + per-location eval, and
    # ``eval_real_forecast: true`` to also run the real-forecast pass.
    checkpoint_cb = ModelCheckpoint(save_top_k=1, monitor=MONITOR, save_weights_only=True)
    full_eval = "hpo_full_eval" in config and config.hpo_full_eval
    factory = (make_real_forecast_factory(mode, DATASET_MODES)
               if ("eval_real_forecast" in config and config.eval_real_forecast) else None)
    my_callback = GemsGerCallback(
        real_forecast_factory=factory,
        eval_subsets=("train", "val", "test") if full_eval else ("val",),
        per_location=full_eval,
    )
    # Report MONITOR each validation epoch to the trial; the study-scoped
    # MedianPruner then compares this trajectory against *all* trials in the
    # study - i.e. across the other models too - and prunes hopeless ones.
    pruning_cb = PyTorchLightningPruningCallback(trial, monitor=MONITOR)
    callbacks = [checkpoint_cb,
                 EarlyStopping(monitor=MONITOR, mode='min', patience=config.patience),
                 TQDMProgressBar(refresh_rate=20, process_position=0),
                 my_callback,
                 pruning_cb,
                 ]

    # Build data module and infer args
    data_module = CustomDataModule(config)
    data_module.setup(stage='fit')
    config = data_module.infer_args()

    lightning_module = LightningModule_GEMS(config)

    logger = TensorBoardLogger(config.log_dir, default_hp_metric=True)

    trainer = Trainer(
        logger=logger,
        accelerator=config.accelerator,
        devices=config.devices,
        callbacks=callbacks,
        max_epochs=config.train_epochs,
        log_every_n_steps=10,
        deterministic=False,#Also because of WPMixer
    )

    # Fit
    trainer.fit(lightning_module, data_module)

    model_path = str(Path(trainer.log_dir).resolve())
    trial.set_user_attr("model_path", model_path)
    # GemsGerCallback exposes per-horizon train/val/test metrics keyed
    # ``{subset}_{metric}`` (length pred_len). Record a few representative
    # lead times, skipping any beyond this run's pred_len.
    metric_dict = my_callback.metric_dict
    pred_len = int(config.pred_len)
    for metric in ["val_nse", "val_mae"]:
        series = metric_dict.get(metric)
        if series is None:
            continue
        for i in (23, 47):
            if i < pred_len:
                trial.set_user_attr(f'{metric}_{i+1}', series[i].item())

    return metric_dict["val_mae"].mean().item()


def main():
    args = parse_args()

    with open(args.yaml, 'r', encoding='utf-8') as f:
        full = yaml.safe_load(f)

    base_config = full.get('defaults', {})
    # Minimal defaults for hyper script
    base_config.setdefault('log_dir', 'logs/hyper')
    base_config.setdefault('train_epochs', 10)
    base_config.setdefault('patience', 3)
    base_config.setdefault('accelerator', 'cuda' if torch.cuda.is_available() else 'cpu')
    base_config.setdefault('devices', [0] if torch.cuda.is_available() else None)

    setup_gpu_args(base_config,prefered_gpu=PREFERED_GPU)
    torch.set_float32_matmul_precision('high')

    #seed_everything(args.seed, workers=True)

    # One dataset per run -> a single study. TPE picks the architecture from the
    # allowed model list (yaml ``models:``; otherwise the distinct models a
    # ``combinations`` section enumerates; otherwise the single ``model``).
    allowed_models = base_config.get("models")
    if not allowed_models and "combinations" in full:
        allowed_models = []
        for cfg in parse_yaml_combinations(args.yaml):
            m = cfg.get("model")
            if m and m not in allowed_models:
                allowed_models.append(m)
    if not allowed_models:
        allowed_models = [base_config.get("model", "LSTM")]
    base_config["models"] = allowed_models

    tag = mode_tag(base_config)
    base_config["log_dir"] = str(Path(base_config["log_dir"]) / tag)
    study_name = base_config.get("study_name", f"hyper_{tag.replace('.', '_').replace('/', '_')}")
    print(f"=== Optimizing {study_name} | models={allowed_models} ===")

    study = optuna.create_study(
        direction='minimize',
        study_name=study_name,
        storage=args.storage,
        load_if_exists=True,
        # multivariate+group lets TPE model the conditional, per-model namespaced
        # search space jointly. The MedianPruner is study-scoped, so its
        # intermediate-value comparison pools all trials -> pruning across models.
        sampler=optuna.samplers.TPESampler(multivariate=True, group=True),#seed=args.seed
        pruner=optuna.pruners.MedianPruner(),
    )

    study.optimize(lambda trial: objective(trial, base_config, args), n_trials=args.trials)

    best = study.best_trial
    print('Best trial:', best.number, 'value:', best.value)
    print('Params:', best.params)


if __name__ == '__main__':
    main()
