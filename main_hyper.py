"""Hyperparameter optimization entrypoint using Optuna.

Usage example:
  python main_hyper.py --yaml configs/comb_exp1/autoformer.yaml --trials 20

The yaml should contain a `defaults` section and optionally `combinations` section
(similar to main_yaml.py). If combinations are provided, separate studies will be created
for each (data_path, model) combination.
"""
import argparse
from pathlib import Path
import yaml
import optuna
import torch
from lightning.pytorch.callbacks import TQDMProgressBar, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch import Trainer, seed_everything

from forecastlib.utils.tools import ConfigTracker, setup_gpu_args, parse_yaml_combinations, group_configs_by_data_and_model
from forecastlib.data_provider.data_module import CustomDataModule

from dataset import DATASET_MODES, make_real_forecast_factory, sample_holdout
from callbacks import GemsGerCallback
from lightning_module import LightningModule_GEMS

MONITOR = "val_loss"
PREFERED_GPU = 0


def mode_tag(cfg):
    """log_dir / study tag, mirroring gemsdk_main: the dataset_mode name for
    combined sources (where data_path isn't a meaningful identifier), else
    the data_path stem. Keeps HPO and training logs under the same layout."""
    mode = cfg.get("dataset_mode", "dk")
    if mode.startswith("combined"):
        return mode
    data_path = cfg.get("data_path")
    return data_path.split(".")[0] if data_path else mode

def get_model_specific_search_space(trial, model_name, base_config):
    """
    Returns model-specific hyperparameter search space.

    Args:
        trial: Optuna trial object
        model_name: str, name of the model architecture
        base_config: dict, base configuration

    Returns:
        dict with model-specific hyperparameter suggestions
    """
    config = {}

    # Common hyperparameters for all models
    config['learning_rate'] = trial.suggest_loguniform('learning_rate', 1e-5, 1e-3)
    #config['batch_size'] = int(trial.suggest_categorical('batch_size', [128, 256]))
    config['dropout'] = trial.suggest_uniform('dropout', 0.0, 0.5)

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
        config['d_model'] = int(trial.suggest_categorical('d_model', [64, 128, 256, 512]))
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
        temp = base_config["seq_len"]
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

    # Differencing parameter (model-independent)
    if 'diff' not in config:
        config['diff'] = trial.suggest_categorical('diff', [True, False])

    return config


def parse_args():
    parser = argparse.ArgumentParser(description='Hyperparameter optimization with Optuna')
    parser.add_argument('--yaml', type=Path, required=True, help='Path to yaml with minimal defaults')
    parser.add_argument('--trials', type=int, default=20, help='Number of Optuna trials')
    parser.add_argument('--storage', type=str, default="sqlite:///logs/optuna/optuna_main.db", help='Optuna storage (e.g. sqlite:///example.db)')
    #parser.add_argument('--study-name', type=str, default='hyper_study', help='Optuna study name')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--skip', type=int, default=0, help='How many dataset/model combinations to skip')
    return parser.parse_args()


def objective(trial, base_config, args):
    # Copy base config and sample hyperparameters
    config = base_config.copy()

    # Get model-specific hyperparameter search space
    model_name = config.get('model', 'LSTM')
    hyperparams = get_model_specific_search_space(trial, model_name, config)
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
    callbacks = [checkpoint_cb,
                 EarlyStopping(monitor=MONITOR, mode='min', patience=config.patience),
                 TQDMProgressBar(refresh_rate=20, process_position=0),
                 my_callback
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

    # Check if yaml has combinations section (like main_yaml.py)
    if 'combinations' in full:
        # Parse all combinations and group by (data_path, model)
        all_configs = parse_yaml_combinations(args.yaml)
        grouped_configs = group_configs_by_data_and_model(all_configs)

        print(f"Found {len(grouped_configs)} unique (data_path, model) combinations")

        # Create and optimize a separate study for each (data_path, model) pair
        i = 0

        for (data_path, model), configs in grouped_configs.items():
            i+=1
            if i <= args.skip:
                pass
            else:
                # Use first config as base for this group
                group_config = base_config.copy()
                group_config.update(configs[0])#TODO why 0?
                tag = mode_tag(group_config)
                group_config["log_dir"] = Path(group_config["log_dir"]) / tag / group_config["model"]


                # Create study name based on the source tag and model
                study_name = f"hyper_{tag.replace('.', '_').replace('/', '_')}_{model}"
                print(f"\n=== Optimizing {study_name} ===")

                # Create study for this specific combination
                study = optuna.create_study(
                    direction='minimize',
                    study_name=study_name,
                    storage=args.storage,
                    load_if_exists=True,
                    sampler=optuna.samplers.TPESampler(seed=args.seed),
                    pruner=optuna.pruners.MedianPruner()
                )

                # Wrap objective to pass this group's config
                func = lambda trial, cfg=group_config: objective(trial, cfg, args)

                # Optimize
                study.optimize(func, n_trials=args.trials)

                # Print best result for this study
                best = study.best_trial
                print(f'Best trial: {best.number}, value: {best.value}')
                print('Params:')

    else:
        # Single study mode (backward compatible with original behavior)
        base_config["log_dir"] = str(Path(base_config["log_dir"]) / mode_tag(base_config))
        study_name = base_config.get("study_name", "default")
        print(f"=== Optimizing single study: {study_name} ===")

        study = optuna.create_study(
            direction='minimize',
            study_name=study_name,
            storage=args.storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=args.seed),
            pruner=optuna.pruners.MedianPruner()
        )

        # Wrap objective to pass fixed args
        func = lambda trial: objective(trial, base_config, args)

        study.optimize(func, n_trials=args.trials)

        best = study.best_trial
        print('Best trial:', best.number, ' value:', best.value)
        print('Params:')

if __name__ == '__main__':
    main()
