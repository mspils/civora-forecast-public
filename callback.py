class GemsCallback(Callback):
    """Callback with 2 tasks
    First initialize all metrics and losses so that they are displayed in the tensorboard hyperparameter tab.
    After fitting the model metrics are calculated for each forecast horizon on the predict, val and test dataloaders
    provided by the used trainers DataModule.
    Each metric is also for the subset of samples that are defined as flood samples.

    METRICS ARE CALCULATED FOR THE FIRST MODEL CHECKPOINT FOUND!

    SHOULD ALWAYS BE THE LAST CALLBACK IN THE CALLBACK LIST. Uses predict, which overwrites some values in the trainer.

    Args:
        chosen_metrics (list, optional): list of metric names and functions.
            Defaults to ['mse', 'mae', 'kge', 'rmse', 'r2', 'nse', 'p10', 'p20','wape','conf50','conf10','conf05'].
        filter_dict (dict, optional): dict with names of filter to apply to the x,true,pred and a function taking these values and returning a mask.
            By default this is 'all', so no filter and rain_20' which checks if the sum of the second last column of x is >= 20, so heavyish rain.

    """

    # pylint: disable-next=dangerous-default-value
    def __init__(self, chosen_metrics=None) -> None:

        super().__init__()
        default_metrics = ["mae", "rmse", "r2", "nse", "bias"]
        # default_metrics = ['mse', 'mae', 'mape','r2']
        chosen_metrics = chosen_metrics or default_metrics
        self.chosen_metrics = mt.get_metric_dict(chosen_metrics)

    def on_train_start(self, trainer, pl_module) -> None:
        pl_module.logger.log_hyperparams(pl_module.hparams)

    def on_fit_end(self, trainer, pl_module) -> None:
        # This is necessary, because the trainer clears the callback_metrics after training
        # Technically i could look before, but logging them at the end is easier
        # metric_placeholder = trainer.callback_metrics.copy()

        train_loader = trainer.datamodule.predict_dataloader()
        val_loader = trainer.datamodule.val_dataloader()
        test_loader = trainer.datamodule.test_dataloader()

        trainer2 = pl.Trainer(
            # default_root_dir=self.log_dir,
            logger=False,
            accelerator=trainer.accelerator,
            devices=trainer.device_ids,
            callbacks=[TQDMProgressBar(refresh_rate=20)],
        )

        if isinstance(pl_module, CustomLightningModule):
            model = CustomLightningModule.from_disk(trainer.log_dir)
        elif isinstance(pl_module, EnsembleModule):
            model = EnsembleModule.from_disk(trainer.log_dir, pl_module.model_list)
        elif isinstance(pl_module, UncertaintyLightningModule):
            model = UncertaintyLightningModule.from_disk(trainer.log_dir)
        else:
            msg = f"model is neither CustomLightningModule nor EnsemleModule, but {type(pl_module)}"
            raise ValueError(msg)
        model.eval()

        metric_dict = {}
        dataloaders = {"train": train_loader, "val": val_loader, "test": test_loader}

        for subset_name, dataloader in dataloaders.items():
            if isinstance(pl_module, UncertaintyLightningModule):
                x, pred, std, true = zip(*trainer2.predict(model=model, dataloaders=dataloader), strict=True)

                std = torch.concat(std).squeeze()
                std = torch.sqrt(torch.cumsum(std**2, dim=1))
            else:
                _x, pred, true = zip(*trainer2.predict(model=model, dataloaders=dataloader), strict=True)

            # x = torch.concat(x).squeeze()
            pred = torch.concat(pred).squeeze()
            true = torch.concat(true).squeeze()

            if trainer.datamodule.hparams.get("features") == "MS" or trainer.datamodule.hparams.get("features") == "S":
                subset_scaler = StandardScaler()
                subset_scaler.mean_ = trainer.datamodule.scaler.mean_[pl_module.base_idx]
                subset_scaler.scale_ = trainer.datamodule.scaler.scale_[pl_module.base_idx]
            else:
                msg = "features must be MS or S"
                raise ValueError(msg)

            for m_name, m_function in self.chosen_metrics.items():
                metric_dict[f"{subset_name}_{m_name}"] = m_function(true, pred)

                if subset_name == "test":
                    last_cut_off = 0
                    for cut_off, mw_id in zip(dataloader.dataset.cutoffs[1:], dataloader.dataset.mw_list, strict=False):
                        metric_dict[f"{subset_name}_{m_name}_{mw_id}"] = m_function(
                            true[last_cut_off:cut_off], pred[last_cut_off:cut_off]
                        )
                        last_cut_off = cut_off

        print("Saving metrics")
        for i in range(pl_module.hparams.pred_len):
            trainer.logger.log_metrics({k: v[i].item() for k, v in metric_dict.items()}, step=i + 1)

        self.metric_dict = metric_dict