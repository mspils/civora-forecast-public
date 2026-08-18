"""Wraps the Lightning training loop in the same Model interface as everything else.

A neural network and "report the stub's own quantiles" are scored by identical
code; the only difference is what happens inside ``fit``. That is what keeps
``skill_vs_pooled`` an honest comparison.

The train/validation split used for early stopping is carved out of the
*training* fold by well, never from the outer validation fold -- otherwise
checkpoint selection would be tuned on the data the model is about to be scored
on, and the reported CRPS would be optimistic by exactly the amount that matters.
"""

from __future__ import annotations

import logging
import warnings

import lightning as L
import numpy as np
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from civica import paths
from civica.models.base import Batch, Model
from civica.models.nn import dataset as ds
from civica.models.nn import heads as heads_mod
from civica.models.nn.module import CivicaLitModule


def _quiet() -> None:
    """Lightning is chatty about things that are deliberate here.

    Folds are small by design -- a couple of hundred cases means two or three
    batches per epoch -- so the "few batches", "few workers" and logging-interval
    warnings fire on every one of the ~25 fits a sweep runs, and drown the
    numbers that matter.
    """
    for name in ("lightning.pytorch", "lightning.pytorch.utilities.rank_zero",
                 "lightning.fabric.utilities.seed", "pytorch_lightning"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning, module="lightning.*")
    warnings.filterwarnings("ignore", message=".*does not have many workers.*")
    warnings.filterwarnings("ignore", message=".*number of training batches.*")


class _EpochSeed(L.Callback):
    """Re-seed the training sampler each epoch so the M-draw actually changes."""

    def on_train_epoch_start(self, trainer, module):
        loader = trainer.train_dataloader
        if loader is not None and hasattr(loader.dataset, "set_epoch"):
            loader.dataset.set_epoch(trainer.current_epoch)


class TorchDistribution(Model):
    """One head, trained by its proper scoring rule under Lightning."""

    def __init__(self, head: str = "gaussian", cfg=None, run_dir=None):
        self.head_name = head
        self.name = f"nn:{head}"
        if cfg is not None:
            self.name += heads_mod.build(head, cfg).name_suffix
        self.cfg = cfg
        self.run_dir = run_dir
        self.module_: CivicaLitModule | None = None
        self.has_density = heads_mod.HEADS[head].HAS_DENSITY

    def fit(self, train: Batch, cfg) -> TorchDistribution:
        self.cfg = cfg
        o = cfg.model.optim
        _quiet()
        L.seed_everything(o.seed, workers=True)

        inner_tr, inner_val = _split_by_well(train, frac=0.2, seed=o.seed)
        pooled = train.y[train.mask.astype(bool)]

        self.module_ = CivicaLitModule(
            n_features=train.x.shape[1], head_name=self.head_name, cfg=cfg,
            pooled_y=pooled, feature_stats=train.x,
            run_info=getattr(self, "run_info", None))

        train_ds = ds.StubCaseDataset(inner_tr, m_target=o.m_target, mode="train",
                                      seed=o.seed)
        val_ds = ds.StubCaseDataset(inner_val, mode="eval")
        train_dl = DataLoader(train_ds, batch_size=o.batch_size, shuffle=True,
                              collate_fn=ds.collate_fixed, num_workers=0,
                              drop_last=len(train_ds) > o.batch_size)
        val_dl = DataLoader(val_ds, batch_size=min(64, max(len(val_ds), 1)),
                            shuffle=False, collate_fn=ds.collate_ragged, num_workers=0)

        run = self.run_dir or (paths.LOGS / "runs" / f"tmp_{self.head_name}")
        trainer = L.Trainer(
            max_epochs=o.max_epochs,
            accelerator="auto", devices=1,
            gradient_clip_val=o.grad_clip,
            logger=CSVLogger(save_dir=str(run.parent), name=run.name),
            callbacks=[
                # Selection on CRPS in metres, not on the training loss: NLL is
                # the objective but is not comparable across case sets.
                EarlyStopping(monitor="val/crps_m", mode="min", patience=o.patience),
                ModelCheckpoint(monitor="val/crps_m", mode="min", save_top_k=1),
                _EpochSeed(),
            ],
            enable_progress_bar=True, enable_model_summary=False,
            log_every_n_steps=1, deterministic=False,
        )
        trainer.fit(self.module_, train_dl, val_dl)

        best = trainer.checkpoint_callback.best_model_path
        if best:
            self.module_ = CivicaLitModule.load_from_checkpoint(
                best, cfg=cfg, n_features=train.x.shape[1], head_name=self.head_name)
        self.module_.eval()
        return self

    def predict_quantiles(self, batch: Batch, q) -> np.ndarray:
        return self.module_.predict_quantiles(batch.x, np.asarray(q))

    def logpdf(self, batch: Batch):
        return self.module_.logpdf(batch.x, batch.y)

    def save(self, path) -> None:
        """State dict plus what is needed to rebuild the module.

        Not a pickle of the LightningModule: a state dict survives a torch or
        lightning upgrade, and the production model is the one artefact that
        should still load in six months.
        """
        path.mkdir(parents=True, exist_ok=True)
        self.module_.cpu()
        torch.save({"state_dict": self.module_.state_dict(),
                    "head": self.head_name,
                    "n_features": int(self.module_.trunk.mu.numel())},
                   path / "module.pt")

    def restore(self, path, cfg):
        blob = torch.load(path / "module.pt", map_location="cpu", weights_only=False)
        self.head_name = blob["head"]
        self.name = f"nn:{self.head_name}" + heads_mod.build(blob["head"], cfg).name_suffix
        self.module_ = CivicaLitModule(n_features=blob["n_features"],
                                       head_name=blob["head"], cfg=cfg)
        self.module_.load_state_dict(blob["state_dict"])
        self.module_.eval()
        return self

    def params(self, batch: Batch):
        with torch.no_grad():
            xt = torch.as_tensor(batch.x, dtype=torch.float32, device=self.module_.device)
            p = self.module_(xt)
        return np.column_stack([t.cpu().numpy().reshape(len(batch), -1) for t in p])


def _split_by_well(batch: Batch, frac: float = 0.2, seed: int = 0) -> tuple[Batch, Batch]:
    """Hold out whole wells, never individual windows.

    A well's several stub windows share the same target record, so splitting
    them across the inner split would let the model see its own answer.
    """
    wells = np.unique(batch.well)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(frac * len(wells))))
    val_wells = set(rng.choice(wells, size=min(n_val, len(wells) - 1), replace=False))
    is_val = np.array([w in val_wells for w in batch.well])
    return batch.subset(~is_val), batch.subset(is_val)
