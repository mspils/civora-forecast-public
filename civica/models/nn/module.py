"""The Lightning module: trunk + head, trained by a proper scoring rule.

Model selection is on **validation CRPS in metres**, not on the training loss.
The two differ deliberately. NLL is the training objective for every head that
has a density, because it is a strictly proper scoring rule with a clean
gradient; but ``log(IQR_stub)`` spans about 6.5 nats across this pool, hundreds
of times any plausible difference between two models, so NLL in metres is
meaningless *across* case sets and only interpretable in a paired comparison.
CRPS in metres is bounded, in the units the decision is made in, and comparable
between a Gaussian, a mixture and a bare quantile curve -- so it is what
checkpointing and early stopping watch.
"""

from __future__ import annotations

import lightning as L
import numpy as np
import torch

from civica import scoring
from civica.models.nn import heads as heads_mod
from civica.models.nn.nets import Trunk


class CivicaLitModule(L.LightningModule):
    def __init__(self, n_features: int, head_name: str, cfg,
                 pooled_y: np.ndarray | None = None,
                 feature_stats: np.ndarray | None = None,
                 run_info: dict | None = None):
        super().__init__()
        # ``run_info`` carries which case set, model and fold this fit belongs
        # to. It rides in Lightning's own hparams.yaml rather than a sidecar
        # file, so there is one artefact to keep in sync and it survives a
        # checkpoint round-trip. Re-running a fold adds version_1, version_2...
        # and without this there is no way to tell which training curve produced
        # the predictions currently on disk. The *outcome* is not duplicated
        # here -- metrics.csv already holds val/crps_m per epoch.
        self.save_hyperparameters(ignore=["cfg", "pooled_y", "feature_stats"])
        self.cfg = cfg
        self.head = heads_mod.build(head_name, cfg)
        self.trunk = Trunk(n_features, self.head.N_PARAMS,
                           hidden=tuple(cfg.model.trunk.hidden),
                           dropout=cfg.model.trunk.dropout)
        if feature_stats is not None:
            self.trunk.set_standardisation(feature_stats)
        if pooled_y is not None:
            # Start at the pooled-shape baseline, so training can only improve
            # on the strongest unconditional estimator.
            self.head.init_bias_(self.trunk.out, pooled_y)

        self.register_buffer("q_grid",
                             torch.as_tensor(scoring.q_grid(cfg.scoring.crps_grid_k),
                                             dtype=torch.float32))
        self._val_crps: list[torch.Tensor] = []

    def forward(self, x):
        return self.head(self.trunk(x))

    def _crps_metres(self, p, y, mask, iqr) -> torch.Tensor:
        """Grid CRPS, chunked over q to keep the (B, M, K) tensor small."""
        total = None
        for lo in range(0, len(self.q_grid), 32):
            sl = self.q_grid[lo:lo + 32]
            pb = scoring.pinball(y, self.head.icdf(p, sl), sl, mask=mask)
            s = pb.sum(dim=1)
            total = s if total is None else total + s
        return 2.0 * total / len(self.q_grid) * iqr

    def training_step(self, batch, _):
        p = self(batch["x"])
        loss = self.head.loss(p, batch["y"], batch["mask"], batch["w"])
        self.log("train/loss", loss, prog_bar=True, batch_size=len(batch["x"]))
        return loss

    def validation_step(self, batch, _):
        p = self(batch["x"])
        loss = self.head.loss(p, batch["y"], batch["mask"], batch["w"])
        with torch.no_grad():
            crps_m = self._crps_metres(p, batch["y"], batch["mask"], batch["iqr"])
        n = len(batch["x"])
        self.log("val/loss", loss, prog_bar=True, batch_size=n)
        self.log("val/crps_m", crps_m.mean(), prog_bar=True, batch_size=n)
        if self.head.spec.has_density:
            nll_y = scoring.nll(self.head.nll(p, batch["y"]) * -1.0, mask=batch["mask"])
            self.log("val/nll_y", nll_y.mean(), batch_size=n)
        self._val_crps.append(crps_m.detach())

    def on_validation_epoch_end(self):
        self._val_crps.clear()

    def configure_optimizers(self):
        o = self.cfg.model.optim
        opt = torch.optim.AdamW(self.parameters(), lr=o.lr, weight_decay=o.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=o.lr, total_steps=self.trainer.estimated_stepping_batches,
            pct_start=min(0.3, max(0.05, o.warmup_epochs / max(o.max_epochs, 1))))
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    @torch.no_grad()
    def predict_quantiles(self, x: np.ndarray, q: np.ndarray) -> np.ndarray:
        self.eval()
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        qt = torch.as_tensor(np.asarray(q), dtype=torch.float32, device=self.device)
        curve = self.head.icdf(self(xt), qt).cpu().numpy()
        curve = np.nan_to_num(curve, nan=0.0, posinf=1e3, neginf=-1e3)
        return np.maximum.accumulate(np.clip(curve, -1e3, 1e3), axis=1)

    @torch.no_grad()
    def logpdf(self, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
        if not self.head.spec.has_density:
            return None
        self.eval()
        xt = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        lp = -self.head.nll(self(xt), yt)
        return np.nan_to_num(lp.cpu().numpy(), nan=-50.0, posinf=-50.0, neginf=-50.0)
