"""Feeding ragged targets to a fixed-shape network.

Each training case pairs one feature vector with a whole record's worth of
target values -- 260 for a five-year Danish well, ~1650 for a German one. Two
consequences, handled differently at train and eval time.

**Training draws a fixed M values per case, resampled every epoch.**

That is not just a convenience. It equalises the weight each well carries: left
alone, a German well would contribute six times as many target values *within a
single case* as a short Danish one, on top of already outnumbering it in wells.
Drawing 256 either way removes that, and 256 sits just below the 5th percentile
of Danish weekly target lengths, so the draw is genuinely without replacement
rather than a bootstrap.

Resampling every epoch is an unbiased stochastic estimator of the expected loss
over the well's own distribution -- the same argument that justifies minibatching
over rows -- and it doubles as augmentation, damping memorisation of one well's
particular empirical quantiles.

**Validation uses the full target sample.** Resampling makes ``val_loss`` noisy,
and a noisy validation signal corrupts both early stopping and checkpoint
selection. One padded, masked pass over the validation cases costs almost
nothing and buys a noise-free model-selection signal and noise-free reported
metrics.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from civica.models.base import Batch


class StubCaseDataset(Dataset):
    def __init__(self, batch: Batch, *, m_target: int = 256,
                 mode: str = "train", seed: int = 0):
        self.b = batch
        self.m = m_target
        self.mode = mode
        self.seed = seed
        self.epoch = 0
        # Store targets unpadded; padding is a per-batch concern, and holding a
        # (n_cases, longest_record) dense array would be mostly zeros.
        self.targets = [row[m.astype(bool)] for row, m in zip(batch.y, batch.mask)]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.b)

    def __getitem__(self, i: int) -> dict:
        t = self.targets[i]
        if self.mode == "train":
            # Seeded on (epoch, case) so a run is reproducible while still
            # drawing a different sample each epoch.
            rng = np.random.default_rng((self.seed, self.epoch, int(self.b.case_id[i])))
            replace = len(t) < self.m
            y = t[rng.choice(len(t), self.m, replace=replace)]
        else:
            y = t
        return {
            "x": torch.as_tensor(self.b.x[i], dtype=torch.float32),
            "y": torch.as_tensor(y, dtype=torch.float32),
            "w": float(self.b.weight[i]),
            "iqr": float(self.b.iqr_stub[i]),
            "case_id": int(self.b.case_id[i]),
        }


def collate_fixed(items) -> dict:
    """Training: every ``y`` is already length M, so it stacks with no mask."""
    return {
        "x": torch.stack([b["x"] for b in items]),
        "y": torch.stack([b["y"] for b in items]),
        "mask": None,
        "w": torch.tensor([b["w"] for b in items], dtype=torch.float32),
        "iqr": torch.tensor([b["iqr"] for b in items], dtype=torch.float32),
        "case_id": torch.tensor([b["case_id"] for b in items], dtype=torch.long),
    }


def collate_ragged(items) -> dict:
    """Evaluation: pad to the longest target and mark the real entries.

    Every loss and metric downstream takes the mask, so the padding is never
    seen by a number that gets reported.
    """
    lengths = [len(b["y"]) for b in items]
    L = max(lengths)
    y = torch.zeros(len(items), L)
    mask = torch.zeros(len(items), L, dtype=torch.bool)
    for i, b in enumerate(items):
        y[i, :lengths[i]] = b["y"]
        mask[i, :lengths[i]] = True
    return {
        "x": torch.stack([b["x"] for b in items]),
        "y": y, "mask": mask,
        "w": torch.tensor([b["w"] for b in items], dtype=torch.float32),
        "iqr": torch.tensor([b["iqr"] for b in items], dtype=torch.float32),
        "case_id": torch.tensor([b["case_id"] for b in items], dtype=torch.long),
    }
