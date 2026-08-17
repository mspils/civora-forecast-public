"""The trunk. Small on purpose.

There are ~17 independent Danish spatial blocks and ~400 once Germany is pooled
in, against roughly 20 000 cases -- but cases within a well, and wells within a
block, are near-duplicates, so the effective sample size is closer to the block
count than the case count. Capacity is not the bottleneck here; the earlier
effort's finding was that fitted models kept *losing* to structured ones at this
scale. A two-layer MLP with ~25k parameters is the honest size, and the head's
bias initialisation means training starts from the pooled-shape baseline rather
than from noise.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


class Trunk(nn.Module):
    """Standardising MLP: features in, raw head parameters out.

    Input standardisation lives inside the module as buffers rather than in the
    data pipeline, so a saved checkpoint carries its own normalisation and
    cannot be applied to differently-scaled features by accident.
    """

    def __init__(self, n_features: int, n_out: int, hidden=(128, 128),
                 dropout: float = 0.1):
        super().__init__()
        self.register_buffer("mu", torch.zeros(n_features))
        self.register_buffer("sd", torch.ones(n_features))

        layers: list[nn.Module] = []
        d = n_features
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(d, n_out)
        # Zero the output weights so the untrained net emits exactly its bias --
        # which the head sets to the pooled-shape baseline. Training therefore
        # starts from the strongest unconditional estimator, not from noise.
        nn.init.zeros_(self.out.weight)

    def set_standardisation(self, x: np.ndarray) -> None:
        mu = np.nanmean(x, axis=0)
        sd = np.nanstd(x, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        self.mu.copy_(torch.as_tensor(mu, dtype=self.mu.dtype))
        self.sd.copy_(torch.as_tensor(sd, dtype=self.sd.dtype))

    def forward(self, x: Tensor) -> Tensor:
        z = (x - self.mu) / self.sd
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return self.out(self.body(z))
