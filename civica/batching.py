"""Resolving case rows into target values, without duplicating the pool.

A case is a (well, stub window) pair whose *target* is that well's whole record
minus the stub. Materialising those values into the case table would mean tens
of millions of duplicated observations -- a GER well contributes six windows and
1669 weekly values each. Instead the pool is held once as a contiguous array
with per-well offsets, and a case stores only the half-open row range its stub
occupies. Excluding the stub is then an index operation, not a copy.

Targets are ragged: a five-year Danish record has ~260 weekly values, a German
one ~1650. Batches are padded to the longest member and carry a boolean mask, so
padding never reaches a metric -- every reduction in :mod:`civica.scoring` takes
that mask.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from civica import cases as cases_mod
from civica import features, paths, pool, statics
from civica.models.base import Batch

#: Knot grid on which each stub's own standardised shape is stored, for the
#: "do nothing" baseline.
STUB_Q = np.concatenate([[0.001, 0.0025], np.linspace(0.005, 0.995, 199), [0.9975, 0.999]])


class RaggedPool:
    """One contiguous value array plus ``well -> (offset, length)``."""

    def __init__(self, df: pd.DataFrame):
        df = df.sort_values(["well", "date"])
        self.values = df["gwl"].to_numpy(dtype=np.float64)
        wells = df["well"].to_numpy()
        starts = np.flatnonzero(np.r_[True, wells[1:] != wells[:-1]])
        lengths = np.diff(np.r_[starts, len(wells)])
        self.index = {w: (int(s), int(n))
                      for w, s, n in zip(wells[starts], starts, lengths)}

    def stub(self, well: str, lo: int, hi: int) -> np.ndarray:
        off, _ = self.index[well]
        return self.values[off + lo:off + hi]

    def target(self, well: str, lo: int, hi: int, exclude_stub: bool) -> np.ndarray:
        off, n = self.index[well]
        block = self.values[off:off + n]
        if not exclude_stub:
            return block
        return np.concatenate([block[:lo], block[hi:]])


def build_batch(cases: pd.DataFrame, cfg, variant: str,
                ragged: RaggedPool | None = None,
                statics_df: pd.DataFrame | None = None) -> Batch:
    """Materialise one Batch from a slice of the case table."""
    if ragged is None:
        ragged = RaggedPool(pool.load_variant(paths.pool_variant(variant),
                                              wells=cases["well"].unique().tolist()))
    if statics_df is None:
        statics_df = statics.load(cfg)

    x, columns = features.assemble(cases, statics_df)
    med = cases["med_stub_m"].to_numpy(dtype=float)
    iqr = cases["iqr_stub_m"].to_numpy(dtype=float)

    targets, stub_curves = [], []
    for row, m, s in zip(cases.itertuples(index=False), med, iqr):
        t = ragged.target(row.well, int(row.target_lo), int(row.target_hi),
                          cfg.window.exclude_stub)
        targets.append((t - m) / s)
        stub_v = (ragged.stub(row.well, int(row.target_lo), int(row.target_hi)) - m) / s
        stub_curves.append(np.quantile(stub_v, STUB_Q))

    lengths = np.array([len(t) for t in targets])
    L = int(lengths.max())
    y = np.zeros((len(targets), L))
    mask = np.zeros((len(targets), L), dtype=bool)
    for i, t in enumerate(targets):
        y[i, :len(t)] = t
        mask[i, :len(t)] = True

    # Equal weight per well, so a well contributing six windows does not count
    # six times against one contributing two.
    per_well = cases.groupby("well")["case_id"].transform("size").to_numpy()
    weight = 1.0 / per_well
    src = cases["source"].to_numpy()
    for s in np.unique(src):
        weight[src == s] /= weight[src == s].mean()

    batch = Batch(
        case_id=cases["case_id"].to_numpy(),
        x=x.to_numpy(dtype=np.float32),
        y=y, mask=mask, med_stub=med, iqr_stub=iqr,
        terrain=cases["terrain_m"].to_numpy(dtype=float),
        source=src, well=cases["well"].to_numpy(), weight=weight, columns=columns,
    )
    batch.stub_q_levels = STUB_Q
    batch.stub_q_curve = np.asarray(stub_curves)

    # Per-case regression labels, if the per-well fits exist for this tag.
    lab_path = paths.well_labels(variant)
    if lab_path.exists():
        names = cases_mod.label_names(cfg.model.family)
        lab = cases_mod.case_labels(cases, pd.read_parquet(lab_path), cfg.model.family)
        batch.labels = lab[list(names)].to_numpy(dtype=float)
        batch.label_names = names
    return batch


def split(batch: Batch, folds: pd.DataFrame, fold: int) -> tuple[Batch, Batch]:
    """Train / validation split for one fold.

    Cases marked ``buffered_out`` are in neither: they are training wells that
    sit too close to a validation well, and including them would leak across the
    block boundary the split exists to enforce.
    """
    f = folds[folds["fold"] == fold].drop_duplicates("case_id").set_index("case_id")
    role = f["role"].reindex(batch.case_id).to_numpy()
    return batch.subset(role == "train"), batch.subset(role == "val")
