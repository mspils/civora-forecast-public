"""Spatial keys and buffered block cross-validation.

Grouping by borehole (``loc_id``) is not enough here. Wells sharing a borehole
are near-duplicates and must not be split across folds, but neither must wells
200 m apart in different boreholes -- and the six Odense targets are exactly
that: five sensors within a few hundred metres of each other, with identical
soil, land cover and geology codes.

The DK pool makes this acute rather than theoretical. At a 25 km block size the
long-record DK network covers only ~21 blocks, and roughly half of it sits
within 25 km of Odense, with nothing between 25 and 50 km. Any scheme that
reports fold-level precision without accounting for that is reporting fantasy.

Two devices:

  * **Blocks** on an equal-area grid, prefixed by source so DK and GER blocks
    can never merge.
  * **A buffer**: when validating on fold *k*, drop every training well within
    ``buffer_km`` of any validation well. A fixed grid has an arbitrary-boundary
    problem -- two wells 1 km apart can straddle a line -- and buffering removes
    the argument entirely instead of tuning the block placement against it.

Single-linkage clustering was the alternative and is rejected: at DK densities
it chains, collapsing Funen into one cluster and leaving 2-3 usable groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import KDTree

#: WGS84 -> ETRS89-LAEA. Equal-area, metre units, the standard European grid;
#: GER statics already carry coordinates in it.
_FWD = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
_INV = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)


def to_laea(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) degrees -> (E, N) metres in EPSG:3035."""
    e, n = _FWD.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.asarray(e), np.asarray(n)


def to_wgs84(e, n) -> tuple[np.ndarray, np.ndarray]:
    """(E, N) metres in EPSG:3035 -> (lon, lat) degrees."""
    lon, lat = _INV.transform(np.asarray(e, dtype=float), np.asarray(n, dtype=float))
    return np.asarray(lon), np.asarray(lat)


def block_key(e, n, km: float, source) -> np.ndarray:
    """``"<source>:<i>_<j>"`` cell labels on a ``km``-metre grid.

    Prefixing by source is not decoration: without it a DK and a GER block could
    collide on the same index and be treated as one group.
    """
    size = km * 1000.0
    e, n = np.asarray(e, dtype=float), np.asarray(n, dtype=float)
    i = np.floor(np.where(np.isfinite(e), e, 0.0) / size).astype(int)
    j = np.floor(np.where(np.isfinite(n), n, 0.0) / size).astype(int)
    src = np.asarray(source, dtype=object)
    out = np.array([f"{s}:{a}_{b}" for s, a, b in zip(src, i, j)], dtype=object)
    return np.where(np.isfinite(e) & np.isfinite(n), out, None)


def haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Great-circle distance in km; used only for the Odense holdout radius."""
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def assign_blocks_to_folds(blocks: pd.Series, e: pd.Series, n: pd.Series,
                           *, n_folds: int, seed: int = 0) -> pd.Series:
    """``block -> fold``, balanced by well count rather than dealt round-robin.

    Blocks differ enormously in size: one 25 km cell around Odense holds ~42% of
    the eligible Danish wells. Dealing blocks round-robin therefore produced a
    fold with two thirds of the cases and others with 5%, which makes per-fold
    metrics incomparable and wastes most of the training data on some folds.

    Largest-block-first into the currently-smallest fold is the standard greedy
    partition and gets close to the best achievable balance. It cannot fix the
    underlying problem -- a single block holding 42% of the pool bounds how even
    any 5-way split can be -- but it stops making it worse, and the imbalance
    that remains is a property of the network, not of the code.

    Balance is preferred over geographic interleaving here, and the spatial
    buffer in :func:`buffered_folds` is what keeps neighbouring blocks from
    leaking into each other. Ties are broken by a seeded shuffle so the result
    is deterministic without being sensitive to block-name ordering.
    """
    df = pd.DataFrame({"block": blocks, "e": e, "n": n}).dropna(subset=["block"])
    size = df.groupby("block").size()

    rng = np.random.default_rng(seed)
    jitter = rng.random(len(size))
    order = np.lexsort((jitter, -size.to_numpy()))
    ordered = size.index.to_numpy()[order]

    load = np.zeros(n_folds, dtype=int)
    fold: dict[str, int] = {}
    for b in ordered:
        k = int(load.argmin())
        fold[b] = k
        load[k] += int(size[b])
    return pd.Series(fold, name="fold")


def buffered_folds(wells: pd.DataFrame, *, n_folds: int, block_km: float,
                   buffer_km: float, seed: int = 0) -> pd.DataFrame:
    """Per-well fold assignment with a spatial buffer.

    ``wells`` needs ``well``, ``E3035``, ``N3035`` and a block column named
    ``block``. Returns one row per (well, fold) with ``role`` in
    ``{"train", "val", "buffered_out"}`` -- explicit rather than a boolean, so a
    dropped well is visible in the artefact instead of silently absent.
    """
    w = wells.dropna(subset=["block", "E3035", "N3035"]).reset_index(drop=True)
    block_fold = assign_blocks_to_folds(w["block"], w["E3035"], w["N3035"],
                                        n_folds=n_folds, seed=seed)
    w["fold"] = w["block"].map(block_fold).astype(int)

    coords = w[["E3035", "N3035"]].to_numpy()
    rows = []
    for k in range(n_folds):
        is_val = (w["fold"] == k).to_numpy()
        if not is_val.any():
            continue
        role = np.where(is_val, "val", "train").astype(object)
        if buffer_km > 0:
            tree = KDTree(coords[is_val])
            near = tree.query_ball_point(coords, r=buffer_km * 1000.0)
            too_close = np.array([len(x) > 0 for x in near])
            role[~is_val & too_close] = "buffered_out"
        rows.append(pd.DataFrame({"well": w["well"], "block": w["block"],
                                  "fold": k, "role": role}))
    return pd.concat(rows, ignore_index=True)


def min_cross_distance_km(wells: pd.DataFrame, folds: pd.DataFrame, fold: int) -> float:
    """Closest train-val pair for one fold, in km. The leakage audit's teeth."""
    xy = wells.set_index("well")[["E3035", "N3035"]]
    f = folds[folds["fold"] == fold]
    tr = xy.reindex(f.loc[f["role"] == "train", "well"]).dropna().to_numpy()
    va = xy.reindex(f.loc[f["role"] == "val", "well"]).dropna().to_numpy()
    if len(tr) == 0 or len(va) == 0:
        return np.inf
    return float(KDTree(va).query(tr, k=1)[0].min() / 1000.0)
