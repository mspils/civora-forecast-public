"""Well inventory for the civica threshold-exceedance study (Step 0).

Builds one row per DK groundwater well describing what that well's record can
and cannot support: how long and how complete it is, its own level
distribution, its depth-below-terrain distribution, and the quality flags that
decide whether it can serve as a benchmark donor.

Everything is computed on OBSERVED days only. The raw series in
``dynamic_groundwater/`` are irregular; they are never reindexed onto a daily
grid and gaps are never filled. See ``configs/civica/thresholds.yaml`` for why
(short version: median max-gap in the donor pool is 244 days, filling that
fabricates the tails the whole study is about, and measured missingness is
close to non-informative so observed-day frequencies are near-unbiased).

    python -m thresholds.inventory --yaml configs/civica/thresholds.yaml

Writes ``<out_dir>/inventory.parquet`` and prints a summary.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocessing_scripts"))
from station_filter import allowed_ts_ids  # noqa: E402


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_gwl(path):
    """Raw observed GWL series, tz-naive daily-normalised index, no reindexing."""
    s = pd.read_csv(path, index_col=0, parse_dates=True)["GWL"].dropna()
    if len(s) == 0:
        return s
    idx = pd.to_datetime(s.index, utc=True).tz_localize(None).normalize()
    s = pd.Series(s.to_numpy(), index=idx).sort_index()
    # Same-day duplicates (multiple readings) collapse to their mean so a
    # densely-logged day doesn't outweigh a sparsely-logged one.
    return s.groupby(level=0).mean()


def gap_stats(idx, structural_gap_days):
    """Gap structure of an observed-day index."""
    if len(idx) < 2:
        return dict(n_gaps=0, max_gap_days=0, missing_frac=0.0, frac_missing_structural=0.0)
    span_days = (idx.max() - idx.min()).days + 1
    step = np.diff(idx.values).astype("timedelta64[D]").astype(int)
    runs = step[step > 1] - 1  # lengths of missing-day runs
    structural = runs[runs > structural_gap_days]
    return dict(
        n_gaps=int(len(runs)),
        max_gap_days=int(runs.max()) if len(runs) else 0,
        missing_frac=float(runs.sum()) / span_days,
        frac_missing_structural=float(structural.sum()) / span_days,
    )


def well_row(ts_id, series, quantiles, structural_gap_days):
    """Per-well record description, all on observed days."""
    idx = series.index
    span_days = (idx.max() - idx.min()).days + 1
    row = {
        "ts_id": ts_id,
        "n_obs": len(series),
        "start": idx.min(),
        "end": idx.max(),
        "span_years": span_days / 365.25,
        "coverage": len(series) / span_days,
        # Seasonal balance: how evenly the observations fall across months.
        # A well observed only in summer cannot support an annual exceedance
        # rate no matter how many observations it has.
        "months_observed": int(idx.month.nunique()),
        # Minimum, over the 12 calendar months, of the number of distinct YEARS
        # in which that month was observed. This is the seasonal-bias measure
        # that matters: a well that lost one summer out of eleven still has ten
        # observations of that month and is no more biased than a well whose
        # record happens to run winter-to-winter. A well that systematically
        # never sees late summer is a different animal, and only that one is
        # penalised here. Coverage alone conflates the two.
        "min_month_years": int(
            pd.DataFrame({"m": idx.month, "y": idx.year})
            .groupby("m")["y"].nunique().reindex(range(1, 13)).fillna(0).min()
        ),
        "min_month_share": float(
            (np.bincount(idx.month - 1, minlength=12) / len(series)).min()
        ),
        "gwl_mean": float(series.mean()),
        "gwl_std": float(series.std()),
        "gwl_min": float(series.min()),
        "gwl_max": float(series.max()),
        "gwl_range": float(series.max() - series.min()),
    }
    row.update(gap_stats(idx, structural_gap_days))
    for q in quantiles:
        row[f"gwl_q{int(round(q * 100))}"] = float(series.quantile(q))
    return row


def load_series(cfg):
    """All observed GWL series, ``{ts_id: Series}``.

    Prefers the materialised pool parquet (one read, ~40x faster than walking
    1015 CSVs and identical in content). Falls back to the raw CSVs if it has
    not been built, so the pipeline still works from a clean checkout.
    """
    pool = cfg["pool"]
    parquet = Path(pool.get("parquet", "dataset/denmark_data/civica/gwl_observed.parquet"))
    if parquet.exists():
        from thresholds.build_pool import load_pool
        return load_pool(parquet)

    print(f"  {parquet} not built, falling back to raw CSVs "
          f"(run `python -m thresholds.build_pool` to speed this up)")
    ids = allowed_ts_ids(pool["locations_csv"])
    out = {}
    for path in sorted(glob.glob(os.path.join(pool["gwl_dir"], "DK_*.csv"))):
        ts_id = int(os.path.basename(path)[3:-4])
        if ids is not None and ts_id not in ids:
            continue
        s = read_gwl(path)
        if len(s) >= 2:
            out[ts_id] = s
    return out


def build_inventory(cfg):
    pool, qual, thr = cfg["pool"], cfg["quality"], cfg["thresholds"]
    locs = pd.read_csv(pool["locations_csv"]).drop_duplicates("ts_id").set_index("ts_id")

    series_by_ts = load_series(cfg)
    rows = [
        well_row(ts_id, s, thr["quantiles"], qual["structural_gap_days"])
        for ts_id, s in series_by_ts.items()
    ]
    inv = pd.DataFrame(rows).set_index("ts_id")
    print(f"  read {len(inv)} groundwater wells")

    # Location metadata: terrainlevel is the sensor installer's surveyed value
    # and is identical to the static table's `Elevation` column, so there is no
    # DEM-vs-survey choice to make here.
    meta = locs.reindex(inv.index)[["loc_id", "loc_name", "boreholeno", "terrainlevel",
                                    "loctypename", "unit", "lon", "lat"]]
    inv = inv.join(meta)

    # Depth below terrain: positive = water table below the surface. Undefined
    # where terrainlevel is missing.
    inv["depth_median_m"] = inv["terrainlevel"] - inv["gwl_q50"]
    inv["depth_min_m"] = inv["terrainlevel"] - inv["gwl_max"]  # closest approach to surface

    # ---- quality flags: flag, never silently drop -------------------------
    inv["flag_artesian"] = inv["depth_min_m"] < 0        # head reaches above terrain
    inv["flag_mostly_above"] = inv["depth_median_m"] < 0  # typically above terrain
    inv["flag_no_terrain"] = inv["terrainlevel"].isna()
    inv["flag_gappy"] = inv["frac_missing_structural"] > 0.2
    inv["flag_seasonal_holes"] = inv["min_month_years"] < qual.get("donor_min_month_years", 3)
    inv["flag_flatline"] = inv["gwl_range"] < 0.05        # sensor stuck / confined & damped
    # A head 40-78 m below ground is a confined-aquifer pressure measurement:
    # its distance to the surface is not a flooding indicator, and including
    # such wells makes every depth-threshold metric trivially correct and so
    # flatters any estimator. Flagged, not dropped -- they remain perfectly
    # usable for the datum-free well-relative statistics.
    max_depth = qual.get("donor_max_depth_m")
    inv["flag_deep"] = (inv["depth_median_m"] > float(max_depth)) if max_depth else False
    # GWL sitting within 5 cm of terrain level for its whole record is far more
    # likely a datum entry error than hydrology.
    inv["flag_datum_suspect"] = inv["depth_median_m"].abs() < 0.05

    # Coverage is kept only as a loose floor against near-empty records. The
    # binding seasonal criterion is min_month_years (see flag_seasonal_holes),
    # because *where* the holes fall decides bias, not how many there are.
    inv["is_donor"] = (
        (inv["span_years"] >= qual["donor_min_span_years"])
        & (inv["coverage"] >= qual["donor_min_coverage"])
        & (inv["n_obs"] >= qual["donor_min_obs"])
        & ~inv["flag_flatline"]
        & ~inv["flag_seasonal_holes"]
        & ~inv["flag_datum_suspect"]
        & ~inv["flag_deep"]
    )
    return inv


def summarise(inv, cfg):
    q = cfg["quality"]
    print(f"\n{'='*66}\nInventory: {len(inv)} groundwater wells\n{'='*66}")
    print("\nrecord length:")
    for t in (1, 2, 3, 5, 8, 10, 12):
        print(f"    >={t:2d} y: {(inv.span_years >= t).sum():4d}", end="")
    print(f"\n    longest: {inv.span_years.max():.1f} y")

    print("\ncoverage (observed days / span):")
    print("   " + inv["coverage"].describe(percentiles=[.1, .5, .9]).round(3).to_string().replace("\n", "\n   "))

    print("\nquality flags (counts):")
    for c in [c for c in inv.columns if c.startswith("flag_")]:
        print(f"    {c:24s} {int(inv[c].sum()):4d}")

    md = q.get("donor_max_depth_m")
    print(f"\ndepth below terrain (median level): "
          f"p25 {inv.depth_median_m.quantile(.25):.2f} m, "
          f"p50 {inv.depth_median_m.median():.2f} m, "
          f"p75 {inv.depth_median_m.quantile(.75):.2f} m, "
          f"max {inv.depth_median_m.max():.1f} m")
    print(f"  donor_max_depth_m = {md}"
          + ("" if md else "  (no depth filter; depth-threshold metrics will be "
                           "dominated by wells too deep for them to mean anything)"))
    n_don = int(inv.is_donor.sum())
    print(f"\nDONOR POOL: {n_don} wells "
          f"(span >= {q['donor_min_span_years']} y, coverage >= {q['donor_min_coverage']}, "
          f"n_obs >= {q['donor_min_obs']}, full seasonal cover)")
    if n_don:
        d = inv[inv.is_donor]
        print(f"    span   {d.span_years.min():.1f}-{d.span_years.max():.1f} y (median {d.span_years.median():.1f})")
        print(f"    n_obs  {int(d.n_obs.min())}-{int(d.n_obs.max())} (median {int(d.n_obs.median())})")
        print(f"    unique loc_id groups: {d.loc_id.nunique()}  <- the real CV sample size")
        print(f"    GWL range within well: median {d.gwl_range.median():.2f} m")
        print(f"    depth below terrain (median level): "
              f"median {d.depth_median_m.median():.2f} m, "
              f"{int((d.depth_median_m < 0).sum())} wells above terrain")

    tgt = inv[~inv.is_donor & (inv.span_years >= 1.0)]
    print(f"\nTARGET POOL (non-donor, >=1 y): {len(tgt)} wells across "
          f"{tgt.loc_id.nunique()} loc_id groups")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--out", type=Path, default=None, help="override out_dir")
    p.add_argument("--max-depth", type=float, default=None, metavar="M",
                   help="exclude wells whose median water table is deeper than M "
                        "metres below terrain (overrides quality.donor_max_depth_m). "
                        "Use for depth-threshold work; leave unset for the "
                        "datum-free well-relative statistics.")
    args = p.parse_args(argv)

    cfg = load_config(args.yaml)
    if args.max_depth is not None:
        cfg["quality"]["donor_max_depth_m"] = args.max_depth
    inv = build_inventory(cfg)
    summarise(inv, cfg)

    out_dir = Path(args.out or cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "inventory.parquet"
    inv.to_parquet(dest)
    print(f"\nwrote {inv.shape[0]} wells x {inv.shape[1]} columns -> {dest}")
    return inv


if __name__ == "__main__":
    main()
