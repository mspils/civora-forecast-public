"""Materialise the observed-GWL pool as one parquet (no interpolation).

Every civica script needs the same thing: the raw observed groundwater series
for the station-filtered DK wells, with nothing invented. Re-deriving that from
1015 CSVs on each run is slow and, worse, leaves the "no interpolation"
guarantee restated in every script instead of enforced in one place.

This builds ``dataset/denmark_data/civica/gwl_observed.parquet`` in long format
(``ts_id``, ``date``, ``gwl``) plus a ``_provenance.json`` sidecar recording
what went into it, so a stale artefact is detectable rather than silent.

What it does NOT do, deliberately:
  * no reindexing onto a daily grid
  * no gap filling, of any kind, at any length
  * no outlier removal
Same-day duplicate readings are averaged, which is the only transformation
applied; a densely-logged day should not outweigh a sparsely-logged one.

    python -m thresholds.build_pool --yaml configs/civica/thresholds.yaml
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from thresholds.inventory import load_config, read_gwl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "preprocessing_scripts"))
from station_filter import allowed_ts_ids  # noqa: E402

DEFAULT_OUT = Path("dataset/denmark_data/civica/gwl_observed.parquet")

# Per-source layout. GER records are already weekly and run 32 years each,
# against DK's 12.4-year maximum, so they are the better donor pool -- but the
# sampling difference is not neutral (see `resample`).
SOURCES = {
    "dk": dict(dir="dataset/denmark_data/dynamic_groundwater", prefix="DK_",
               col="GWL", native_freq="D"),
    "ger": dict(dir="dataset/GEMS-GER_data/dynamic", prefix="MW_",
                col="GWL", native_freq="W"),
}


def resample_weekly(s):
    """Collapse a series to one value per ISO week (mean of that week's obs).

    Harmonising DK down to GER's weekly cadence matters for two statistics.
    ``rate_over_stubmax`` keys off the sample maximum, which grows with the
    number of observations -- a 7-month daily stub has ~210 of them against a
    weekly stub's ~30, so its max sits higher and its true exceedance rate
    lower. And the variance decomposition shifts, because weekly sampling
    smooths sub-weekly variation and so inflates the interannual share.
    Pooling the two cadences unharmonised biases exactly the headline numbers.

    Little is lost: daily GWL is strongly autocorrelated, so a weekly mean
    keeps the level and discards mostly redundancy.
    """
    if len(s) == 0:
        return s
    out = s.resample("W-MON").mean().dropna()
    out.index.name = None
    return out


def read_source(name, ids=None, resample=None):
    """Observed series for one source, ``{global_id: Series}`` plus a label map."""
    src = SOURCES[name]
    out, labels = {}, {}
    for path in sorted(glob.glob(os.path.join(src["dir"], f"{src['prefix']}*.csv"))):
        stem = os.path.basename(path)[:-4]
        num = int(stem[len(src["prefix"]):])
        if name == "dk" and ids is not None and num not in ids:
            continue
        s = read_gwl(path)
        if len(s) < 2:
            continue
        if resample == "W":
            s = resample_weekly(s)
            if len(s) < 2:
                continue
        out[stem] = s
        labels[stem] = num
    return out, labels


def build(cfg, out_path=DEFAULT_OUT, sources=("dk",), resample=None):
    pool = cfg["pool"]
    ids = allowed_ts_ids(pool["locations_csv"])

    frames, kept, skipped = [], [], 0
    for name in sources:
        series, _ = read_source(name, ids=ids, resample=resample)
        for stem, s in series.items():
            frames.append(pd.DataFrame({"well": stem, "source": name,
                                        "date": s.index, "gwl": s.to_numpy()}))
            kept.append(stem)
        print(f"  {name}: {len(series)} wells")

    df = pd.concat(frames, ignore_index=True)
    df["gwl"] = df["gwl"].astype("float32")
    # ts_id stays an int for DK so existing consumers keep working; `well`
    # carries the prefixed identifier once more than one source is present.
    df["ts_id"] = df["well"].str.split("_").str[-1].astype("int32")
    df = df.sort_values(["well", "date"]).reset_index(drop=True)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    prov = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": list(sources),
        "resample": resample or "none (native cadence)",
        "locations_csv": pool["locations_csv"],
        "n_wells": len(set(kept)),
        "n_rows": int(len(df)),
        "date_min": str(df.date.min().date()),
        "date_max": str(df.date.max().date()),
        "interpolation": "none",
        "gap_filling": "none",
        "same_day_duplicates": "averaged",
        "wells_skipped": skipped,
    }
    (out_path.parent / "_provenance.json").write_text(json.dumps(prov, indent=2))
    return df, prov


def load_pool(path=DEFAULT_OUT, ts_ids=None, key="auto"):
    """Read the pool back as ``{key: pd.Series}``.

    ``key="auto"`` returns integer ``ts_id`` keys for a single-source pool (so
    every existing DK caller is unchanged) and prefixed ``well`` strings once
    more than one source is present -- DK_1 and MW_1 both carry ts_id 1, and
    silently merging them would splice two unrelated wells into one series.
    """
    filters = [("ts_id", "in", list(ts_ids))] if ts_ids is not None else None
    df = pd.read_parquet(path, filters=filters)
    if key == "auto":
        multi = "source" in df.columns and df["source"].nunique() > 1
        key = "well" if multi else "ts_id"
    if key == "well" and "well" not in df.columns:
        key = "ts_id"
    out = {}
    for k, g in df.groupby(key, sort=False):
        kk = int(k) if key == "ts_id" else str(k)
        out[kk] = pd.Series(g["gwl"].to_numpy(), index=pd.DatetimeIndex(g["date"]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--yaml", type=Path, default=Path("configs/civica/thresholds.yaml"))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--sources", default="dk",
                   help="comma separated: dk, ger (default: dk)")
    p.add_argument("--resample", choices=["W"], default=None,
                   help="harmonise every source to weekly. Required when mixing "
                        "daily DK with weekly GER; see resample_weekly().")
    args = p.parse_args(argv)

    srcs = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    df, prov = build(load_config(args.yaml), args.out, sources=srcs, resample=args.resample)
    print(json.dumps(prov, indent=2))
    print(f"\nwrote {args.out}  ({args.out.stat().st_size/1e6:.1f} MB)")
    return df


if __name__ == "__main__":
    main()
