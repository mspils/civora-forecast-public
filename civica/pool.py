"""Materialise the observed groundwater pools as parquet.

Three files, built once:

    gwl_dk_daily.parquet    DK at native cadence
    gwl_dk_weekly.parquet   DK collapsed to GER's Monday anchor
    gwl_ger_weekly.parquet  GER, natively weekly

The three training *variants* are compositions of these, not separate
materialisations -- see ``paths.VARIANT_POOLS``.

What this deliberately does not do:

  * no reindexing onto a regular grid
  * no gap filling, of any kind, at any length
  * no outlier removal

Same-day duplicate readings are averaged, which is the only transformation
applied; a densely-logged day should not outweigh a sparsely-logged one. Every
downstream statistic is then computed over observed values only, carrying
``n_obs`` as a weight. In the DK long-record pool the median maximum gap is 244
days and about two thirds of missing days sit in gaps longer than three weeks --
far too much to invent. Filling from neighbouring wells would also be circular,
since donor-based extension is one of the things under test.

DK GWL comes from ``dynamic_groundwater/``, never ``dynamic/`` or
``dynamic_all/``: those are reindexed onto a daily grid with up to 21 days of
linear interpolation, and an exceedance frequency computed over invented days is
not an empirical frequency.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from civica import paths

sys.path.insert(0, str(paths.STATION_FILTER_DIR))
from station_filter import allowed_ts_ids  # noqa: E402

#: ``name -> (directory, filename prefix, source, cadence)``.
POOLS = {
    "dk_daily": (paths.DK_GWL_DIR, "DK_", "dk", "daily"),
    "dk_weekly": (paths.DK_GWL_DIR, "DK_", "dk", "weekly"),
    "ger_weekly": (paths.GER_GWL_DIR, "MW_", "ger", "weekly"),
}


def read_dk(path: Path) -> pd.Series:
    """Raw observed DK series: tz-naive, day-normalised, duplicates averaged."""
    s = pd.read_csv(path, index_col=0, parse_dates=True)["GWL"].dropna()
    if len(s) == 0:
        return s
    idx = pd.to_datetime(s.index, utc=True).tz_localize(None).normalize()
    s = pd.Series(s.to_numpy(), index=idx).sort_index()
    return s.groupby(level=0).mean()


def read_ger(path: Path) -> pd.DataFrame:
    """GER series plus its ``measured`` mask.

    GER ``GWL`` has no NaN because the upstream product is already gap-filled.
    ``GWL_flag`` marks which values are real: measurements carry two decimals,
    imputed points carry interpolation-precision decimals (~20 per well, 1.2%).

    The imputed values are **kept** -- they were reviewed by a hydrologist
    upstream, so they are judgement rather than mechanical interpolation, and
    dropping 1.2% of an otherwise regular weekly grid would punch holes in the
    only long records in the pool. The flag is carried through to
    ``measured`` so the share is auditable and can be excluded downstream
    without rebuilding.
    """
    df = pd.read_csv(path, index_col=0, usecols=[0, 1, 17], parse_dates=[0])
    df = df.rename(columns={"GWL": "gwl", "GWL_flag": "measured"})
    df["measured"] = df["measured"].astype(bool)
    df = df.dropna(subset=["gwl"])
    df.index = pd.DatetimeIndex(df.index).normalize()
    return df[~df.index.duplicated(keep="first")].sort_index()


def resample_weekly(s: pd.Series) -> pd.Series:
    """Collapse to one value per ISO week (mean of that week's observations).

    Harmonising DK down to GER's cadence is not cosmetic. Any statistic keyed on
    a sample extremum grows with the number of observations, so a 7-month daily
    stub with ~210 points and a weekly one with ~30 do not measure the same
    thing; and weekly sampling smooths sub-weekly variation, which shifts the
    seasonal/interannual variance split. Pooling two cadences unharmonised
    biases exactly the quantities this package reports.

    Little is lost: groundwater level is strongly autocorrelated, so a weekly
    mean keeps the level and discards mostly redundancy.
    """
    if len(s) == 0:
        return s
    out = s.resample("W-MON").mean().dropna()
    out.index.name = None
    return out


def build(name: str, *, progress: bool = True) -> tuple[pd.DataFrame, dict]:
    """Build one pool. Returns the frame and its provenance record."""
    directory, prefix, source, cadence = POOLS[name]
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} not found -- the raw data is gitignored")

    ids = allowed_ts_ids(paths.DK_LOCATIONS_CSV) if source == "dk" else None
    files = sorted(directory.glob(f"{prefix}*.csv"))
    n_total = len(files)

    frames, n_imputed = [], 0
    for path in tqdm(files, desc=f"  {name}", disable=not progress, unit="well"):
        site_id = int(path.stem[len(prefix):])
        if ids is not None and site_id not in ids:
            continue

        if source == "dk":
            s = read_dk(path)
            if cadence == "weekly":
                s = resample_weekly(s)
            if len(s) < 2:
                continue
            frame = pd.DataFrame({"date": s.index, "gwl": s.to_numpy(), "measured": True})
        else:
            df = read_ger(path)
            n_imputed += int((~df["measured"]).sum())
            if len(df) < 2:
                continue
            frame = pd.DataFrame({"date": df.index, "gwl": df["gwl"].to_numpy(),
                                  "measured": df["measured"].to_numpy()})

        frame["well"] = f"{prefix}{site_id}"
        frame["site_id"] = site_id
        frames.append(frame)

    if not frames:
        raise RuntimeError(f"{name}: no wells survived; check {directory}")

    df = pd.concat(frames, ignore_index=True)
    df["source"] = source
    df["gwl"] = df["gwl"].astype("float32")
    df["site_id"] = df["site_id"].astype("int32")
    df = (df[["well", "source", "site_id", "date", "gwl", "measured"]]
          .sort_values(["well", "date"])
          .reset_index(drop=True))

    prov = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pool": name,
        "source": source,
        "cadence": cadence,
        "directory": str(directory.relative_to(paths.ROOT)),
        "files_found": n_total,
        "station_filter_kept": None if ids is None else len(ids),
        "n_wells": int(df["well"].nunique()),
        "n_rows": int(len(df)),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "interpolation": "none",
        "gap_filling": "none",
        "same_day_duplicates": "averaged",
        # GER only: hydrologist-reviewed fills, kept and flagged (measured=False).
        "imputed_rows_kept": n_imputed,
    }
    return df, prov


def write(name: str, *, force: bool = False, progress: bool = True) -> Path:
    """Build and persist one pool, skipping the work if it is already there."""
    out = paths.pool_parquet(name)
    if out.exists() and not force:
        print(f"  {name}: cached ({out.stat().st_size / 1e6:.1f} MB)")
        return out

    paths.ensure_dirs()
    df, prov = build(name, progress=progress)
    df.to_parquet(out, index=False)
    paths.pool_provenance(name).write_text(json.dumps(prov, indent=2))
    print(f"  {name}: {prov['n_wells']} wells, {prov['n_rows']:,} rows, "
          f"{prov['date_min']}..{prov['date_max']} -> {out.name} "
          f"({out.stat().st_size / 1e6:.1f} MB)")
    return out


def load(name: str, wells: list[str] | None = None) -> pd.DataFrame:
    """Read a pool back, optionally restricted to some wells."""
    filters = [("well", "in", list(wells))] if wells is not None else None
    return pd.read_parquet(paths.pool_parquet(name), filters=filters)


def load_variant(variant: str, wells: list[str] | None = None) -> pd.DataFrame:
    """Read every pool a variant is composed of, concatenated.

    ``well`` is the key throughout, never ``site_id``: DK and GER numbering
    collide (DK_1 and MW_1 both exist) and merging on the integer would splice
    two unrelated records into one series.
    """
    frames = [load(name, wells) for name in paths.VARIANT_POOLS[variant]]
    df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return df.sort_values(["well", "date"]).reset_index(drop=True)


def as_series(df: pd.DataFrame) -> dict[str, pd.Series]:
    """``{well: Series}`` view of a pool frame."""
    return {
        str(well): pd.Series(g["gwl"].to_numpy(), index=pd.DatetimeIndex(g["date"]))
        for well, g in df.groupby("well", sort=False)
    }


def cadence_days(s: pd.Series) -> float:
    """Median sampling step in days -- 1 for DK daily, 7 for anything weekly."""
    if len(s) < 2:
        return np.nan
    return float(np.median(np.diff(s.index.to_numpy()).astype("timedelta64[D]").astype(float)))
