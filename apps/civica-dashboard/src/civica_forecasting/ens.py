"""Forecasts driven by ECMWF's 15-day ensemble (open data, Google Cloud).

    python -m civica_forecasting.ens --run-dir <precip-only run> \
        --wells DK_35163 DK_35196 --out forecasts/ens_latest.csv

The ``ecmwf-open-data`` bucket carries the IFS ensemble (ENS): 50 perturbed
members at 0.25 deg, 15 days ahead, run four times a day, no credentials.
It has precipitation but no evaporation, so it drives models trained with
``forecast_vars: [precip]`` (the ``forecast_precip*`` arms of the w12p8
config). Compared with SEAS5 -- issued once a month, on average two weeks
old when used -- it is always fresh for the first two weeks.

HOW THE WEEKLY INPUT IS BUILT, per well and member. The origin is the well's
last row, the last completed Monday M (``update.py`` cuts there). The
horizon's days M+1 .. M+7*pred_len come from, in order:

  * days before the ENS run date R (already past, e.g. a Thursday run for a
    Monday origin): the gap-fill estimate (``gapfill.precip_estimate``: IFS
    HRES + DMI), the same for every member;
  * R .. R+14: the member's daily rain (00z run, 0-24 h accumulations);
  * later days: SEAS5, member by member, if an issuance on disk covers them,
    else the cell's ERA5 day-of-year climatology.

The model's weeks 1-2 are NOT independent of the inputs for weeks 3-8 (its
decoder attention is not causal: +3 std of rain in weeks 3-8 moved the smoke
model's week-1-2 output by 0.18 std), so the fill beyond day 15 is reported
per step (``ens_days``: days of that week from ENS) and should be SEAS5 when
possible (``update --forecast``).
"""

from __future__ import annotations

import argparse
import json
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from civica_forecasting.gapfill import CACHE as GAPFILL_CACHE
from civica_forecasting.gapfill import _climatology, precip_estimate
from gwl_data import paths

BUCKET = "ecmwf-open-data"
CACHE = GAPFILL_CACHE / "ens"
N_DAYS = 15                       # 0..360 h in 24 h steps
SEAS5_DIR = paths.ECMWF_FORECAST_DIR


def _fs():
    import gcsfs
    return gcsfs.GCSFileSystem(token="anon")


def _stem(run: pd.Timestamp, step: int) -> str:
    d = run.strftime("%Y%m%d")
    return f"{BUCKET}/{d}/00z/ifs/0p25/enfo/{d}000000-{step}h-enfo-ef"


def latest_run(before: pd.Timestamp | None = None, look_back: int = 5) -> pd.Timestamp:
    """The newest 00z ENS run on or before *before* whose 360 h step is out."""
    fs = _fs()
    day = pd.Timestamp(before or pd.Timestamp.now("UTC").tz_localize(None)).normalize()
    for _ in range(look_back):
        if fs.exists(_stem(day, 24 * N_DAYS) + ".index"):
            return day
        day -= pd.Timedelta(days=1)
    raise FileNotFoundError(f"no complete 00z ENS run in the {look_back} days before {before}")


def daily_members(run: pd.Timestamp, cells: list[tuple[float, float]],
                  threads: int = 16) -> dict[tuple[float, float], pd.DataFrame]:
    """Daily precipitation (m) per member for the 15 days from *run*, at each
    (lat, lon) grid point: {cell: DataFrame(index=days, columns=members)}.
    Cached per run and cell; reads only the tp fields (50 x 15 byte ranges,
    ~0.75 MB each)."""
    import eccodes

    CACHE.mkdir(parents=True, exist_ok=True)
    path = lambda c: CACHE / f"ens_{run:%Y%m%d}_{c[0]:.2f}N_{c[1]:.2f}E.parquet"
    out = {c: pd.read_parquet(path(c)) for c in cells if path(c).exists()}
    todo = [c for c in cells if c not in out]
    if not todo:
        return out
    fs = _fs()
    jobs = []
    for step in range(24, 24 * N_DAYS + 1, 24):
        stem = _stem(run, step)
        recs = [json.loads(line) for line in fs.cat(stem + ".index").decode().splitlines()
                if line.strip()]
        jobs += [(step, stem, r) for r in recs if r["param"] == "tp"]

    def read(job):
        step, stem, r = job
        gid = eccodes.codes_new_from_message(
            fs.cat_file(stem + ".grib2", start=r["_offset"], end=r["_offset"] + r["_length"]))
        try:
            vals = [eccodes.codes_grib_find_nearest(gid, lat, lon)[0]["value"] for lat, lon in todo]
        finally:
            eccodes.codes_release(gid)
        return step, int(r["number"]), vals

    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(read, jobs))
    days = pd.date_range(run, periods=N_DAYS, freq="D")
    for i, cell in enumerate(todo):
        cum = pd.DataFrame([(s, n, v[i]) for s, n, v in rows], columns=["step", "member", "tp"])
        cum = cum.pivot(index="step", columns="member", values="tp").sort_index()
        # Accumulated from the run start -> per UTC day (step 24k covers day k-1).
        daily = cum.diff().fillna(cum.iloc[[0]]).clip(lower=0.0)
        daily.index = days
        daily.columns = daily.columns.astype(str)
        daily.to_parquet(path(cell))
        out[cell] = daily
    return out


def _seas5_daily(days: pd.DatetimeIndex, lat: float, lon: float,
                 run: pd.Timestamp, seas5_dir: Path = SEAS5_DIR) -> pd.DataFrame | None:
    """SEAS5 daily precipitation (m) per member for *days*, from the newest
    issuance on or before *run* that covers all of them; None if there is none."""
    import xarray as xr

    paths = sorted(Path(seas5_dir).glob("forecast_*_total_precipitation.netcdf"))
    if not paths:
        return None
    da = xr.open_mfdataset(paths, combine="by_coords")
    da = da[next(iter(da.data_vars))].sel(latitude=lat, longitude=lon, method="nearest")
    refs = pd.to_datetime(da.forecast_reference_time.values).normalize()
    ok = refs[refs <= run]
    if len(ok) == 0:
        return None
    ref = ok.max()
    i = int(np.flatnonzero(refs == ref)[-1])
    cum = (da.isel(forecast_reference_time=i).transpose("number", "forecast_period")
           .load().values)
    # First period is lead 24 h (valid R+1 00z): daily value 0 is day R itself.
    daily = np.diff(np.asarray(cum, dtype=np.float64), axis=1,
                    prepend=np.zeros((cum.shape[0], 1)))
    idx = (days - ref).days.to_numpy()
    if idx.min() < 0 or idx.max() >= daily.shape[1]:
        return None
    frame = pd.DataFrame(daily[:, idx].T, index=days)
    return frame.loc[:, frame.notna().all()]          # drop NaN-padded members


def ens_forecast(fc, run: pd.Timestamp | str | None = None,
                 seas5_dir: Path = SEAS5_DIR, cells: dict | None = None,
                 precip: dict | None = None) -> pd.DataFrame:
    """Per-member forecasts from the latest window of every well in *fc*.

    *fc* is a ``Forecaster`` built with ``ensemble=False`` (the default) on a
    run trained with ``forecast_vars: [precip]``. Returns a long frame indexed
    ``(ts_id, forecast_origin, member, forecast_step)`` with ``pred`` (m),
    ``target_date``, ``ens_days`` (days of the week taken from ENS),
    ``beyond`` (source after day 15: seas5 / climatology) and, for pinball
    models, ``model_q*``.

    *cells* ({ts_id: (lat, lon)} of its ERA5 cell) and *precip* ({cell: daily
    ERA5 precipitation, m}) come from the service's store; without them both
    are read from the ERA5 files.
    """
    from gwl_forecast.module import level_index
    from gwl_data.era5_arco import MONTHLY_DIR
    from gwl_data.era5_zarr import ZARR_PATH, open_era5
    from gwl_data.extract_era5_to_stations import (
        ERA5_DIR,
        load_era5,
        sample_at_point,
    )

    ds, model = fc.dataset, fc.model
    if getattr(ds, "forecast_vars", None) != ["precip"] or not ds._mark_forecast_cols:
        raise ValueError(
            "ens_forecast needs a model trained with forecast_vars: [precip] and "
            f"forecast_in_mark (this one: forecast_vars={getattr(ds, 'forecast_vars', None)}); "
            "ENS has no evaporation to feed a two-variable model.")
    if fc.ensemble or not getattr(ds, "open_horizon", False):
        raise ValueError("build the Forecaster with ensemble=False and open_horizon=True")
    run = latest_run() if run is None else pd.Timestamp(run).normalize()

    if precip is not None:
        cell_of = {w: cells[w] for w in ds.mw_list}
        history = lambda lat, lon: precip[(lat, lon)].dropna()
    else:
        # the Zarr copy when there is one, else the netcdf files
        era5 = (open_era5() if ZARR_PATH.exists()
                else load_era5(ERA5_DIR, MONTHLY_DIR))["total_precipitation_sum"]
        ll = ds._lon_lat
        cell_of = {}
        for w in ds.mw_list:
            c = era5.sel(latitude=float(ll.at[w, "lat"]), longitude=float(ll.at[w, "lon"]),
                         method="nearest")
            cell_of[w] = (float(c.latitude), float(c.longitude))
        history = lambda lat, lon: sample_at_point(era5, lon, lat, "tp")["tp"].dropna()
    members = daily_members(run, sorted(set(cell_of.values())))

    L, P = ds.label_len, ds.pred_len
    fc_col = ds._data_cols.index("precipitation_pred")
    lvl = level_index(model)
    want_q = getattr(model, "quantiles", None) is not None
    frames = []
    model.eval()
    for j, w in enumerate(ds.mw_list):
        data = ds.well_data[w]
        s_begin = data["window_starts"][-1]
        origin = data["data_x_raw"].index[s_begin + ds.seq_len - 1]
        if not (origin < run <= origin + pd.Timedelta(days=7)):
            warnings.warn(f"{w}: ENS run {run.date()} is not within the week after the "
                          f"origin {origin.date()} -- update the data or pick a run.",
                          stacklevel=2)
        lat, lon = cell_of[w]
        days = pd.date_range(origin + pd.Timedelta(days=1), periods=7 * P, freq="D")
        ens = members[(lat, lon)]
        n_mem = ens.shape[1]
        daily = np.empty((len(days), n_mem))
        # 1. days already past at the run: one best estimate for all members
        hist = history(lat, lon)
        past = days[days < run]
        if len(past):
            daily[:len(past)] = precip_estimate(hist, lat, lon, past)[0][:, None]
        # 2. the run's 15 days
        in_ens = days[(days >= run) & (days <= ens.index.max())]
        daily[days.get_indexer(in_ens)] = ens.loc[in_ens].to_numpy()
        # 3. beyond: SEAS5 member by member, else climatology
        later = days[days > ens.index.max()]
        beyond = "none"
        if len(later):
            s5 = _seas5_daily(later, lat, lon, run, seas5_dir)
            if s5 is not None and s5.shape[1]:
                daily[days.get_indexer(later)] = s5.to_numpy()[:, np.arange(n_mem) % s5.shape[1]]
                beyond = "seas5"
            else:
                daily[days.get_indexer(later)] = _climatology(hist, later)[:, None]
                beyond = "climatology"
        weekly = daily.reshape(P, 7, n_mem).sum(axis=1)                  # (P, members)
        ens_days = np.isin(days, in_ens).reshape(P, 7).sum(axis=1)

        sc = ds.dynamic_scalers[w]
        x, y, xm, ym = (t.unsqueeze(0).repeat(n_mem, *[1] * t.dim())
                        for t in ds[ds.cutoffs[j + 1] - 1])
        ym = ym.clone()
        ym[:, L:L + P, -1] = torch.as_tensor(
            (weekly.T - sc.mean_[fc_col]) / sc.scale_[fc_col], dtype=ym.dtype)
        batch = [t.to(model.device) for t in (x, y, xm, ym)]
        if want_q:
            model.set_return_quantiles(True)
        try:
            with torch.no_grad():
                out = model.predict_step(batch, 0)
        finally:
            if want_q:
                model.set_return_quantiles(False)
        mean, scale = float(sc.mean_[lvl]), float(sc.scale_[lvl])
        pred = out[1].squeeze(-1).cpu().numpy() * scale + mean               # (members, P)
        steps = np.arange(1, P + 1)
        f = pd.DataFrame({
            "ts_id": w, "forecast_origin": origin,
            "member": np.repeat(ens.columns.astype(int), P),
            "forecast_step": np.tile(steps, n_mem),
            "target_date": np.tile(origin + pd.to_timedelta(7 * steps, unit="D"), n_mem),
            "pred": pred.ravel(),
            "precip_week_mm": weekly.T.ravel() * 1000,
            "ens_days": np.tile(ens_days, n_mem),
            "beyond": beyond,
            "ens_run": run,
        })
        if want_q:
            q = out[3]
            q = q.squeeze(2) if q.ndim == 4 else q                         # (members, P, n_q)
            q = q.cpu().numpy() * scale + mean
            for i, level in enumerate(model.quantiles):
                f[f"model_q{int(round(level * 100)):02d}"] = q[..., i].ravel()
        frames.append(f)
    return pd.concat(frames).set_index(["ts_id", "forecast_origin", "member", "forecast_step"])


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per well and step: ensemble median and 10/90 % of the member medians,
    plus the 10/90 % of the pooled model quantiles for pinball models."""
    g = df.groupby(level=["ts_id", "forecast_step"])
    out = pd.DataFrame({
        "target_date": g["target_date"].first(),
        "pred_median": g["pred"].median(),
        "pred_p10": g["pred"].quantile(0.1),
        "pred_p90": g["pred"].quantile(0.9),
        "precip_week_mm_median": g["precip_week_mm"].median(),
        "ens_days": g["ens_days"].first(),
        "beyond": g["beyond"].first(),
    })
    if "model_q10" in df and "model_q90" in df:
        out["pred_p10_incl_model"] = g["model_q10"].quantile(0.1)
        out["pred_p90_incl_model"] = g["model_q90"].quantile(0.9)
    return out


def main(argv=None) -> None:
    from civica_forecasting.load import load_forecaster

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="a run trained with forecast_vars: [precip]")
    p.add_argument("--wells", nargs="+", required=True)
    p.add_argument("--data-path", default="dynamic_forecast")
    p.add_argument("--ens-run", default=None, help="YYYY-MM-DD of the 00z run (default: latest)")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None, help="CSV for the per-member frame")
    a = p.parse_args(argv)
    fc = load_forecaster(a.run_dir, a.wells, data_path=a.data_path, data_end="2100",
                         device=a.device)
    df = ens_forecast(fc, run=a.ens_run)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out)
        summarise(df).to_csv(a.out.with_name(a.out.stem + "_summary.csv"))
    pd.set_option("display.width", 200)
    print(summarise(df).round(3).to_string())


if __name__ == "__main__":
    main()
