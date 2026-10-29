"""Fill the days ERA5 does not have yet, so forecasts start at the last full week.

ERA5 (via ARCO) runs ~6 days behind; the sensors report up to yesterday. Left
alone, a well's usable record ends where ERA5 does, and the forecast origin
falls a week behind. Instead, every weather column is filled for the missing
days up to the last completed Monday (the end of the last full W-MON bin; the
running week would enter the weekly resample as a short, low-rain row), by
the rule that measured best for it.

MEASURED (Odense ERA5 cell, weekly values the model sees; error in units of the
variable's weekly std with 6 of 7 days filled; rules fitted 2016-2020,
scored 2021-2026 / IFS 2024-2026 -- the analysis behind this module):

    column                            rule                              error
    total_precipitation_sum           mean(IFS HRES, DMI grid linear)   0.38
    2m_temperature_mean / max / min   DMI grid, per-month linear        0.04 / 0.04 / 0.08
    relative_humidity_mean            DMI grid, per-month linear        0.17
    potential_evaporation_sum         DMI Makkink, per-month linear     0.14
    soil_temperature_level_1_mean     DMI mean temperature, linear      0.08
    sub_surface_runoff / runoff /     last known value                  0.05 / 0.21 / 0.38
      volumetric_soil_water_layer_1
    evaporation_sum, snow_*           ERA5 day-of-year climatology      0.30, 0.7-0.9

Sources, both free and keyless:
  * DMI climateData 10 km grid (opendataapi.dmi.dk), averaged over the DMI
    cells inside the well's ERA5 cell; values arrive the same day.
  * IFS HRES 00z run, 0-24 h precipitation, at the ERA5 grid point, from the
    public ``ecmwf-open-data`` bucket (needs the ``alternative-sources`` extra:
    gcsfs + eccodes). Without it, precipitation uses DMI alone (error 0.45).

The per-month DMI -> ERA5 maps and the climatology are fitted per ERA5 cell on
every update, from the cell's full ERA5 x DMI overlap (2016 on). Downloads are
cached under ``dataset/denmark_data/gapfill/`` and only new days are fetched.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from gwl_data import paths

CACHE = paths.DK_ROOT / "gapfill"
DMI_URL = "https://opendataapi.dmi.dk/v2/climateData/collections/10kmGridValue/items?"
DMI_START = "2016-01-01"
# DMI parameter -> converter onto the ERA5 column's units.
DMI_PARAMS = {
    "acc_precip": lambda v: v / 1000,                    # mm -> m
    "mean_temp": lambda v: v + 273.15,                   # degC -> K
    "max_temp_w_date": lambda v: v + 273.15,
    "min_temp": lambda v: v + 273.15,
    "mean_relative_hum": lambda v: v,                    # %
    "pot_evaporation_makkink": lambda v: v / 1000,       # mm; sign handled by the fit
}
# ERA5 column (extract_era5_to_stations names) -> DMI predictor for the
# per-month linear map.
LINEAR = {
    "total_precipitation_sum": "acc_precip",
    "2m_temperature_mean": "mean_temp",
    "2m_temperature_max": "max_temp_w_date",
    "2m_temperature_min": "min_temp",
    "relative_humidity_mean": "mean_relative_hum",
    "potential_evaporation_sum": "pot_evaporation_makkink",
    "soil_temperature_level_1_mean": "mean_temp",
}
PERSIST = {"sub_surface_runoff_sum", "runoff_sum", "surface_runoff_sum",
           "volumetric_soil_water_layer_1_mean"}
# Everything else (evaporation_sum, snow_*) falls back to climatology.


def last_full_week_end(day: pd.Timestamp) -> pd.Timestamp:
    """The last Monday on or before *day*: the end of the last complete W-MON bin."""
    day = pd.Timestamp(day).normalize()
    return day - pd.Timedelta(days=day.dayofweek)


# ---------------------------------------------------------------------------
# Sources, cached per ERA5 cell
# ---------------------------------------------------------------------------
def _cell_tag(lat: float, lon: float) -> str:
    return f"{lat:.2f}N_{lon:.2f}E"


_DMI_MEMO: dict[tuple, pd.DataFrame] = {}


def dmi_cell(lat: float, lon: float, end: pd.Timestamp) -> pd.DataFrame:
    """Daily DMI 10 km grid values averaged over the ERA5 cell centred on
    (lat, lon), one column per DMI parameter in ERA5 units, DMI_START..end.
    Memoised per process and day: always fetched up to today (DMI publishes
    same-day), so the gap fill and the rain estimate -- which ask for
    different end dates -- share one fetch per cell."""
    today = pd.Timestamp.now().normalize()
    key = (round(lat, 3), round(lon, 3), today)
    if key not in _DMI_MEMO:
        _DMI_MEMO[key] = _dmi_cell(lat, lon, max(pd.Timestamp(end).normalize(), today))
    return _DMI_MEMO[key]


def _dmi_cell(lat: float, lon: float, end: pd.Timestamp) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"dmi_{_cell_tag(lat, lon)}.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    # Re-fetch the last 30 cached days too: DMI replaces preliminary values
    # with quality-controlled ones within a few weeks.
    start = (pd.Timestamp(DMI_START) if have.empty
             else have.index.max() - pd.Timedelta(days=30))
    bbox = f"{lon - 0.125},{lat - 0.125},{lon + 0.125},{lat + 0.125}"

    def fetch(job) -> list[tuple]:
        param, a = job
        b = min(pd.Timestamp(year=a.year + 1, month=1, day=1), end + pd.Timedelta(days=1))
        q = urllib.parse.urlencode({
            "parameterId": param, "timeResolution": "day", "limit": 300000, "bbox": bbox,
            "datetime": f"{a:%Y-%m-%d}T00:00:00Z/{b:%Y-%m-%d}T00:00:00Z"})
        with urllib.request.urlopen(DMI_URL + q, timeout=300) as r:
            feats = json.load(r).get("features", [])
        return [(param, f["properties"]["from"][:10], f["properties"]["value"]) for f in feats]

    # one request per parameter and year; a new cell's history since DMI_START
    # is ~60 of them, ~6 min one after another, so several at once
    years = pd.date_range(start, end, freq="YS").union([start]).sort_values()
    with ThreadPoolExecutor(8) as ex:
        rows = [r for part in ex.map(fetch, [(p, a) for p in DMI_PARAMS for a in years])
                for r in part]
    new = pd.DataFrame(rows, columns=["param", "date", "value"])
    if not new.empty:
        new = new.groupby(["date", "param"])["value"].mean().unstack("param")
        new.index = pd.to_datetime(new.index)
        for p, conv in DMI_PARAMS.items():
            if p in new:
                new[p] = conv(new[p])
        have = pd.concat([have[have.index < new.index.min()], new]) if not have.empty else new
        have.sort_index().to_parquet(path)
    return have.sort_index()


def ifs_precip(lat: float, lon: float, days: pd.DatetimeIndex) -> pd.Series:
    """IFS HRES 00z 0-24 h precipitation (m) per UTC day at the grid point
    nearest (lat, lon); NaN for days the bucket lacks. Empty without the
    alternative-sources extra."""
    try:
        import eccodes
        import gcsfs
    except ImportError:
        warnings.warn("gcsfs/eccodes missing (alternative-sources extra): "
                      "precipitation gap fill uses DMI only.", stacklevel=2)
        return pd.Series(np.nan, index=days)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"ifs_tp_{_cell_tag(lat, lon)}.parquet"
    have = pd.read_parquet(path)["tp"] if path.exists() else pd.Series(dtype=float)
    fs = gcsfs.GCSFileSystem(token="anon")
    got = {}
    for day in days.difference(have.dropna().index):
        d = day.strftime("%Y%m%d")
        for sub in ("ifs/0p25", "0p25"):
            stem = f"ecmwf-open-data/{d}/00z/{sub}/oper/{d}000000-24h-oper-fc"
            try:
                recs = [json.loads(line) for line in fs.cat(stem + ".index").decode().splitlines()
                        if line.strip()]
            except FileNotFoundError:
                continue
            r = next(r for r in recs if r["param"] == "tp")
            gid = eccodes.codes_new_from_message(
                fs.cat_file(stem + ".grib2", start=r["_offset"], end=r["_offset"] + r["_length"]))
            try:
                got[day] = eccodes.codes_grib_find_nearest(gid, lat, lon)[0]["value"]
            finally:
                eccodes.codes_release(gid)
            break
    if got:
        have = pd.concat([have, pd.Series(got)]).sort_index()
        have = have[~have.index.duplicated(keep="last")]
        have.rename("tp").to_frame().to_parquet(path)
    return have.reindex(days)


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------
def _climatology(era5: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    doy = np.minimum(era5.index.dayofyear, 365)
    c = era5.groupby(doy).mean().reindex(range(1, 366))
    c = pd.concat([c.iloc[-15:], c, c.iloc[:15]]).rolling(31, center=True, min_periods=1).mean()
    c = c.iloc[15:-15]
    return c.loc[np.minimum(days.dayofyear, 365)].to_numpy()


def _linear(era5: pd.Series, dmi: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Per-calendar-month least squares ERA5 ~ a + b * DMI over the overlap."""
    both = pd.concat([era5.rename("y"), dmi.rename("x")], axis=1).dropna()
    out = np.full(len(days), np.nan)
    for i, day in enumerate(days):
        m = both[both.index.month == day.month]
        x = dmi.get(day, np.nan)
        if len(m) >= 30 and np.isfinite(x):
            b, a = np.polyfit(m["x"], m["y"], 1)
            out[i] = a + b * x
    return out


def precip_estimate(hist: pd.Series, lat: float, lon: float,
                    days: pd.DatetimeIndex) -> tuple[np.ndarray, str]:
    """Best estimate of ERA5 precipitation (m/day) on *days* that ERA5 does
    not cover yet: mean of IFS HRES 0-24 h rain and the DMI grid mapped per
    month on *hist* (the cell's ERA5 precipitation), climatology where both
    are missing. Returns (values, rule)."""
    dmi = dmi_cell(lat, lon, days.max())
    ifs = ifs_precip(lat, lon, days).to_numpy()
    lin = (_linear(hist, dmi["acc_precip"], days) if "acc_precip" in dmi
           else np.full(len(days), np.nan))
    # IFS and DMI miss ERA5 partly independently: their mean beats either
    # alone (0.38 vs 0.45 / 0.46).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        vals = np.nanmean(np.vstack([lin, ifs]), axis=0)
    rule = "mean(IFS, DMI linear)" if np.isfinite(ifs).any() else "DMI linear"
    gaps = ~np.isfinite(vals)
    if gaps.any():
        vals[gaps] = _climatology(hist, days)[gaps]
        rule += f" ({int(gaps.sum())} day(s) climatology)"
    return vals, rule


def fill_gap(weather: pd.DataFrame, lat: float, lon: float,
             end: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Extend daily ERA5 *weather* (one column per ERA5 variable, as
    ``era5_frame`` returns it, for the ERA5 cell centred on lat/lon) to *end*.

    Returns the extended frame and a report {column: rule used}. Days that
    already have ERA5 are never touched.
    """
    known = weather.dropna(how="any")
    last = known.index.max()
    days = pd.date_range(last + pd.Timedelta(days=1), end, freq="D")
    if len(days) == 0:
        return weather.loc[:end], {}
    dmi = dmi_cell(lat, lon, end)
    filled = pd.DataFrame(index=days, columns=weather.columns, dtype=float)
    report = {}
    for col in weather.columns:
        hist = known[col]
        clim = _climatology(hist, days)
        if col == "total_precipitation_sum":
            vals, report[col] = precip_estimate(hist, lat, lon, days)
        elif col in LINEAR and LINEAR[col] in dmi:
            vals = _linear(hist, dmi[LINEAR[col]], days)
            report[col] = "DMI linear"
            gaps = ~np.isfinite(vals)
            if gaps.any():
                vals[gaps] = clim[gaps]
                report[col] += f" ({int(gaps.sum())} day(s) climatology)"
        elif col in PERSIST:
            vals = np.full(len(days), hist.iloc[-1])
            report[col] = "last known value"
        else:
            vals = clim
            report[col] = "climatology"
        filled[col] = vals
    return pd.concat([known, filled]), report
