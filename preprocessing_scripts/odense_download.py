"""Download the Odense short-term forecasting dataset: hourly GWL + hourly rain.

Two public sources, neither needing credentials:

* **GWL** - WatsonC ``/data/timeseriesV2/{ts_id}`` with ``agg=hour``. The five
  Odense sensors (installed 2025-11-05..20) return complete hourly records with
  **0.0% gaps**; the same endpoint is what ``denmark_static_features`` already
  uses, only pinned to ``agg=day`` there.
* **Rain** - DMI Open Data metObs ``precip_past1h`` at station 06126 (Aarslev,
  11.6 km), hourly and complete since 2016-01-01. The API answers without an
  api-key; one is accepted if ``dmi_api_key`` is in the environment.

  Rain and radiation are pulled from ``--weather-start`` (default two years
  before the wells) so pastas has real forcing during its warmup. Starting them
  with the sensors leaves the warmup with zero days of data, pastas fills it in,
  and the fitted response memory and noise timescale come out longer than the
  record - a model that explains the series as correlated noise and forecasts
  no better than persistence.
* **Evaporation** - DERIVED, because DMI publishes none. Neither metObs nor
  climateData carries an evaporation parameter (checked: metObs has no
  ``*evap*`` at all, climateData's 56 parameters none either). So reference
  evapotranspiration is computed here by the **Makkink** formula, the Danish /
  Dutch standard, from global radiation and temperature at station 06126
  (Aarslev, 11.6 km), the same station the rain comes from:

      ET0 = 0.65 * s/(s + gamma) * K_in / lambda      [mm/d]

  with ``s`` the slope of the saturation vapour pressure curve at daily mean
  temperature, gamma = 0.0665 kPa/degC, lambda = 2.45 MJ/kg. Sanity: 4.7-9.2 mm
  per winter month rising to ~107 mm in June/July, 500 mm over the record -
  right for Denmark, where annual reference ET is ~550-600 mm.

  Note the resulting water balance: 302 mm rain against 500 mm ET0. That deficit
  is real, not a unit error - civica independently placed this window at the
  10th percentile of Nov-Jun recharge since 2005 (z = -0.98).

WHY BOTH DAILY AND HOURLY ARE WRITTEN
-------------------------------------
Hourly is the right thing to *download*: it comes gap-free, the daily means are
then exact rather than assumed, and the sub-daily behaviour can be checked
instead of guessed. It is not obviously the right thing to *model*. Measured on
these five wells the hourly signal is essentially smooth: the standard deviation
of 1 h differences is 50-100x smaller than the record's own spread, lag-1
autocorrelation is 1.000 to three decimals, and the mean diurnal cycle spans
5-12 mm. The dynamics are days to weeks, so an hourly pastas fit would spend its
response function on noise while trying to identify a week-scale memory from a
nine-month record.

Both resolutions are therefore written, and ``baselines_pastas_odense.py``
defaults to the daily one. Switching is a flag, not a re-download.

    python preprocessing_scripts/odense_download.py
    python preprocessing_scripts/odense_download.py --start 2025-11-01
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

WATSON_URL = "https://api.calypso.watsonc.dk"
DMI_URL = "https://dmigw.govcloud.dk/v2/metObs/collections/observation/items"

# The five Odense sensors, from civica's target set. DK_28399 is deliberately
# absent: it is the long-record donor well and is 95.9% empty at hourly
# resolution, so it belongs to the climatology work, not here.
ODENSE_WELLS = [35163, 35196, 35229, 35230, 35262]

# One station for all three drivers: 06126 carries precip_past1h AND
# radia_glob_past1h AND temp_dry, hourly and complete since 2016-01-01
# (92,000 values, ~8,600/yr). The nearer 05408 (8.6 km) only starts 2019-05-16
# and 06120 stops in 2018 -- with 05408 the whole pre-2019 warmup was missing,
# which was first misread as an API truncation. Same station for rain and
# radiation also removes any spatial offset between the two drivers.
RAIN_STATION = "06126"          # Aarslev, 11.6 km
EVAP_STATION = "06126"          # same station
OUT = Path("dataset/groundwater/odense")


def fetch_gwl(ts_id: int, start: str, stop: str) -> pd.Series:
    """Hourly mean GWL for one WatsonC series, tz-aware UTC."""
    r = requests.get(f"{WATSON_URL}/data/timeseriesV2/{ts_id}",
                     params={"start": start, "stop": stop,
                             "agg": "hour", "aggfunc": "avg"}, timeout=120)
    r.raise_for_status()
    d = r.json()
    if not d.get("x"):
        return pd.Series(dtype=float, name=f"DK_{ts_id}")
    # The API mixes +01:00/+02:00 offsets across the DST boundary, so parsing
    # without utc=True raises "Mixed timezones detected".
    s = pd.Series(d["y"], index=pd.to_datetime(d["x"], utc=True)).dropna()
    s.name = f"DK_{ts_id}"
    return s.sort_index()


def fetch_obs(station: str, param: str, start: str, stop: str,
              chunk_months: int = 12) -> pd.Series:
    """One metObs parameter as a tz-aware UTC series, fetched in chunks.

    DMI caps a response and says nothing about it: asking for 2017-2022 in one
    request silently returns data from 2019-05 onward only, which looks like a
    station that started late rather than a truncated answer. Requesting fixed
    windows and concatenating removes the guesswork -- if a window really is
    empty, that is now a property of the station and not of the request size.
    """
    edges = pd.date_range(start, stop, freq=f"{chunk_months}MS", tz="UTC")
    edges = pd.DatetimeIndex([pd.Timestamp(start, tz="UTC"), *edges,
                              pd.Timestamp(stop, tz="UTC")]).unique().sort_values()
    parts = []
    for a, b in zip(edges[:-1], edges[1:]):
        params = {"stationId": station, "parameterId": param,
                  "datetime": f"{a.strftime('%Y-%m-%dT%H:%M:%SZ')}/"
                              f"{b.strftime('%Y-%m-%dT%H:%M:%SZ')}",
                  "limit": 300000}
        if key := os.environ.get("dmi_api_key"):
            params["api-key"] = key
        r = requests.get(DMI_URL, params=params, timeout=300)
        r.raise_for_status()
        feats = r.json().get("features", [])
        if feats:
            parts.append(pd.Series(
                {pd.Timestamp(f["properties"]["observed"]): f["properties"]["value"]
                 for f in feats}))
    if not parts:
        return pd.Series(dtype=float)
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated()]          # chunk edges overlap by one timestamp
    s.index = pd.to_datetime(s.index, utc=True)
    return s


def fetch_rain(station: str, start: str, stop: str) -> pd.Series:
    """Hourly precipitation sum [mm] from DMI metObs."""
    return fetch_obs(station, "precip_past1h", start, stop).rename("rain_mm")


def makkink_et0(station: str, start: str, stop: str) -> tuple[pd.Series, pd.Series]:
    """Daily Makkink reference ET [mm/d], plus an hourly disaggregation.

    The 0.65 coefficient is calibrated for DAILY totals, so the daily value is
    the canonical one. The hourly series is that daily total split by each
    hour's share of the day's global radiation - a disaggregation, not an
    independent hourly estimate. Hours without radiation get zero, which is
    physically right for a radiation-driven formula.
    """
    rad = fetch_obs(station, "radia_glob_past1h", start, stop)   # W/m2, hourly
    tmp = fetch_obs(station, "temp_dry", start, stop)            # degC, 10-min
    if rad.empty or tmp.empty:
        raise RuntimeError(f"station {station}: radiation or temperature missing")

    rad_d = rad.resample("D").mean() * 0.0864          # W/m2 -> MJ/m2/d
    t_d = tmp.resample("D").mean()
    slope = (4098 * (0.6108 * np.exp(17.27 * t_d / (t_d + 237.3)))
             / (t_d + 237.3) ** 2)                     # kPa/degC
    et0_d = (0.65 * slope / (slope + 0.0665) * rad_d / 2.45).clip(lower=0)
    et0_d.name = "et0_mm"

    day_sum = rad.resample("D").sum()
    share = (rad / rad.resample("D").transform("sum").replace(0, np.nan)).fillna(0.0)
    et0_h = (share * et0_d.reindex(rad.index, method="ffill")).rename("et0_mm")
    return et0_d, et0_h


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2025-11-01",
                   help="Start of the GWL download (the sensors exist from "
                        "2025-11-05..20; nothing earlier is available).")
    p.add_argument("--weather-start", default="2016-01-01",
                   help="Start of the RAIN/RADIATION download. Deliberately "
                        "earlier than --start: pastas needs real stresses "
                        "BEFORE the first observation to warm up its response "
                        "function. With both starting together the warmup has "
                        "zero days of forcing and pastas fabricates it, which "
                        "drives recharge_a and noise_alpha to values longer "
                        "than the record itself. DMI serves years back, so "
                        "this costs only download time.")
    p.add_argument("--stop", default=pd.Timestamp.now("UTC").strftime("%Y-%m-%d"))
    p.add_argument("--station", default=RAIN_STATION)
    p.add_argument("--evap-station", default=EVAP_STATION)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[odense] wells {args.start} .. {args.stop}  |  "
          f"weather {args.weather_start} .. {args.stop}")

    series = {}
    for ts in ODENSE_WELLS:
        s = fetch_gwl(ts, args.start, args.stop)
        if s.empty:
            print(f"  DK_{ts}: EMPTY - skipped")
            continue
        span = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
        print(f"  DK_{ts}: {len(s):5d} h  {s.index.min().date()}..{s.index.max().date()}  "
              f"gaps {100 * (1 - len(s) / len(span)):.1f}%")
        series[s.name] = s
    if not series:
        raise SystemExit("no GWL series returned - check the WatsonC endpoint")
    gwl_h = pd.DataFrame(series).sort_index()

    rain_h = fetch_rain(args.station, args.weather_start, args.stop)
    span = pd.date_range(rain_h.index.min(), rain_h.index.max(), freq="h", tz="UTC")
    print(f"  rain {args.station}: {len(rain_h):5d} h  gaps "
          f"{100 * (1 - len(rain_h) / len(span)):.1f}%  sum {rain_h.sum():.0f} mm")

    # Reindex rain onto a complete hourly grid; a missing hour means "no report",
    # and for a *sum* the only defensible fill is 0 - carrying the previous value
    # forward would invent rain. Flagged so the gap share stays auditable.
    rain_h = rain_h.reindex(span)
    rain_missing = rain_h.isna()
    rain_h = rain_h.fillna(0.0)

    et0_d, et0_h = makkink_et0(args.evap_station, args.weather_start, args.stop)
    print(f"  evap {args.evap_station}: Makkink ET0 {et0_d.sum():.0f} mm over "
          f"{et0_d.notna().sum()} d (mean {et0_d.mean():.2f} mm/d)")
    print(f"  water balance over the record: {rain_h.sum():.0f} mm rain - "
          f"{et0_d.sum():.0f} mm ET0 = {rain_h.sum() - et0_d.sum():+.0f} mm")

    hourly = gwl_h.join([rain_h, et0_h], how="outer")
    hourly["rain_missing"] = rain_missing.reindex(hourly.index).fillna(True).astype(int)
    hourly.index.name = "datetime"
    hourly.to_csv(args.out / "odense_hourly.csv")

    # Daily: GWL as the mean of its 24 values (exact, since coverage is complete),
    # rain as the sum. Both on UTC days to match the download.
    # rain_missing (pre-fill) - NOT rain_h.isna(), which is all-False after the
    # fillna above and would silently report a gapless record.
    daily = pd.concat([gwl_h.resample("D").mean(),
                       rain_h.resample("D").sum().rename("rain_mm"),
                       et0_d,
                       rain_missing.resample("D").sum().rename("rain_missing_h")],
                      axis=1, sort=True)
    daily.index.name = "date"
    daily.to_csv(args.out / "odense_daily.csv")

    print(f"\nwrote {args.out}/odense_hourly.csv  {hourly.shape}")
    print(f"wrote {args.out}/odense_daily.csv   {daily.shape}")
    print("\nDaily summary:")
    print(daily.describe().loc[["count", "mean", "min", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
