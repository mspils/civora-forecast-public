"""Bring specific Danish wells up to date for forecasting.

    python -m civica_forecasting.update DK_35163 DK_35196 DK_35229
    python -m civica_forecasting.update 35163 35196 --forecast      # + ECMWF
    python -m civica_forecasting.update DK_35163 --dry-run          # show plan only
    python -m civica_forecasting.update DK_35163 --skip-download    # re-join only

Three steps, each reusing the general tooling in ``gwl_data/``:

1. **GWL** -- the whole daily record of each well from WatsonC
   (``WatsonCAPI.get_gwl_timeseries``), written to ``dynamic_forecast_gwl/``.
2. **ERA5** -- by default (``--era5-source arco``) monthly files from
   ARCO-ERA5 on Google Cloud (``era5_arco``) for everything after the last
   day the yearly CDS files in ``era5_dk/`` cover: ~3 min per month, no queue,
   no credentials, identical values (verified against the CDS files). With
   ``--era5-source cds``, ``era5_download`` re-fetches the missing or
   stale yearly files instead (``cds_url`` / ``cds_key`` in ``.env``; hours).
   ``--forecast`` also fetches this year's ECMWF seasonal forecasts
   (``forecast_download``, CDS, one file per monthly issuance), which the
   ``ensemble=True`` loader reads.
3. **Join** -- ERA5 at the nearest grid point, as ``extract_era5_to_stations``
   does, written to ``dynamic_forecast/``. The days ERA5 lags behind are
   filled up to the last completed Monday (``gapfill.py``; DMI grid + IFS
   rain, logged in ``_gapfill.json``) and the record cut there. The dataset
   skips any well with a NaN anywhere, so each file is cut to its last
   gap-free stretch; GWL gaps up to ``--max-gap`` days are interpolated.

The output goes to directories of its own on purpose. ``dynamic/`` is what the
runs trained on; rewriting it would change the scalers of every trained well.
Load with::

    load_forecaster(run_dir, wells, data_path="dynamic_forecast", data_end="2100")

Only Danish wells: German (HYRAS/DWD) and Husum inputs come from other
pipelines. A well also needs a row in the Danish static table, which
``denmark_static_features`` builds.
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from civica_forecasting.gapfill import fill_gap, last_full_week_end
from gwl_data import paths
from gwl_data.era5_arco import MONTHLY_DIR
from gwl_data.era5_download import download_era5
from gwl_data.extract_era5_to_stations import (
    ERA5_DIR,
    STATIC_CSV,
    era5_frame,
    load_era5,
)
from gwl_data.forecast_download import download_forecast

DK_ROOT = paths.DK_ROOT
GWL_OUT = DK_ROOT / "dynamic_forecast_gwl"
DYN_OUT = DK_ROOT / "dynamic_forecast"


def normalise_ids(wells: list[str]) -> list[str]:
    out = []
    for w in wells:
        w = w if w.startswith("DK_") else f"DK_{w}"
        if not w[3:].isdigit():
            raise SystemExit(f"{w}: only Danish WatsonC ids (DK_<number>) are supported.")
        out.append(w)
    return list(dict.fromkeys(out))


def locations(wells: list[str]) -> pd.DataFrame:
    """lon/lat per well from the static table; a well without a row there has
    no static features either and could not be forecast anyway."""
    sdf = pd.read_csv(STATIC_CSV, index_col=0)
    sdf.index = pd.Index(("DK_" + sdf["ts_id"].astype(str)).to_numpy(dtype=object))
    missing = [w for w in wells if w not in sdf.index]
    if missing:
        raise SystemExit(
            f"{missing} have no row in {STATIC_CSV}. Their static features have "
            "to be computed first (gwl_data/denmark_static_features.py).")
    return sdf.loc[wells, ["lon", "lat"]]


def fetch_gwl(wells: list[str], start: str) -> dict[str, pd.Series]:
    from gwl_data.denmark_static_features import WatsonCAPI

    api = WatsonCAPI()
    stop = (pd.Timestamp.now() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    out = {}
    for w in wells:
        df = api.get_gwl_timeseries(int(w[3:]), start=start, stop=stop)
        if df.empty:
            print(f"  {w}: WatsonC returned nothing - skipped")
            continue
        # already one value per local calendar day (get_gwl_timeseries)
        s = df["GWL"].groupby(level=0).median().dropna()
        out[w] = s
        print(f"  {w}: {len(s):5d} days  {s.index[0].date()} .. {s.index[-1].date()}")
    return out


def cds_covered_until() -> pd.Timestamp | None:
    """Last day every yearly CDS file in ``era5_dk/`` covers, or None if
    there are none. A newest year with a variable missing counts as not
    covered at all."""
    import xarray as xr

    from gwl_data.era5_download import _DOWNLOAD_SPECS

    years = sorted({int(p.name[5:9]) for p in ERA5_DIR.glob("era5_[0-9][0-9][0-9][0-9]_*.nc")})
    if not years:
        return None
    ends = []
    for var, _stat, suffix in _DOWNLOAD_SPECS:
        f = ERA5_DIR / f"era5_{years[-1]}_{var}_{suffix}.nc"
        if not f.exists():
            return pd.Timestamp(year=years[-1] - 1, month=12, day=31)
        with xr.open_dataset(f) as ds:
            ends.append(pd.Timestamp(ds["valid_time"].values.max()).normalize())
    return min(ends)


def join(gwl: pd.Series, era5: dict | None, lon: float, lat: float, max_gap: int,
         gap_fill: int = 0, weather: pd.DataFrame | None = None,
         cell: tuple[float, float] | None = None) -> tuple[pd.DataFrame, dict]:
    """GWL + ERA5 on a daily grid, cut to the last stretch without NaNs.

    With *gap_fill* > 0 the weather is first extended to the last completed
    Monday on or before the last GWL day (``gapfill.fill_gap``), provided that
    is at most *gap_fill* days past the end of ERA5, and the record is cut
    there. *weather* is the cell's ``era5_frame`` if the caller already has
    it, and *cell* its grid point (lat, lon); with both, *era5* is not read
    (the service passes the store's ERA5). Returns the frame and a report of
    what was filled."""
    if weather is None:
        weather = era5_frame(era5, lon, lat)
    report = {}
    if gap_fill > 0:
        if cell is None:
            c = era5["total_precipitation_sum"].sel(longitude=lon, latitude=lat, method="nearest")
            cell = (float(c.latitude), float(c.longitude))
        end = last_full_week_end(gwl.index[-1])
        era5_end = weather.dropna().index.max()
        n = (end - era5_end).days
        if 0 < n <= gap_fill:
            weather, rules = fill_gap(weather, cell[0], cell[1], end)
            report = {"era5_until": str(era5_end.date()), "filled_until": str(end.date()),
                      "rules": rules}
        elif n > gap_fill:
            report = {"skipped": f"{n} days past ERA5 ({era5_end.date()}) exceed "
                                 f"--gap-fill {gap_fill}; update ERA5 first"}
        weather = weather.loc[:end]
    idx = pd.date_range(gwl.index[0], gwl.index[-1], freq="D", name="date")
    df = gwl.reindex(idx).to_frame("GWL")
    if max_gap > 0:
        df = df.interpolate(method="linear", limit=max_gap, limit_area="inside")
    df = df.join(weather, how="left")
    gaps = df.isna().any(axis=1).to_numpy()
    if gaps.all():
        return df.iloc[:0], report
    last_gap = gaps.nonzero()[0]
    # Trailing NaNs (ERA5 latency, or the running week) are cut off first,
    # then everything up to the last remaining gap.
    end = len(df) - int(gaps[::-1].argmin())
    inner = last_gap[last_gap < end]
    begin = inner[-1] + 1 if len(inner) else 0
    return df.iloc[begin:end], report


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wells", nargs="+", help="DK_<id> or bare WatsonC ts_ids")
    p.add_argument("--start", default="1990-01-01", help="first GWL date requested")
    p.add_argument("--max-gap", type=int, default=21,
                   help="interpolate interior GWL gaps up to N days (as extract_era5_to_stations)")
    p.add_argument("--era5-source", choices=["arco", "cds"], default="arco",
                   help="arco: monthly top-up from Google Cloud after the CDS yearly "
                        "files end (minutes); cds: refresh the yearly files (hours)")
    p.add_argument("--forecast", action="store_true",
                   help="also fetch this year's ECMWF seasonal forecasts (CDS)")
    p.add_argument("--skip-download", action="store_true",
                   help="no ERA5/ECMWF downloads; re-join from the files on disk")
    p.add_argument("--dry-run", action="store_true",
                   help="fetch GWL and list the ERA5/ECMWF downloads needed, write nothing")
    p.add_argument("--gap-fill", type=int, default=10, metavar="DAYS",
                   help="fill up to DAYS of weather past the end of ERA5, up to the last "
                        "completed Monday (civica_forecasting/gapfill.py); 0 disables")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if not args.dry_run else logging.WARNING)

    wells = normalise_ids(args.wells)
    locs = locations(wells)

    print("GWL (WatsonC):")
    gwl = fetch_gwl(wells, args.start)
    if not gwl:
        raise SystemExit("no GWL returned")

    verb = "to download" if args.dry_run else "downloaded"
    if not args.skip_download and args.era5_source == "arco":
        from gwl_data.era5_arco import download_era5_arco

        covered = cds_covered_until()
        start = (covered + pd.Timedelta(days=1) if covered is not None
                 else pd.Timestamp(min(s.index[0] for s in gwl.values())).normalize())
        todo = download_era5_arco(start, pd.Timestamp.now().normalize(), dry_run=args.dry_run)
        print(f"ERA5 (ARCO) from {start.date()}: {len(todo)} monthly file(s) {verb}")
    elif not args.skip_download:
        era5_years = sorted(int(p.name[5:9]) for p in ERA5_DIR.glob("era5_*_total_precipitation_sum.nc"))
        first = max(min(s.index[0].year for s in gwl.values()), era5_years[0] if era5_years else 0)
        years = list(range(first, pd.Timestamp.now().year + 1))
        todo = download_era5(years=years, dry_run=args.dry_run)
        print(f"ERA5 (CDS) {years[0]}-{years[-1]}: {len(todo)} file(s) {verb}"
              + (f", e.g. {todo[:3]}" if todo else ""))
    if args.forecast and not args.skip_download:
        todo = download_forecast(years=[pd.Timestamp.now().year], dry_run=args.dry_run)
        print(f"ECMWF forecasts: {len(todo)} file(s) {verb}")
    if args.dry_run:
        return

    GWL_OUT.mkdir(parents=True, exist_ok=True)
    DYN_OUT.mkdir(parents=True, exist_ok=True)
    era5 = load_era5(ERA5_DIR, MONTHLY_DIR)
    print(f"Join -> {DYN_OUT}/")
    reports = {}
    for w, s in gwl.items():
        s.rename("GWL").rename_axis("date").to_frame().to_csv(GWL_OUT / f"{w}.csv")
        out, report = join(s, era5, float(locs.at[w, "lon"]), float(locs.at[w, "lat"]),
                           args.max_gap, gap_fill=args.gap_fill)
        reports[w] = report
        if out.empty:
            print(f"  {w}: no gap-free stretch with ERA5 coverage - not written")
            continue
        out.to_csv(DYN_OUT / f"{w}.csv")
        lost = (s.index[-1] - out.index[-1]).days
        note = (f"  (weather filled {report['era5_until']} -> {report['filled_until']})"
                if "filled_until" in report else f"  ({report['skipped']})" if report else "")
        print(f"  {w}: {len(out):5d} days  {out.index[0].date()} .. {out.index[-1].date()}"
              + (f"  ({lost} newest GWL days not used)" if lost else "") + note)
    # Which days of which file are not ERA5, and by which rule: kept next to
    # the data so a forecast can always be traced back to its inputs.
    (DYN_OUT / "_gapfill.json").write_text(json.dumps(reports, indent=1))


if __name__ == "__main__":
    main()
