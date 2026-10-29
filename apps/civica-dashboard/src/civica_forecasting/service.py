"""The refresh pipeline: keep the store current and the forecasts issued.

This is what runs the models; the dashboard only reads the store (and asks
for a refresh through it). Run it as its own process:

    python -m civica_forecasting.service --once      # one refresh, then exit
    python -m civica_forecasting.service             # loop every refresh_hours (civica-service)
    python -m civica_forecasting.service --add DK_26495   # add a well, then refresh
    python -m civica_forecasting.service --refetch-gwl --once    # re-download all GWL records

One refresh, each step logged to the store (``log`` table) and failing on its
own -- a WatsonC outage does not stop the forecast from the data already there:

1. **GWL** -- new days per well from WatsonC (the last ``gwl_overlap_days`` are
   re-fetched in case of revisions; a new well gets its whole record).
   Then the gwl-dist long-run estimates, imported if their files changed
   (``longrun.import_files``).
2. **ERA5** -- the ARCO monthly top-up (``era5_arco``), a no-op when nothing
   new is published; then the Zarr copy (``era5_zarr.sync``: last 100 days
   rewritten, new days appended) that every weather read below uses.
3. **Model input** -- per well, the stored GWL joined with the Zarr weather
   and the gap fill, kept in memory and handed to the forecast loader as
   frames: no files in between (``write_model_input_files: true`` also
   writes them to ``dynamic_forecast/`` for inspection).
4. **Rain** -- observed (ERA5) and estimated (IFS + DMI) daily rain per ERA5
   cell into the store.
5. **ENS** -- the newest complete 00z run: its rain (10 / 50 / 90 %) per cell,
   and a forecast per configured model and well (``ens.ens_forecast``), stored
   per member. A (model, run) pair already in the store is not recomputed,
   except for wells that were added since.

The dashboard reads only the store, so it shows every refresh as it lands.
``run_forever`` also starts the high-water alert checks (``alerts.py``), which
fetch only the GWL, every ``alerts.check_hours``.
"""

from __future__ import annotations

import argparse
import os
import threading
import time
import traceback
import warnings
from pathlib import Path

import pandas as pd
import yaml

from civica_forecasting.store import DEFAULT_DB, Store

#: This app's folder: src/civica_forecasting/../..
APP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = APP_ROOT / "configs" / "service.yaml"


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("db", str(DEFAULT_DB))
    cfg.setdefault("wells", [])
    cfg.setdefault("models", [])
    cfg.setdefault("refresh_hours", 6)
    cfg.setdefault("gwl_overlap_days", 30)
    cfg.setdefault("rain_history_days", 730)
    cfg.setdefault("gap_fill_days", 10)
    cfg.setdefault("write_model_input_files", False)
    cfg.setdefault("spans_days", 7)
    cfg.setdefault("max_refresh_minutes", 90)
    return cfg


def model_path(model: dict) -> str:
    """A configured model's bundle (.zip) or run folder."""
    return model.get("model") or model["run_dir"]


def _groundwater(store: Store) -> pd.DataFrame:
    """The store's WatsonC locations on the groundwater positive list
    (``station_filter``: borehole location type, 'Vandstand', DVR90) -- the
    list the training data was built with -- indexed DK_<ts_id>. Raises if
    the locations were never fetched: nothing unverified gets in."""
    from gwl_data.station_filter import filter_groundwater_locations

    loc = store.locations()
    if loc.empty:
        raise RuntimeError("no WatsonC locations in the store yet (fetched at the next refresh)")
    gw = filter_groundwater_locations(loc, verbose=False).drop_duplicates("ts_id")
    return gw.set_index(pd.Index("DK_" + gw.ts_id.astype(int).astype(str), name="ts_id"))


def groundwater_ts_ids(store: Store) -> set[str]:
    return set(_groundwater(store).index)


def add_wells(store: Store, ids: list[str], cfg: dict) -> list[str]:
    """Register wells (DK_<id> or bare ids) with their location and ERA5 cell.
    Returns the ids added; raises for series that are not groundwater levels
    (streams, lakes, ...) and for wells the model has no static features for."""
    from civica_forecasting.bundle import static_table
    from civica_forecasting.catalog import primary_model
    from civica_forecasting.update import normalise_ids

    ids = normalise_ids(ids)
    gw = _groundwater(store)
    not_gw = sorted(set(ids) - set(gw.index))
    if not_gw:
        raise ValueError(f"{not_gw} are not groundwater-level series (station_filter: "
                         "borehole, 'Vandstand', DVR90) - not added.")
    model = primary_model(cfg)
    no_static = sorted(set(ids) - set(static_table(model).index)) if model else []
    if no_static:
        raise ValueError(f"{no_static} have no static features in the model ({model}), "
                         "so they cannot be forecast - not added.")
    locs = gw.loc[ids, ["lon", "lat"]].astype(float)
    step = 0.25                                 # ERA5 grid
    locs["cell_lat"] = (locs.lat / step).round() * step
    locs["cell_lon"] = (locs.lon / step).round() * step
    store.add_wells(locs)
    store.set_terrain(terrain_levels(store, ids))
    return ids


def terrain_levels(store: Store, ids) -> dict[str, float]:
    """WatsonC's surveyed terrain level (m DVR90, the GWL datum) per well;
    wells without a survey (no value, or the 0.0 placeholder) are left out."""
    from civica_forecasting.catalog import surveyed_terrain

    loc = store.locations()
    if loc.empty:
        return {}
    loc = loc.assign(terrainlevel=surveyed_terrain(loc.terrainlevel))[["ts_id", "terrainlevel"]]
    loc = loc.dropna()
    t = dict(zip("DK_" + loc.ts_id.astype(int).astype(str), loc.terrainlevel, strict=True))
    return {w: t[w] for w in ids if w in t}


# ERA5T (the newest ~2-3 months) is replaced by final ERA5 later; stored ERA5
# and rain are re-written this many days back on every refresh.
REVISE_DAYS = 100


def topup_era5(store: Store, today: pd.Timestamp) -> str:
    """Bring the store's ERA5 up to ARCO for every cell it holds: the monthly
    files from the last REVISE_DAYS on (``era5_arco``, kept in the cache
    folder ``era5_dk_monthly/``; a no-op when nothing new is published), then
    those days of every cell rewritten in the store."""
    from gwl_data.era5_arco import MONTHLY_DIR, download_era5_arco
    from gwl_data.extract_era5_to_stations import era5_frame, load_era5

    end = store.era5_end()
    if end is None:
        return "no ERA5 in the store: seed it first (python -m civica_forecasting.seed)"
    since = end - pd.Timedelta(days=REVISE_DAYS)
    written = download_era5_arco(since, today)
    era5 = load_era5(MONTHLY_DIR, since=since)
    if not era5:
        return f"{len(written)} monthly file(s) written; nothing to add"
    cells = store.era5_cells()
    for lat, lon in cells:
        store.put_era5((lat, lon), era5_frame(era5, lon, lat, start=since))
    return (f"{len(written)} monthly file(s) written; {len(cells)} cells now to "
            f"{store.era5_end().date()}")


def refetch_gwl(store: Store) -> None:
    """Forget every stored GWL value, so the next refresh fetches whole
    records again (~0.5 s per well). For after a change to how WatsonC data
    is aggregated -- stored days are otherwise only re-read for the last
    ``gwl_overlap_days``."""
    for w in store.wells(active_only=False).index:
        store.delete_gwl(w)
    store.log("refetch", True, "stored GWL cleared; next refresh fetches whole records")


class _Step:
    """Run one refresh step: log success or the error, never raise."""

    def __init__(self, store: Store, name: str, say=print):
        self.store, self.name, self.say = store, name, say
        self.ok = True

    def __enter__(self):
        self.say(f"[refresh] {self.name} ...")
        self.t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            return False
        self.ok = False
        msg = "".join(traceback.format_exception_only(exc_type, exc)).strip()
        self.store.log(self.name, False, f"{msg} ({time.monotonic() - self.t0:.0f} s)")
        self.say(f"[refresh] {self.name} FAILED: {msg}")
        return True                               # swallow: the next step still runs

    def done(self, message: str) -> None:
        message = f"{message} ({time.monotonic() - self.t0:.1f} s)"
        self.store.log(self.name, True, message)
        self.say(f"[refresh] {self.name}: {message}")


def fetch_gwl(store: Store, wells, overlap_days: int = 30) -> list[str]:
    """New GWL from WatsonC into the store: per well the days from
    *overlap_days* before the last stored one (a new well: its whole record),
    hourly bins and UTC-day means. Returns 'DK_x ..last day' per updated well."""
    from gwl_data.denmark_static_features import WatsonCAPI, daily_utc_mean

    api, got = WatsonCAPI(), []
    today = pd.Timestamp.now().normalize()
    stop = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for w in wells:
        last = store.last_gwl_date(w)
        start = ((last - pd.Timedelta(days=overlap_days)).strftime("%Y-%m-%d")
                 if last is not None else "1990-01-01")
        hourly = api.get_gwl_hourly(int(w[3:]), start=start, stop=stop)
        if hourly.empty:
            continue
        day = daily_utc_mean(hourly)
        # `start` is read as local midnight, i.e. 22:00/23:00 UTC of the
        # day before: that UTC day would come back as a 1-2 h partial mean
        # and overwrite the complete stored value.
        day = day[day.index >= pd.Timestamp(start)]
        store.upsert_gwl_hourly(w, hourly)
        store.upsert_gwl(w, day)
        got.append(f"{w} ..{day.index.max().date()}")
    return got


def refresh(cfg: dict, store: Store | None = None, say=print) -> None:
    store = store or Store(cfg["db"])
    # 0. WatsonC's location table (types, coordinates, terrain): weekly
    with _Step(store, "locations", say) as s:
        fetched = store.meta("locations_fetched")
        if (fetched is None or pd.Timestamp(fetched)
                < pd.Timestamp.now("UTC") - pd.Timedelta(days=cfg["spans_days"])):
            from civica_forecasting.catalog import fetch_locations

            loc = fetch_locations()
            store.put_locations(loc)
            s.done(f"{len(loc)} water-level series fetched from WatsonC")
        else:
            s.done(f"up to date (fetched {fetched})")
    wells = store.wells()
    # Only groundwater-level series, however a well got into the store.
    try:
        gw = groundwater_ts_ids(store)
    except RuntimeError as e:
        store.log("refresh", False, str(e))
        return
    not_gw = [w for w in wells.index if w not in gw]
    if not_gw:
        store.log("refresh", False, f"skipped, not groundwater-level series: {not_gw}")
        wells = wells.drop(not_gw)
    if wells.empty:
        store.log("refresh", False, "no active groundwater wells")
        return
    # wells added before the column existed, or stored with WatsonC's 0.0
    # placeholder before it was recognised as one (cleared to NULL)
    missing_terrain = list(wells.index[wells.terrain.isna() | (wells.terrain == 0.0)])
    if missing_terrain:
        found = terrain_levels(store, missing_terrain)
        store.set_terrain({w: found.get(w) for w in missing_terrain})
        wells = store.wells().loc[wells.index]
    today = pd.Timestamp.now().normalize()

    # 1. GWL ------------------------------------------------------------------
    with _Step(store, "gwl", say) as s:
        got = fetch_gwl(store, wells.index, cfg["gwl_overlap_days"])
        s.done(f"{len(got)}/{len(wells)} wells updated: " + ", ".join(got))

    # gwl-dist long-run estimates: imported when its files changed (cheap)
    with _Step(store, "longrun", say) as s:
        from civica_forecasting.longrun import import_files

        s.done(import_files(store, cfg))

    # 2. ERA5 top-up into the store ------------------------------------------------
    with _Step(store, "era5", say) as s:
        s.done(topup_era5(store, today))

    cells = sorted(set(zip(wells.cell_lat, wells.cell_lon, strict=True)))
    weather = {c: store.era5(c) for c in cells}           # ~0.1 s per cell
    no_weather = sorted(c for c, f in weather.items() if f.empty)

    # 3. model input: GWL + ERA5 (both from the store) + gap fill, per well, in memory
    model_input: dict[str, pd.DataFrame] = {}
    with _Step(store, "model input", say) as s:
        from civica_forecasting.update import DYN_OUT, join

        ends, filled = set(), []
        for w, r in wells.iterrows():
            gwl = store.gwl(w)
            cell = (r.cell_lat, r.cell_lon)
            if gwl.empty or weather[cell].empty:
                continue
            out, report = join(gwl, None, r.lon, r.lat, max_gap=21,
                               gap_fill=cfg["gap_fill_days"], weather=weather[cell], cell=cell)
            if out.empty:
                continue
            model_input[w] = out
            ends.add(str(out.index.max().date()))
            if "filled_until" in report:
                filled.append(f"{w} {report['era5_until']}->{report['filled_until']}")
            if cfg["write_model_input_files"]:       # optional, for inspection
                DYN_OUT.mkdir(parents=True, exist_ok=True)
                out.to_csv(DYN_OUT / f"{w}.csv")
        s.done(f"{len(model_input)} well(s), ending {sorted(ends)}"
               + (f"; weather gap-filled: {', '.join(filled)}" if filled else "")
               + (f"; also written to {DYN_OUT}/" if cfg["write_model_input_files"] else "")
               + (f"; no ERA5 in the store for cell(s) {no_weather}" if no_weather else ""))

    # 4. rain -------------------------------------------------------------------------
    with _Step(store, "rain", say) as s:
        from civica_forecasting.gapfill import precip_estimate

        for cell in [c for c in cells if not weather[c].empty]:
            hist = weather[cell]["total_precipitation_sum"].dropna()
            # Only what can have changed: the history once, then the last
            # REVISE_DAYS (ERA5T becoming final) and the estimate after it.
            last = store.last_rain_date(cell, "era5")
            since = (today - pd.Timedelta(days=cfg["rain_history_days"]) if last is None
                     else last - pd.Timedelta(days=REVISE_DAYS))
            store.upsert_rain(cell, hist[since:] * 1000, "era5")
            days = pd.date_range(hist.index.max() + pd.Timedelta(days=1),
                                 today - pd.Timedelta(days=1), freq="D")
            if len(days):
                vals, _rule = precip_estimate(hist, cell[0], cell[1], days)
                store.upsert_rain(cell, pd.Series(vals * 1000, index=days), "estimate")
        s.done(f"{len(cells)} cell(s), ERA5 until {hist.index.max().date()}")

    # 5. ENS rain + model forecasts -----------------------------------------------------
    with _Step(store, "ens", say) as s:
        from civica_forecasting.ens import daily_members, latest_run

        run = latest_run()
        todo = [c for c in cells if c not in store.has_rain_forecast(run)]
        if todo:
            for cell, m in daily_members(run, todo).items():
                q = (m * 1000).quantile([0.1, 0.5, 0.9], axis=1).T
                q.columns = ["p10", "p50", "p90"]
                store.put_rain_forecast(run, cell, q)
        s.done(f"run {run.date()}, rain for {len(todo)} new cell(s)")

    for model in cfg["models"]:
        with _Step(store, f"forecast {model['name']}", say) as s:
            from civica_forecasting.ens import ens_forecast, latest_run
            from civica_forecasting.load import load_forecaster

            source = Path(model_path(model))
            if not (source.is_file() or (source / "hparams.yaml").exists()):
                s.done(f"skipped: no model at {source}")
                continue
            run = latest_run()
            todo = [w for w in wells.index
                    if w not in store.forecast_wells(model["name"], run) and w in model_input]
            if not todo:
                s.done(f"run {run.date()}: all wells already forecast")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # short records: logged below instead
                fc = load_forecaster(source, todo, frames={w: model_input[w] for w in todo},
                                     data_end="2100", device=model.get("device", "cpu"))
            if not fc.wells:
                s.done(f"run {run.date()}: none of {todo} has {fc.model.args.seq_len} weeks yet")
                continue
            cell_of = {w: (float(wells.at[w, "cell_lat"]), float(wells.at[w, "cell_lon"]))
                       for w in fc.wells}
            n = store.put_forecast(model["name"], ens_forecast(
                fc, run=run, cells=cell_of,
                precip={c: weather[c]["total_precipitation_sum"] for c in set(cell_of.values())}))
            short = sorted(set(todo) - set(fc.wells))
            s.done(f"run {run.date()}: {len(fc.wells)} well(s), {n} rows"
                   + (f"; too short: {short}" if short else ""))

    # 6. candidate wells' record spans ("Add wells"); weekly, ~1 min for all
    with _Step(store, "spans", say) as s:
        from civica_forecasting.catalog import fetch_spans, well_catalog

        spans = store.well_spans()
        old = pd.Timestamp.now("UTC") - pd.Timedelta(days=cfg["spans_days"])
        todo = [w for w in well_catalog(store, cfg).index
                if w not in spans.index or spans.at[w, "checked"] < old]
        if todo:
            got = fetch_spans(todo)
            store.put_spans(got)
            s.done(f"{len(got)}/{len(todo)} candidate wells checked at WatsonC")
        else:
            s.done(f"up to date ({len(spans)} wells)")

#: How often the loop looks for a refresh requested in the store (dashboard).
REQUEST_POLL_SECONDS = 20


def _watchdog(store: Store, started: dict, limit_s: float, stop: threading.Event) -> None:
    """Exit the process when one refresh runs longer than *limit_s*: a
    download that hangs (gcsfs sets no timeouts) would otherwise stall the
    loop forever while the dashboard keeps showing old data. The supervisor
    (Docker's restart policy) starts the service again."""
    while not stop.wait(timeout=30):
        t0 = started.get("t")
        if t0 is not None and time.monotonic() - t0 > limit_s:
            store.log("refresh", False, f"no end after {limit_s / 60:.0f} min: exiting, "
                                        "so the supervisor restarts the service")
            os._exit(3)


def run_forever(cfg: dict, stop: threading.Event | None = None, say=print,
                watchdog: bool = False) -> None:
    """Refresh now, then every ``refresh_hours`` and whenever a refresh is
    requested in the store ("refresh now" or a well added in the dashboard,
    which may run in another process). The alert checks (``alerts.py``,
    every ``alerts.check_hours``) run in a thread of their own. *watchdog*
    (the standalone service only, it ends the process): exit when a refresh
    takes longer than ``max_refresh_minutes``."""
    from civica_forecasting.alerts import alert_config, run_notifier

    stop = stop or threading.Event()
    store = Store(cfg["db"])
    if alert_config(cfg)["check_hours"]:
        threading.Thread(target=run_notifier, args=(cfg, stop, say), daemon=True,
                         name="alerts").start()
    started: dict = {}
    if watchdog:
        threading.Thread(target=_watchdog, daemon=True, name="watchdog",
                         args=(store, started, cfg["max_refresh_minutes"] * 60, stop)).start()
    store.take_refresh_requests()               # this refresh covers whatever is pending
    while not stop.is_set():
        started["t"] = time.monotonic()
        try:
            refresh(cfg, store, say)
        except Exception:
            store.log("refresh", False, traceback.format_exc()[-2000:])
        started["t"] = None
        due = time.monotonic() + cfg["refresh_hours"] * 3600
        while not stop.wait(timeout=REQUEST_POLL_SECONDS):
            if time.monotonic() >= due:
                break
            if reasons := store.take_refresh_requests():
                say(f"[refresh] requested: {', '.join(r for r in reasons if r) or 'refresh now'}")
                break


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--once", action="store_true", help="one refresh, then exit")
    p.add_argument("--add", nargs="*", default=[], help="wells to add before refreshing")
    p.add_argument("--refetch-gwl", action="store_true",
                   help="clear the stored GWL so this refresh fetches whole records again "
                        "(~0.5 s per well; after a change to the WatsonC aggregation)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg["db"])
    known = set(store.wells(active_only=False).index)
    new = [w for w in cfg["wells"] + a.add if (w if w.startswith("DK_") else f"DK_{w}") not in known]
    if new:
        if store.locations().empty:            # a fresh store: types and coordinates first
            from civica_forecasting.catalog import fetch_locations

            store.put_locations(fetch_locations())
        print("adding", add_wells(store, new, cfg))
    if a.refetch_gwl:
        refetch_gwl(store)
    if a.once:
        refresh(cfg, store)
    else:
        run_forever(cfg, watchdog=True)


if __name__ == "__main__":
    main()
