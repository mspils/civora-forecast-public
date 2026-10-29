"""The SQLite store behind the forecasting service and the dashboard.

One file holds everything the dashboard shows, so it never has to touch the
raw downloads and never needs a restart: the service (``service.py``) writes,
the dashboard reads. WAL mode lets both run at the same time.

    wells          ts_id, location, ERA5 cell, active flag
    gwl            daily level per well; updated incrementally
    rain           daily rain per ERA5 cell, source 'era5' or 'estimate' (IFS +
                   DMI for the days ERA5 lacks); an ERA5 value replaces the
                   estimate for the same day
    rain_forecast  ECMWF ENS daily rain per cell and run: 10 / 50 / 90 %
    forecast       model forecasts per well, origin, ENS run, member and step --
                   every issued forecast is kept, so past forecasts can be
                   checked against what happened
    log            one row per refresh step
    alert_state    per well, what the last alert check found and when it last
                   mailed (``alerts.py``)
    alert_log      one row per alert event (mailed or, without a mail
                   server, only logged)
    location       WatsonC's location table (one row per water-level series:
                   coordinates, terrain level, type -- as ``watsonc_locations.csv``),
                   fetched from its API (``sources.fetch_locations``)
    era5           daily ERA5 per grid cell (``ERA5_COLS``) for every cell with a
                   candidate well; seeded once, topped up from ARCO each refresh
    meta           small key / value facts (e.g. when the locations were fetched)
    longrun        gwl-dist long-run estimates per well, one row per estimate
                   (``written``: when gwl-dist wrote it); every import is kept,
                   the dashboard shows the newest (``longrun.py``)
    refresh_request  "refresh now" / a well added in the dashboard, for the
                   service to pick up (``service.run_forever``)
    well_span      per candidate well (``catalog.py``) the first / last month
                   with data at WatsonC and how many months have any; for the
                   "Add wells" view, refreshed every ``spans_days``
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from gwl_data import paths

DEFAULT_DB = paths.DK_ROOT / "civica_forecasting.sqlite"

#: The daily ERA5 variables per grid cell, as ``extract_era5_to_stations.era5_frame``
#: returns them (dew point already turned into relative humidity): what the
#: model input, the gap fill and the rain plot read.
ERA5_COLS = (
    "2m_temperature_max", "2m_temperature_mean", "2m_temperature_min", "evaporation_sum",
    "potential_evaporation_sum", "runoff_sum", "snow_depth_mean", "snowfall_sum",
    "snowmelt_sum", "soil_temperature_level_1_mean", "sub_surface_runoff_sum",
    "surface_runoff_sum", "total_precipitation_sum", "volumetric_soil_water_layer_1_mean",
    "relative_humidity_mean",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS wells (
    ts_id TEXT PRIMARY KEY, lon REAL, lat REAL, cell_lat REAL, cell_lon REAL,
    added TEXT, active INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS gwl (
    ts_id TEXT NOT NULL, date TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (ts_id, date));
CREATE TABLE IF NOT EXISTS gwl_hourly (
    ts_id TEXT NOT NULL, time TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY (ts_id, time));
CREATE TABLE IF NOT EXISTS rain (
    cell_lat REAL NOT NULL, cell_lon REAL NOT NULL, date TEXT NOT NULL,
    mm REAL NOT NULL, source TEXT NOT NULL,
    PRIMARY KEY (cell_lat, cell_lon, date));
CREATE TABLE IF NOT EXISTS rain_forecast (
    ens_run TEXT NOT NULL, cell_lat REAL NOT NULL, cell_lon REAL NOT NULL,
    date TEXT NOT NULL, p10 REAL, p50 REAL, p90 REAL,
    PRIMARY KEY (ens_run, cell_lat, cell_lon, date));
CREATE TABLE IF NOT EXISTS forecast (
    model TEXT NOT NULL, ts_id TEXT NOT NULL, origin TEXT NOT NULL,
    ens_run TEXT NOT NULL, member INTEGER NOT NULL, step INTEGER NOT NULL,
    target_date TEXT NOT NULL, pred REAL, q10 REAL, q50 REAL, q90 REAL,
    precip_week_mm REAL, ens_days INTEGER, beyond TEXT, issued TEXT,
    PRIMARY KEY (model, ts_id, origin, ens_run, member, step));
CREATE TABLE IF NOT EXISTS log (
    time TEXT NOT NULL, step TEXT NOT NULL, ok INTEGER NOT NULL, message TEXT);
CREATE TABLE IF NOT EXISTS alert_state (
    ts_id TEXT PRIMARY KEY, severity INTEGER NOT NULL, depth REAL, date TEXT,
    stale INTEGER NOT NULL DEFAULT 0, notified TEXT);
CREATE TABLE IF NOT EXISTS alert_log (
    time TEXT NOT NULL, ts_id TEXT NOT NULL, event TEXT NOT NULL, severity INTEGER,
    depth REAL, date TEXT, sent INTEGER NOT NULL, message TEXT);
CREATE INDEX IF NOT EXISTS forecast_latest ON forecast (model, ts_id, ens_run);
CREATE TABLE IF NOT EXISTS longrun (
    ts_id TEXT NOT NULL, written TEXT NOT NULL, model TEXT NOT NULL, variant TEXT,
    stub_start TEXT, stub_end TEXT, terrain REAL, quantiles TEXT NOT NULL, curve TEXT,
    imported TEXT, PRIMARY KEY (ts_id, written, model));
CREATE TABLE IF NOT EXISTS refresh_request (time TEXT NOT NULL, reason TEXT);
CREATE TABLE IF NOT EXISTS well_span (
    ts_id TEXT PRIMARY KEY, first TEXT, last TEXT, months INTEGER, checked TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS era5 (
    cell_lat REAL NOT NULL, cell_lon REAL NOT NULL, date TEXT NOT NULL,
    {era5_cols},
    PRIMARY KEY (cell_lat, cell_lon, date));
""".format(era5_cols=",\n    ".join(f'"{c}" REAL' for c in ERA5_COLS))


def _day(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


class Store:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            # columns added after the first stores were created
            cols = {r[1] for r in c.execute("PRAGMA table_info(wells)")}
            if "terrain" not in cols:
                c.execute("ALTER TABLE wells ADD COLUMN terrain REAL")
            c.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=60)

    def _write(self, sql: str, rows) -> None:
        with closing(self._connect()) as c, c:
            c.executemany(sql, rows)

    def _read(self, sql: str, params=()) -> pd.DataFrame:
        with closing(self._connect()) as c:
            return pd.read_sql_query(sql, c, params=params)

    # -- wells ---------------------------------------------------------------
    def add_wells(self, wells: pd.DataFrame) -> None:
        """*wells*: index ts_id, columns lon, lat, cell_lat, cell_lon."""
        now = pd.Timestamp.now("UTC").isoformat()
        self._write(
            "INSERT INTO wells (ts_id, lon, lat, cell_lat, cell_lon, added, active) "
            "VALUES (?, ?, ?, ?, ?, ?, 1) ON CONFLICT (ts_id) DO UPDATE SET active = 1",
            [(w, float(r.lon), float(r.lat), float(r.cell_lat), float(r.cell_lon), now)
             for w, r in wells.iterrows()])

    def set_terrain(self, terrain: dict[str, float | None]) -> None:
        """Terrain level (m DVR90, WatsonC's survey) per well, for depth
        below ground = terrain - GWL; None stores "no survey"."""
        self._write("UPDATE wells SET terrain = ? WHERE ts_id = ?",
                    [(None if v is None else float(v), w) for w, v in terrain.items()])

    def set_active(self, ts_id: str, active: bool) -> None:
        self._write("UPDATE wells SET active = ? WHERE ts_id = ?", [(int(active), ts_id)])

    def wells(self, active_only: bool = True) -> pd.DataFrame:
        q = "SELECT * FROM wells" + (" WHERE active = 1" if active_only else "")
        return self._read(q + " ORDER BY ts_id").set_index("ts_id")

    # -- GWL -----------------------------------------------------------------
    def upsert_gwl(self, ts_id: str, s: pd.Series) -> int:
        s = s.dropna()
        self._write("INSERT OR REPLACE INTO gwl (ts_id, date, value) VALUES (?, ?, ?)",
                    [(ts_id, _day(d), float(v)) for d, v in s.items()])
        return len(s)

    def delete_gwl(self, ts_id: str) -> None:
        self._write("DELETE FROM gwl WHERE ts_id = ?", [(ts_id,)])
        self._write("DELETE FROM gwl_hourly WHERE ts_id = ?", [(ts_id,)])

    def upsert_gwl_hourly(self, ts_id: str, s: pd.Series) -> int:
        """The API's hourly bins (tz-naive UTC index)."""
        s = s.dropna()
        self._write("INSERT OR REPLACE INTO gwl_hourly (ts_id, time, value) VALUES (?, ?, ?)",
                    [(ts_id, t.strftime("%Y-%m-%dT%H:%M:%S"), float(v)) for t, v in s.items()])
        return len(s)

    def gwl_hourly(self, ts_id: str, start) -> pd.Series:
        df = self._read("SELECT time, value FROM gwl_hourly WHERE ts_id = ? AND time >= ? "
                        "ORDER BY time", (ts_id, pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%S")))
        return pd.Series(df.value.to_numpy(), index=pd.to_datetime(df.time), name=ts_id)

    def last_gwl_date(self, ts_id: str) -> pd.Timestamp | None:
        d = self._read("SELECT MAX(date) AS d FROM gwl WHERE ts_id = ?", (ts_id,)).d.iloc[0]
        return pd.Timestamp(d) if d else None

    def gwl(self, ts_id: str) -> pd.Series:
        df = self._read("SELECT date, value FROM gwl WHERE ts_id = ? ORDER BY date", (ts_id,))
        return pd.Series(df.value.to_numpy(), index=pd.to_datetime(df.date), name=ts_id)

    # -- rain ----------------------------------------------------------------
    def upsert_rain(self, cell: tuple[float, float], mm: pd.Series, source: str) -> None:
        self._write(
            "INSERT OR REPLACE INTO rain (cell_lat, cell_lon, date, mm, source) "
            "VALUES (?, ?, ?, ?, ?)",
            [(cell[0], cell[1], _day(d), float(v), source) for d, v in mm.dropna().items()])

    def last_rain_date(self, cell: tuple[float, float], source: str) -> pd.Timestamp | None:
        d = self._read("SELECT MAX(date) AS d FROM rain WHERE cell_lat = ? AND cell_lon = ? "
                       "AND source = ?", (cell[0], cell[1], source)).d.iloc[0]
        return pd.Timestamp(d) if d else None

    def rain(self, cell: tuple[float, float], start) -> pd.DataFrame:
        df = self._read("SELECT date, mm, source FROM rain WHERE cell_lat = ? AND cell_lon = ? "
                        "AND date >= ? ORDER BY date", (cell[0], cell[1], _day(start)))
        return df.assign(date=pd.to_datetime(df.date)).set_index("date")

    def has_rain_forecast(self, ens_run) -> set[tuple[float, float]]:
        df = self._read("SELECT DISTINCT cell_lat, cell_lon FROM rain_forecast WHERE ens_run = ?",
                        (_day(ens_run),))
        return set(zip(df.cell_lat, df.cell_lon, strict=True))

    def put_rain_forecast(self, ens_run, cell: tuple[float, float], q: pd.DataFrame) -> None:
        """*q*: index days, columns p10 / p50 / p90 (mm)."""
        self._write(
            "INSERT OR REPLACE INTO rain_forecast (ens_run, cell_lat, cell_lon, date, p10, p50, p90) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(_day(ens_run), cell[0], cell[1], _day(d), float(r.p10), float(r.p50), float(r.p90))
             for d, r in q.iterrows()])

    def rain_forecast(self, cell: tuple[float, float]) -> tuple[str | None, pd.DataFrame]:
        run = self._read("SELECT MAX(ens_run) AS r FROM rain_forecast WHERE cell_lat = ? "
                         "AND cell_lon = ?", cell).r.iloc[0]
        if not run:
            return None, pd.DataFrame()
        df = self._read("SELECT date, p10, p50, p90 FROM rain_forecast WHERE ens_run = ? "
                        "AND cell_lat = ? AND cell_lon = ? ORDER BY date", (run, *cell))
        return run, df.assign(date=pd.to_datetime(df.date)).set_index("date")

    # -- model forecasts -------------------------------------------------------
    def forecast_wells(self, model: str, ens_run) -> set[str]:
        return set(self._read("SELECT DISTINCT ts_id FROM forecast WHERE model = ? AND ens_run = ?",
                              (model, _day(ens_run))).ts_id)

    def put_forecast(self, model: str, df: pd.DataFrame) -> int:
        """*df*: the long frame of ``ens.ens_forecast``."""
        f = df.reset_index()
        rows = pd.DataFrame({
            "model": model, "ts_id": f.ts_id,
            "origin": f.forecast_origin.map(_day), "ens_run": f.ens_run.map(_day),
            "member": f.member, "step": f.forecast_step, "target_date": f.target_date.map(_day),
            "pred": f.pred,
            **{q: f.get(f"model_{q}") for q in ("q10", "q50", "q90")},
            "precip_week_mm": f.precip_week_mm, "ens_days": f.ens_days, "beyond": f.beyond,
            "issued": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        })
        # Python scalars, NaN -> NULL: sqlite3 binds neither numpy types nor NaN.
        rows = rows.astype(object).where(rows.notna(), None)
        self._write(
            f"INSERT OR REPLACE INTO forecast ({', '.join(rows.columns)}) "
            f"VALUES ({', '.join('?' * len(rows.columns))})",
            list(rows.itertuples(index=False, name=None)))
        return len(rows)

    def latest_forecast(self, ts_id: str, model: str | None = None) -> pd.DataFrame:
        """Per step of the newest forecast for *ts_id*: member median and
        10 / 90 %, and the 10 / 90 % of the model quantiles pooled over members."""
        where, params = "ts_id = ?", [ts_id]
        if model:
            where += " AND model = ?"
            params.append(model)
        latest = self._read(f"SELECT model, ens_run, origin FROM forecast WHERE {where} "
                            "ORDER BY ens_run DESC, origin DESC LIMIT 1", params)
        if latest.empty:
            return pd.DataFrame()
        m, run, origin = latest.iloc[0]
        f = self._read("SELECT * FROM forecast WHERE model = ? AND ts_id = ? AND ens_run = ? "
                       "AND origin = ?", (m, ts_id, run, origin))
        g = f.groupby("step")
        out = pd.DataFrame({
            "target_date": pd.to_datetime(g.target_date.first()),
            "median": g.pred.median(), "p10": g.pred.quantile(0.1), "p90": g.pred.quantile(0.9),
            "model_p10": g.q10.quantile(0.1), "model_p90": g.q90.quantile(0.9),
            "precip_week_mm": g.precip_week_mm.median(), "ens_days": g.ens_days.first(),
            "beyond": g.beyond.first()})
        out.attrs.update(model=m, ens_run=run, origin=origin)
        return out

    # -- log -------------------------------------------------------------------
    def log(self, step: str, ok: bool, message: str = "") -> None:
        self._write("INSERT INTO log (time, step, ok, message) VALUES (?, ?, ?, ?)",
                    [(pd.Timestamp.now("UTC").isoformat(timespec="seconds"), step, int(ok),
                      message[:2000])])

    def recent_log(self, n: int = 20) -> pd.DataFrame:
        return self._read("SELECT * FROM log ORDER BY time DESC LIMIT ?", (n,))

    def step_status(self) -> pd.DataFrame:
        """Per logged step: the last success, the last failure and its
        message (index step; times as tz-aware UTC timestamps, NaT if none)."""
        df = self._read(
            "SELECT s.step, s.last_ok, s.last_fail, l.message AS fail_message FROM ("
            "  SELECT step, MAX(CASE WHEN ok = 1 THEN time END) AS last_ok,"
            "         MAX(CASE WHEN ok = 0 THEN time END) AS last_fail"
            "  FROM log GROUP BY step) s "
            "LEFT JOIN log l ON l.step = s.step AND l.time = s.last_fail AND l.ok = 0")
        df = df.drop_duplicates("step").set_index("step")
        for c in ("last_ok", "last_fail"):
            df[c] = pd.to_datetime(df[c], utc=True)
        return df

    def newest_forecast_run(self) -> pd.Timestamp | None:
        r = self._read("SELECT MAX(ens_run) AS r FROM forecast").r.iloc[0]
        return pd.Timestamp(r) if r else None

    # -- meta --------------------------------------------------------------
    def set_meta(self, key: str, value: str) -> None:
        self._write("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", [(key, value)])

    def meta(self, key: str) -> str | None:
        r = self._read("SELECT value FROM meta WHERE key = ?", (key,))
        return r.value.iloc[0] if len(r) else None

    # -- WatsonC locations -----------------------------------------------------
    def put_locations(self, df: pd.DataFrame) -> None:
        """Replace the location table (``sources.fetch_locations``)."""
        with closing(self._connect()) as c, c:
            df.to_sql("location", c, if_exists="replace", index=False)
        self.set_meta("locations_fetched", pd.Timestamp.now("UTC").isoformat(timespec="seconds"))

    def locations(self) -> pd.DataFrame:
        """WatsonC's location table; empty until first fetched."""
        try:
            return self._read("SELECT * FROM location")
        except pd.errors.DatabaseError:              # not fetched yet
            return pd.DataFrame()

    # -- ERA5 per grid cell ----------------------------------------------------
    def put_era5(self, cell: tuple[float, float], frame: pd.DataFrame) -> int:
        """Upsert one cell's daily ERA5 (*frame*: index dates, ``ERA5_COLS``)."""
        f = frame.reindex(columns=list(ERA5_COLS)).astype(float)
        f = f[f.notna().any(axis=1)]
        rows = [(cell[0], cell[1], _day(d), *(None if v != v else v for v in r))
                for d, r in zip(f.index, f.itertuples(index=False, name=None), strict=True)]
        cols = ", ".join(f'"{c}"' for c in ERA5_COLS)
        self._write(f"INSERT OR REPLACE INTO era5 (cell_lat, cell_lon, date, {cols}) "
                    f"VALUES (?, ?, ?, {', '.join('?' * len(ERA5_COLS))})", rows)
        return len(rows)

    def era5(self, cell: tuple[float, float], start=None) -> pd.DataFrame:
        """One cell's daily ERA5 as ``era5_frame`` returns it (empty if none)."""
        q, params = "SELECT * FROM era5 WHERE cell_lat = ? AND cell_lon = ?", [*cell]
        if start is not None:
            q += " AND date >= ?"
            params.append(_day(start))
        df = self._read(q + " ORDER BY date", params)
        out = df.drop(columns=["cell_lat", "cell_lon"]).set_index("date")
        out.index = pd.to_datetime(out.index)
        out.index.name = "date"
        return out.astype("float32")

    def era5_cells(self) -> list[tuple[float, float]]:
        df = self._read("SELECT DISTINCT cell_lat, cell_lon FROM era5")
        return list(zip(df.cell_lat, df.cell_lon, strict=True))

    def era5_end(self) -> pd.Timestamp | None:
        """Last day with ERA5 in every cell."""
        d = self._read("SELECT MIN(d) AS d FROM (SELECT MAX(date) AS d FROM era5 "
                       "GROUP BY cell_lat, cell_lon)").d.iloc[0]
        return pd.Timestamp(d) if d else None

    # -- candidate wells' record spans ---------------------------------------
    def put_spans(self, spans: pd.DataFrame) -> None:
        """*spans*: index ts_id, columns first, last, months (``catalog.fetch_spans``)."""
        now = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
        self._write(
            "INSERT OR REPLACE INTO well_span (ts_id, first, last, months, checked) "
            "VALUES (?, ?, ?, ?, ?)",
            [(w, r["first"], r["last"], int(r["months"]), now) for w, r in spans.iterrows()])

    def well_spans(self) -> pd.DataFrame:
        df = self._read("SELECT * FROM well_span").set_index("ts_id")
        df["checked"] = pd.to_datetime(df["checked"], utc=True)
        return df

    # -- refresh requests (dashboard -> service) ------------------------------
    def request_refresh(self, reason: str = "") -> None:
        self._write("INSERT INTO refresh_request (time, reason) VALUES (?, ?)",
                    [(pd.Timestamp.now("UTC").isoformat(timespec="seconds"), reason)])

    def take_refresh_requests(self) -> list[str]:
        """The pending requests' reasons, removing them ([] if none)."""
        with closing(self._connect()) as c, c:
            rows = c.execute("DELETE FROM refresh_request RETURNING reason").fetchall()
        return [r[0] or "" for r in rows]

    # -- gwl-dist long-run estimates -----------------------------------------
    def put_longrun(self, rows: list[dict]) -> int:
        """*rows*: ts_id, written, model, variant, stub_start, stub_end,
        terrain, quantiles, curve (JSON text). An estimate already stored
        (same well, written, model) is left as it is; returns the number new."""
        now = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
        with closing(self._connect()) as c, c:
            before = c.total_changes
            c.executemany(
                "INSERT OR IGNORE INTO longrun (ts_id, written, model, variant, stub_start, "
                "stub_end, terrain, quantiles, curve, imported) VALUES (:ts_id, :written, "
                ":model, :variant, :stub_start, :stub_end, :terrain, :quantiles, :curve, "
                f"'{now}')", rows)
            return c.total_changes - before

    def longrun(self, latest_only: bool = True) -> pd.DataFrame:
        """Stored estimates; by default only the newest per well."""
        q = "SELECT * FROM longrun"
        if latest_only:
            q += (" WHERE (ts_id, written) IN "
                  "(SELECT ts_id, MAX(written) FROM longrun GROUP BY ts_id)")
        return self._read(q + " ORDER BY ts_id, written")

    # -- alerts --------------------------------------------------------------
    def alert_state(self) -> pd.DataFrame:
        return self._read("SELECT * FROM alert_state").set_index("ts_id")

    def set_alert_state(self, rows: list[dict]) -> None:
        """*rows*: ts_id, severity, depth, date, stale, notified."""
        self._write(
            "INSERT OR REPLACE INTO alert_state (ts_id, severity, depth, date, stale, notified) "
            "VALUES (:ts_id, :severity, :depth, :date, :stale, :notified)", rows)

    def drop_alert_state(self, ids) -> None:
        self._write("DELETE FROM alert_state WHERE ts_id = ?", [(w,) for w in ids])

    def log_alerts(self, rows: list[dict], sent: bool, message: str = "") -> None:
        """*rows*: ts_id, event, severity, depth, date."""
        now = pd.Timestamp.now("UTC").isoformat(timespec="seconds")
        self._write(
            "INSERT INTO alert_log (time, ts_id, event, severity, depth, date, sent, message) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(now, r["ts_id"], r["event"], r["severity"], r["depth"], r["date"], int(sent),
              message[:2000]) for r in rows])

    def recent_alerts(self, n: int = 20) -> pd.DataFrame:
        return self._read("SELECT * FROM alert_log ORDER BY time DESC LIMIT ?", (n,))
