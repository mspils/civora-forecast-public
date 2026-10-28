"""Groundwater dashboard: wells on a map, level status, rain, forecasts.

    python -m civica_forecasting.dashboard              # with the refresh loop inside
    python -m civica_forecasting.dashboard --no-updater # read only (service runs elsewhere)
    -> http://localhost:8050

Reads only the SQLite store (``store.py``) and re-reads it every minute, so
whatever the refresh loop (``service.py``) writes shows up without a restart.
By default the loop runs in a background thread of this process: a refresh on
start, then every ``refresh_hours`` (config), or on "refresh now".

ADD WELLS (second tab). Every well the service can take (``catalog.py``: the
groundwater series with static features) on a map -- monitored ones dark
blue, ones in the models' training data green, the rest grey (light grey:
not in the bulk download, so possibly little or no data). Pick one by
clicking or by searching its DK id or its GEUS/Jupiter DGU number (with the
screen, "145.2424/3"); "add to monitoring" starts fetching its record. Wells
are shown with their DGU number throughout.

STATUS, two indicators; the map and the table colour by the chosen one.
* Distance to surface (default): the latest daily mean as depth below ground
  (terrain level - level), classed watch < 2.0 m, warning < 1.5 m, alarm
  < 1.0 m (``alerts.thresholds_m`` / ``per_well`` in the config; the same
  classes the alert mails use, see ``alerts.py``).
* Compared with the usual: the current level (mean of the last 7 days) as a
  percentile of the well's own record, for the time of year (values within
  +-15 days of the same date in earlier years; needs >= 3 such years) and
  overall (needs >= 1 year). Class: very low < 10 % <= low < 25 % <= normal
  <= 75 % < high <= 90 % < very high, from the time-of-year percentile where
  it exists.
"In 2 weeks" applies either to the forecast median of step 2.

RAIN at the well's ERA5 cell (mm/day): observed (ERA5), estimated (IFS + DMI)
up to yesterday, and the latest ECMWF ensemble (median, 10-90 %).

VIEW. The plot shows the last month (default), year or the whole record.
The month view draws the API's hourly bins where the well has them (loggers:
up to 24 a day), the longer ones daily means. Values are the level (m DVR90)
or the depth below ground (WatsonC's surveyed terrain level minus the level;
drawn with 0 at the top, so rising water still goes up). Clicking a row of
the table or a marker on the map selects that well everywhere.
"""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
from plotly.subplots import make_subplots

from civica_forecasting.alerts import (
    LEVELS,
    NO_TERRAIN,
    alert_config,
    classify_depth,
    thresholds_for,
)
from civica_forecasting.catalog import find, well_catalog
from civica_forecasting.service import (
    DEFAULT_CONFIG,
    add_wells,
    load_config,
    run_forever,
)
from civica_forecasting.store import Store

CLASSES = [  # (upper percentile bound, label, colour)
    (10, "very low", "#b2182b"),
    (25, "low", "#ef8a62"),
    (75, "normal", "#4d9221"),
    (90, "high", "#67a9cf"),
    (101, "very high", "#2166ac"),
]
TOO_SHORT = ("record too short", "#9e9e9e")
WINDOW = 15            # +- days around the calendar date for "time of year"
MIN_YEARS_SEASONAL = 3


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def _doy_distance(idx: pd.DatetimeIndex, doy: int) -> np.ndarray:
    d = np.abs(idx.dayofyear.to_numpy() - doy)
    return np.minimum(d, 366 - d)


def classify(pct: float | None) -> tuple[str, str]:
    if pct is None or not np.isfinite(pct):
        return TOO_SHORT
    return next((label, colour) for bound, label, colour in CLASSES if pct < bound)


def seasonal_percentile(gwl: pd.Series, value: float, date: pd.Timestamp,
                        before: pd.Timestamp) -> tuple[float | None, float | None, int]:
    """Percentile of *value* among the record within +-WINDOW days of
    *date*'s calendar day, using only data before *before*; plus the
    difference to their mean and the number of years they span."""
    past = gwl[gwl.index < before]
    win = past[_doy_distance(past.index, date.dayofyear) <= WINDOW]
    years = win.index.year.nunique()
    if years < MIN_YEARS_SEASONAL:
        return None, None, years
    return 100 * float((win < value).mean()), float(value - win.mean()), years


def status(gwl: pd.Series, fc: pd.DataFrame | None = None) -> dict:
    last = gwl.index.max()
    current = float(gwl[last - pd.Timedelta(days=6):].mean())
    years = (last - gwl.index.min()).days / 365.25
    out = {"last_date": last.date(), "current": current, "years": years,
           "pct_overall": None, "anom_overall": None}
    if years >= 1:
        out["pct_overall"] = 100 * float((gwl < current).mean())
        out["anom_overall"] = current - float(gwl.mean())
    # earlier years only, so the present does not count towards its own normal
    cutoff = last - pd.Timedelta(days=WINDOW + 30)
    out["pct_season"], out["anom_season"], out["season_years"] = seasonal_percentile(
        gwl, current, last, cutoff)
    basis = out["pct_season"] if out["pct_season"] is not None else out["pct_overall"]
    out["class"], out["colour"] = classify(basis)
    out["fc_class"], out["fc_colour"], out["fc_value"] = None, None, None
    if fc is not None and not fc.empty and 2 in fc.index:
        v, date = float(fc.at[2, "median"]), fc.at[2, "target_date"]
        pct, _, _ = seasonal_percentile(gwl, v, date, cutoff)
        if pct is None and years >= 1:
            pct = 100 * float((gwl < v).mean())
        out["fc_value"] = v
        out["fc_class"], out["fc_colour"] = classify(pct)
    return out


def seasonal_band(gwl: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame | None:
    """10 / 50 / 90 % of the record within +-WINDOW days of each date's
    calendar day; None if too few years."""
    if gwl.index.year.nunique() < MIN_YEARS_SEASONAL + 1:
        return None
    q = np.full((366, 3), np.nan)
    values = gwl.to_numpy()
    for i, doy in enumerate(range(1, 367)):
        v = values[_doy_distance(gwl.index, doy) <= WINDOW]
        if len(v) >= 30:
            q[i] = np.percentile(v, [10, 50, 90])
    band = pd.DataFrame(q, index=range(1, 367), columns=["p10", "p50", "p90"])
    return band.loc[dates.dayofyear].set_index(dates)


# ---------------------------------------------------------------------------
# One snapshot of the store per render
# ---------------------------------------------------------------------------
RANGES = {"month": 31, "year": 365, "all": None}
UNITS = {"level": "level (m DVR90)", "depth": "depth below ground (m)"}


INDICATORS = {  # columns of Snapshot.status: class, colour, in 2 weeks: class, colour
    "surface": ("near_class", "near_colour", "fc_near_class", "fc_near_colour"),
    "usual": ("class", "colour", "fc_class", "fc_colour"),
}


class Snapshot:
    def __init__(self, store: Store, acfg: dict | None = None):
        self.store = store
        self.acfg = acfg or alert_config({})
        self.wells = store.wells()
        self.gwl = {w: store.gwl(w) for w in self.wells.index}
        self.fc = {w: store.latest_forecast(w) for w in self.wells.index}
        rows = {w: status(g, self.fc[w]) | self._proximity(w, g) for w, g in self.gwl.items()
                if not g.empty}
        self.status = pd.DataFrame(rows).T
        self.log = store.recent_log(40)
        self.catalog = well_catalog()

    def thresholds(self, w: str) -> list[float]:
        return thresholds_for(self.acfg, w)

    def _proximity(self, w: str, gwl: pd.Series) -> dict:
        """Distance to surface: latest daily mean, and the forecast median
        of step 2, as depth below ground and its class."""
        t, thr, fc = self.terrain(w), self.thresholds(w), self.fc[w]
        depth = t - float(gwl.iloc[-1]) if t is not None else None
        fc_depth = (t - float(fc.at[2, "median"])
                    if t is not None and not fc.empty and 2 in fc.index else None)
        out = {"latest": float(gwl.iloc[-1]), "latest_date": gwl.index[-1].date(),
               "depth_now": depth, "fc_depth": fc_depth}
        out["near_class"], out["near_colour"] = classify_depth(depth, thr)
        out["fc_near_class"], out["fc_near_colour"] = (
            classify_depth(fc_depth, thr) if fc_depth is not None else (None, None))
        return out

    def label(self, w: str) -> str:
        """The GEUS identity, 'DGU 145.2424 (screen 1)'."""
        return self.catalog.at[w, "label"] if w in self.catalog.index else "–"

    def site(self, w: str) -> str:
        """WatsonC's location name when it says more than the DGU number."""
        return self.catalog.at[w, "site"] if w in self.catalog.index else ""

    def cell(self, w: str) -> tuple[float, float]:
        r = self.wells.loc[w]
        return float(r.cell_lat), float(r.cell_lon)

    def terrain(self, w: str) -> float | None:
        t = self.wells.at[w, "terrain"] if "terrain" in self.wells else None
        return float(t) if t is not None and np.isfinite(t) else None

    def unit_for(self, w: str, unit: str) -> str:
        """Depth needs the terrain level; without it fall back to the level."""
        return "depth" if unit == "depth" and self.terrain(w) is not None else "level"

    def convert(self, w: str, values, unit: str):
        """Level (m DVR90) in the chosen unit: depth = terrain - level."""
        return self.terrain(w) - values if self.unit_for(w, unit) == "depth" else values


def _fmt(v, unit="", digits=2, sign=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:+.{digits}f}{unit}" if sign else f"{v:.{digits}f}{unit}"


def _value(snap: Snapshot, w: str, level: float | None, unit: str, anomaly: bool = False):
    """A level (or a level difference, *anomaly*) in the chosen unit."""
    if level is None or snap.unit_for(w, unit) == "level":
        return level
    return -level if anomaly else snap.terrain(w) - level


def _near_text(s) -> str:
    """'0.85 m below ground (2026-09-23)' or why not."""
    if s["depth_now"] is None:
        return "no terrain level"
    return f"{s['depth_now']:.2f} m below ground ({s['latest_date']})"


def map_figure(snap: Snapshot, selected: str | None, mode: str) -> go.Figure:
    st, locs = snap.status, snap.wells.loc[snap.status.index]
    _, colour, _, _ = INDICATORS[mode]
    hover = [f"<b>{w}</b> · {snap.label(w)}"
             f"<br>surface: <b>{s['near_class']}</b>, {_near_text(s)}"
             f"<br>vs usual: <b>{s['class']}</b>, time of year {_fmt(s['pct_season'], ' %', 0)}"
             f"<br>in 2 weeks: {s['fc_near_class'] or '–'} · {s['fc_class'] or '–'}"
             for w, s in st.iterrows()]
    fig = go.Figure()
    if selected in st.index:                          # dark ring under the selected marker
        fig.add_trace(go.Scattermap(
            lat=[locs.at[selected, "lat"]], lon=[locs.at[selected, "lon"]], mode="markers",
            customdata=[selected], hoverinfo="skip",
            marker=dict(size=30, color="#222", opacity=0.9)))
    fig.add_trace(go.Scattermap(
        lat=locs.lat, lon=locs.lon, mode="markers", customdata=list(st.index),
        hovertext=hover, hoverinfo="text",
        marker=dict(size=[22 if w == selected else 14 for w in st.index],
                    color=list(st[colour]), opacity=0.95)))
    fig.update_layout(
        map=dict(style="open-street-map", zoom=9,
                 center=dict(lat=float(locs.lat.mean()), lon=float(locs.lon.mean()))),
        margin=dict(l=0, r=0, t=0, b=0), height=460, showlegend=False,
        uirevision="map")                             # keep the user's zoom across refreshes
    return fig


def well_figure(snap: Snapshot, w: str, rng: str, unit: str) -> go.Figure:
    unit = snap.unit_for(w, unit)
    conv = lambda v: snap.convert(w, v, unit)
    gwl, fc = snap.gwl[w], snap.fc[w]
    cell = snap.cell(w)
    run, rain_fc = snap.store.rain_forecast(cell)
    today = pd.Timestamp.now().normalize()
    days = RANGES[rng]
    start = gwl.index.min() if days is None else today - pd.Timedelta(days=days)
    end = max([gwl.index.max(), today]
              + ([fc.target_date.max()] if not fc.empty else [])
              + ([rain_fc.index.max()] if not rain_fc.empty else []))
    dates = pd.date_range(start.normalize(), end, freq="D")

    # observed: the hourly bins in the month view where the well has more
    # than one a day, else the daily means
    obs, res = gwl[start:], "daily mean"
    if rng == "month":
        hourly = snap.store.gwl_hourly(w, start)
        if len(hourly) > 1.5 * max(len(obs), 1):
            obs, res = hourly, "hourly"

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.06,
                        subplot_titles=(f"{w} — {UNITS[unit]}", "rain (mm/day)"))
    band = seasonal_band(gwl, dates)
    if band is not None:
        fig.add_trace(go.Scatter(x=dates, y=conv(band.p90), line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), 1, 1)
        fig.add_trace(go.Scatter(x=dates, y=conv(band.p10), fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(120,120,120,0.18)",
                                 name="usual range (10–90 %, time of year)"), 1, 1)
        fig.add_trace(go.Scatter(x=dates, y=conv(band.p50), line=dict(color="#888", dash="dot", width=1),
                                 name="usual (median)"), 1, 1)
    fig.add_trace(go.Scatter(x=obs.index, y=conv(obs), line=dict(color="#1f4e79", width=1.6),
                             mode="lines" if len(obs) > 1 else "markers",
                             name=f"observed ({res})"), 1, 1)
    if not fc.empty:
        # anchored at the origin, so the forecast visibly continues the record
        origin = pd.Timestamp(fc.attrs["origin"])
        start_val = float(gwl[:origin].iloc[-7:].mean())
        x = [origin, *fc.target_date]
        for lo, hi, colour, name in [
            ("model_p10", "model_p90", "rgba(214,96,77,0.12)", "forecast incl. model uncertainty"),
            ("p10", "p90", "rgba(214,96,77,0.30)", "forecast 10–90 % (weather ensemble)"),
        ]:
            if fc[lo].notna().all():
                fig.add_trace(go.Scatter(x=x, y=conv(pd.Series([start_val, *fc[hi]])),
                                         line=dict(width=0), showlegend=False, hoverinfo="skip"), 1, 1)
                fig.add_trace(go.Scatter(x=x, y=conv(pd.Series([start_val, *fc[lo]])), fill="tonexty",
                                         line=dict(width=0), fillcolor=colour, name=name), 1, 1)
        fig.add_trace(go.Scatter(x=x, y=conv(pd.Series([start_val, *fc["median"]])),
                                 mode="lines+markers", line=dict(color="#d6604d"),
                                 name=f"forecast median ({fc.attrs['model']}, ENS {fc.attrs['ens_run']})"),
                      1, 1)
    _threshold_lines(fig, snap, w, unit, obs, fc)
    rain = snap.store.rain(cell, start)
    for src, colour, name in [("era5", "#4393c3", "rain observed (ERA5)"),
                              ("estimate", "#92c5de", "rain estimated (IFS + DMI)")]:
        r = rain[rain.source == src].mm
        if len(r):
            fig.add_trace(go.Bar(x=r.index, y=r, marker_color=colour, name=name), 2, 1)
    if not rain_fc.empty:
        fig.add_trace(go.Bar(
            x=rain_fc.index, y=rain_fc.p50, marker_color="#f4a582",
            error_y=dict(type="data", symmetric=False, array=rain_fc.p90 - rain_fc.p50,
                         arrayminus=rain_fc.p50 - rain_fc.p10, color="#b2182b", thickness=1),
            name=f"rain forecast (ENS {run}, median, 10–90 %)"), 2, 1)
    for row in (1, 2):
        fig.add_vline(x=today, line=dict(color="#555", width=1, dash="dash"), row=row, col=1)
    if unit == "depth":                               # 0 at the top: rising water goes up
        fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(range=[start, end + pd.Timedelta(days=1)])
    fig.update_layout(height=640, margin=dict(l=50, r=20, t=40, b=30), bargap=0.1,
                      legend=dict(orientation="h", y=-0.08), hovermode="x unified",
                      uirevision=f"{w}|{rng}|{unit}")  # keep zoom until well/range/unit change
    return fig


def _threshold_lines(fig, snap: Snapshot, w: str, unit: str, obs: pd.Series,
                     fc: pd.DataFrame) -> None:
    """The watch / warning / alarm depths as lines -- those within reach of
    what is shown, so a deep well's plot is not squashed to the surface."""
    terrain = snap.terrain(w)
    if terrain is None:
        return
    shown = [np.asarray(snap.convert(w, obs.to_numpy(), unit), dtype=float)]
    if not fc.empty:
        shown.append(np.asarray(snap.convert(w, fc[["p10", "p90"]].to_numpy().ravel(), unit),
                                dtype=float))
    vals = np.concatenate(shown)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return
    lo, hi = vals.min(), vals.max()
    pad = max(0.5, 0.3 * (hi - lo))
    for depth, (label, colour) in zip(snap.thresholds(w), LEVELS[1:], strict=True):
        y = depth if unit == "depth" else terrain - depth
        if lo - pad <= y <= hi + pad:
            fig.add_hline(y=y, line={"color": colour, "width": 1, "dash": "dot"}, row=1, col=1,
                          annotation_text=f"{label}: {depth:g} m below ground",
                          annotation_position="top left", annotation_font_color=colour)


def status_block(snap: Snapshot, w: str, unit: str, mode: str) -> html.Div:
    if w not in snap.status.index:
        return html.Div(f"{w} · {snap.label(w)}: no data yet — it is fetched at the next refresh.")
    s = snap.status.loc[w]
    depth = snap.unit_for(w, unit) == "depth"
    badge = lambda text, colour: html.Span(text, style={
        "background": colour, "color": "white", "padding": "3px 9px",
        "borderRadius": "4px", "fontWeight": "bold", "marginRight": "8px"})

    def badges(ind):
        cls, colour, fc_cls, fc_colour = INDICATORS[ind]
        parts = [badge(s[cls], s[colour])]
        if s[fc_cls]:
            parts += ["→ in 2 weeks ", badge(s[fc_cls], s[fc_colour])]
        return parts

    head = {"fontWeight": "bold", "marginRight": "10px", "display": "inline-block",
            "minWidth": "170px"}
    thr = snap.thresholds(w)
    surface = html.Div([
        html.Div([html.Span("distance to surface", style=head), *badges("surface")]),
        html.Div(
            f"{_near_text(s)}; in 2 weeks {_fmt(s['fc_depth'], ' m')} (forecast median). "
            f"watch < {thr[0]:g}, warning < {thr[1]:g}, alarm < {thr[2]:g} m"
            if s["depth_now"] is not None else
            "no terrain level for this well, so no distance to the surface",
            style={"marginTop": "4px", "color": "#333"}),
    ], style={"marginTop": "10px"})
    what = "m below ground" if depth else "m DVR90"
    usual = html.Div([
        html.Div([html.Span("compared with the usual", style=head), *badges("usual")]),
        html.Div([
            (f"{_value(snap, w, s['current'], unit):.2f} {what} "
             f"(7-day mean to {s['last_date']}), record {s['years']:.1f} years"),
            html.Br(),
            (f"time of year: {_fmt(s['pct_season'], ' %', 0)} percentile, "
             f"{_fmt(_value(snap, w, s['anom_season'], unit, anomaly=True), ' m', sign=True)} "
             f"vs usual ({s['season_years']} earlier years)")
            if s["pct_season"] is not None else
            f"time of year: needs ≥ {MIN_YEARS_SEASONAL} earlier years (has {s['season_years']})",
            html.Br(),
            (f"overall: {_fmt(s['pct_overall'], ' %', 0)} percentile, "
             f"{_fmt(_value(snap, w, s['anom_overall'], unit, anomaly=True), ' m', sign=True)} "
             "vs record mean")
            if s["pct_overall"] is not None else "overall: needs ≥ 1 year of record",
        ], style={"marginTop": "4px", "color": "#333"}),
    ], style={"marginTop": "10px"})
    site = snap.site(w)
    return html.Div([
        html.Div([html.B(f"{w} · {snap.label(w)}"), f" · {site}" if site else ""]),
        *([surface, usual] if mode == "surface" else [usual, surface]),
    ])


TABLE_COLUMNS = ["well", "DGU", "now", "in 2 weeks", "value", "as of", "time of year",
                 "overall", "record"]


def table_rows(snap: Snapshot, unit: str, mode: str) -> list[dict]:
    cls, _, fc_cls, _ = INDICATORS[mode]
    rows = []
    for w, s in snap.status.iterrows():
        rows.append({
            "id": w, "well": w, "DGU": snap.label(w).removeprefix("DGU "),
            "now": s[cls], "in 2 weeks": s[fc_cls] or "–",
            # the latest day, as the distance to surface is
            "value": _fmt(_value(snap, w, s["latest"], unit)), "as of": str(s["latest_date"]),
            "time of year": f"{_fmt(s['pct_season'], ' %', 0)} "
                            f"({_fmt(_value(snap, w, s['anom_season'], unit, anomaly=True), ' m', sign=True)})",
            "overall": f"{_fmt(s['pct_overall'], ' %', 0)} "
                       f"({_fmt(_value(snap, w, s['anom_overall'], unit, anomaly=True), ' m', sign=True)})",
            "record": f"{s['years']:.1f} y",
        })
    return rows


def table_style(selected: str | None) -> list[dict]:
    classes = [(label, colour) for _, label, colour in CLASSES] + [TOO_SHORT, *LEVELS, NO_TERRAIN]
    style = [{"if": {"filter_query": f'{{{col}}} = "{label}"', "column_id": col},
              "color": colour, "fontWeight": "bold"}
             for col in ("now", "in 2 weeks") for label, colour in classes]
    if selected:
        style.append({"if": {"filter_query": f'{{id}} = "{selected}"'},
                      "backgroundColor": "#dde8f7"})
    return style


def info_line(snap: Snapshot) -> list:
    log = snap.log
    out = []
    refresh = log[log.step != "alerts"]
    if refresh.empty:
        out.append("no refresh yet")
    else:
        last = refresh.time.iloc[0]
        run = refresh[refresh.step == "ens"].message.head(1)
        # failures of the latest refresh only: everything since its first step
        since = (refresh.loc[refresh.step == "gwl", "time"].max()
                 if (refresh.step == "gwl").any() else refresh.time.min())
        failed = refresh[(refresh.ok == 0) & (refresh.time >= since)]
        out.append(f"last refresh step {last} UTC")
        if len(run):
            out.append(" · " + run.iloc[0].split(",")[0])
        if len(failed):
            out.append(html.Span(" · failed: " + "; ".join(f"{r.step}: {r.message[:120]}"
                                                         for r in failed.itertuples()),
                                 style={"color": "#b2182b"}))
    checks = log[log.step == "alerts"]
    if len(checks):
        r = checks.iloc[0]
        out.append(html.Span(f" · alerts {r.time} UTC: {r.message[:120]}",
                             style={} if r.ok else {"color": "#b2182b"}))
    if not snap.acfg["mail"]["smtp_host"]:
        out.append(" · alert mails off (no smtp_host): events only logged")
    return out


# ---------------------------------------------------------------------------
# Add wells: every candidate on a map
# ---------------------------------------------------------------------------
CAND_COLOURS = {"monitored": "#1f4e79", "training": "#4d9221", "other": "#6f6f6f",
                "no archive": "#c9c9c9"}


def _archive(r) -> str:
    if not isinstance(r.archive_start, str):
        return "no archive download"
    return f"archive {r.archive_start} – {r.archive_end} ({r.archive_years:.1f} y)"


def candidate_map(cat: pd.DataFrame, monitored: set[str], selected: str | None) -> go.Figure:
    # "no archive": not in the bulk download, so possibly (nearly) empty
    group = np.select([cat.index.isin(list(monitored)), cat.in_training,
                       cat.archive_start.notna()],
                      ["monitored", "training", "other"], "no archive")
    fig = go.Figure()
    if selected in cat.index:
        fig.add_trace(go.Scattermap(
            lat=[cat.at[selected, "lat"]], lon=[cat.at[selected, "lon"]], mode="markers",
            customdata=[selected], hoverinfo="skip",
            marker=dict(size=22, color="#222", opacity=0.9)))
    for g in ("no archive", "other", "training", "monitored"):   # monitored on top
        sub = cat[group == g]
        hover = [f"<b>{w}</b> · {r.label}<br>{r.site + '<br>' if r.site else ''}{_archive(r)}"
                 + ("<br>monitored" if g == "monitored" else "") for w, r in sub.iterrows()]
        fig.add_trace(go.Scattermap(
            lat=sub.lat, lon=sub.lon, mode="markers", customdata=list(sub.index),
            hovertext=hover, hoverinfo="text", name=g,
            marker=dict(size=12 if g == "monitored" else 8, color=CAND_COLOURS[g],
                        opacity=0.9)))
    fig.update_layout(
        map=dict(style="open-street-map", zoom=6, center=dict(lat=56.1, lon=10.3)),
        margin=dict(l=0, r=0, t=0, b=0), height=560, showlegend=False,
        uirevision="cand-map")
    return fig


def candidate_info(w: str | None, monitored: set[str]) -> html.Div:
    if not w:
        return html.Div("Click a well on the map or search for it.", style={"color": "#555"})
    r = well_catalog().loc[w]
    rows = [
        ("well", w), ("GEUS / Jupiter", r.label), ("site", r.site or "–"),
        ("description", r.description or "–"),
        ("terrain", _fmt(r.terrain, " m DVR90")),
        ("history", _archive(r)),
        ("training data", "yes — the DK models were trained on this well"
         if r.in_training else "no"),
        ("position", f"{r.lat:.4f} N, {r.lon:.4f} E"),
    ]
    table = html.Table([html.Tr([html.Td(k, style={"color": "#666", "paddingRight": "12px",
                                                   "verticalAlign": "top"}), html.Td(v)])
                        for k, v in rows], style={"fontSize": "14px"})
    note = (html.Div("already monitored", style={"marginTop": "8px", "fontWeight": "bold",
                                                 "color": CAND_COLOURS["monitored"]})
            if w in monitored else "")
    return html.Div([table, note])


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def build_app(store: Store, trigger: threading.Event | None = None,
              cfg: dict | None = None) -> Dash:
    from dash.exceptions import PreventUpdate

    acfg = alert_config(cfg or {})

    app = Dash(__name__, title="GWL dashboard")
    wells0 = list(store.wells().index)
    radio = {"inline": True, "inputStyle": {"marginRight": "4px"},
             "labelStyle": {"marginRight": "14px"}}
    side = {"flex": "1 1 380px", "minWidth": "300px"}
    row = {"display": "flex", "gap": "16px", "flexWrap": "wrap", "marginTop": "8px"}
    monitoring = html.Div([
        html.Div([
            html.Div([dcc.Graph(id="map", config={"scrollZoom": True})], style=side),
            html.Div([
                dcc.Dropdown(wells0, wells0[0] if wells0 else None, id="well", clearable=False),
                html.Div([
                    html.Span("status by: ", style={"marginRight": "8px", "color": "#555"}),
                    dcc.RadioItems([{"label": "distance to surface", "value": "surface"},
                                    {"label": "compared with the usual", "value": "usual"}],
                                   "surface", id="indicator", **radio),
                ], style={"display": "flex", "alignItems": "center", "marginTop": "8px"}),
                html.Div(id="status", style={"margin": "8px 0 12px"}),
                dash_table.DataTable(
                    id="table", columns=[{"name": c, "id": c} for c in TABLE_COLUMNS],
                    data=[], sort_action="native", style_as_list_view=True,
                    style_cell={"fontFamily": "system-ui, sans-serif", "fontSize": "13px",
                                "padding": "4px 8px", "textAlign": "left", "cursor": "pointer"},
                    style_header={"fontWeight": "bold", "backgroundColor": "#f4f4f4"}),
                html.Div([
                    html.Button("refresh now", id="refresh", disabled=trigger is None),
                    html.Span(id="msg", style={"marginLeft": "10px", "color": "#555"}),
                ], style={"marginTop": "14px"}),
            ], style=side),
        ], style=row),
        html.Div([
            dcc.RadioItems([{"label": "last month", "value": "month"},
                            {"label": "last year", "value": "year"},
                            {"label": "all", "value": "all"}], "month", id="range", **radio),
            html.Span("|", style={"margin": "0 14px", "color": "#bbb"}),
            dcc.RadioItems([{"label": "level (m DVR90)", "value": "level"},
                            {"label": "depth below ground", "value": "depth"}], "depth",
                           id="unit", **radio),
        ], style={"display": "flex", "alignItems": "center", "marginTop": "12px"}),
        dcc.Graph(id="detail"),
    ])
    adding = html.Div([
        html.Div([
            html.Div([dcc.Graph(id="cand-map", config={"scrollZoom": True})], style=side),
            html.Div([
                dcc.Input(id="cand-search", debounce=True, style={"width": "100%"},
                          placeholder="find: DK id (35163) or DGU number (145.2424, 145.2424/3)"),
                html.Div(id="cand-found", style={"margin": "6px 0", "color": "#555"}),
                dcc.RadioItems(id="cand-hits", options=[], value=None,
                               labelStyle={"display": "block"},
                               inputStyle={"marginRight": "6px"}),
                html.Div(id="cand-info", style={"margin": "12px 0"}),
                html.Button("add to monitoring", id="cand-add", disabled=True),
                html.Span(id="cand-msg", style={"marginLeft": "10px", "color": "#555"}),
                html.Div([
                    html.Span("●", style={"color": CAND_COLOURS["monitored"]}), " monitored  ",
                    html.Span("●", style={"color": CAND_COLOURS["training"]}),
                    " in the models' training data  ",
                    html.Span("●", style={"color": CAND_COLOURS["other"]}), " other  ",
                    html.Span("●", style={"color": CAND_COLOURS["no archive"]}),
                    " not in the bulk download (may have little or no data)",
                ], style={"marginTop": "18px", "fontSize": "13px", "color": "#555"}),
            ], style=side),
        ], style=row),
        dcc.Store(id="cand"),
    ])
    app.layout = html.Div([
        html.H3("Groundwater levels", style={"margin": "8px 0"}),
        html.Div(id="info", style={"color": "#666", "fontSize": "13px"}),
        dcc.Tabs([dcc.Tab(monitoring, label="Monitoring", value="monitor"),
                  dcc.Tab(adding, label="Add wells", value="add")],
                 value="monitor", style={"marginTop": "8px"}),
        dcc.Interval(id="tick", interval=60_000),
    ], style={"fontFamily": "system-ui, sans-serif", "padding": "8px 16px", "maxWidth": "1400px"})

    @app.callback(Output("well", "value"),
                  Input("map", "clickData"), Input("table", "active_cell"),
                  prevent_initial_call=True)
    def pick(click, cell):
        if ctx.triggered_id == "map" and click:
            return click["points"][0]["customdata"]
        if ctx.triggered_id == "table" and cell and cell.get("row_id"):
            return cell["row_id"]
        raise PreventUpdate

    @app.callback(Output("msg", "children"), Input("refresh", "n_clicks"),
                  prevent_initial_call=True)
    def refresh_now(_n):
        if trigger is None:
            return ""
        trigger.set()
        return "refresh requested — results appear as each step finishes"

    # -- Add wells tab ---------------------------------------------------------------
    @app.callback(Output("cand-hits", "options"), Output("cand-hits", "value"),
                  Output("cand-found", "children"), Input("cand-search", "value"),
                  prevent_initial_call=True)
    def search(query):
        hits = find(query or "")
        if not query:
            return [], None, ""
        if not hits:
            return [], None, f"no candidate matches “{query}”"
        cat = well_catalog()
        options = [{"label": " · ".join(filter(None, [w, cat.at[w, "label"], cat.at[w, "site"]])),
                    "value": w} for w in hits]
        return options, hits[0], f"{len(hits)} match(es)"

    @app.callback(Output("cand", "data"),
                  Input("cand-map", "clickData"), Input("cand-hits", "value"),
                  prevent_initial_call=True)
    def pick_candidate(click, hit):
        if ctx.triggered_id == "cand-map" and click:
            return click["points"][0]["customdata"]
        if ctx.triggered_id == "cand-hits" and hit:
            return hit
        raise PreventUpdate

    @app.callback(Output("cand-msg", "children"), Input("cand-add", "n_clicks"),
                  State("cand", "data"), prevent_initial_call=True)
    def add_candidate(_n, w):
        if not w:
            return "pick a well first"
        try:
            ids = add_wells(store, [w])
        except (SystemExit, ValueError, RuntimeError) as e:
            return f"not added: {e}"
        if trigger is not None:
            trigger.set()
            return f"added {ids[0]} — fetching its record now; it appears under Monitoring"
        return f"added {ids[0]} — fetched at the next refresh of the service"

    # not on the tick: the map carries ~1400 wells (~180 kB); it changes when
    # a well is added here (or on reload, when added elsewhere)
    @app.callback(Output("cand-map", "figure"), Output("cand-info", "children"),
                  Output("cand-add", "disabled"),
                  Input("cand", "data"), Input("cand-msg", "children"))
    def render_candidates(w, _msg):
        monitored = set(store.wells().index)
        return (candidate_map(well_catalog(), monitored, w), candidate_info(w, monitored),
                not w or w in monitored)

    # -- Monitoring tab --------------------------------------------------------------
    @app.callback(Output("map", "figure"), Output("detail", "figure"), Output("status", "children"),
                  Output("table", "data"), Output("table", "style_data_conditional"),
                  Output("info", "children"), Output("well", "options"),
                  Input("well", "value"), Input("range", "value"), Input("unit", "value"),
                  Input("indicator", "value"), Input("tick", "n_intervals"),
                  Input("msg", "children"), Input("cand-msg", "children"))
    def render(w, rng, unit, mode, _tick, _msg, _added):
        snap = Snapshot(store, acfg)
        options = [{"label": f"{w} · {snap.label(w)}", "value": w} for w in snap.wells.index]
        if snap.status.empty:
            empty = go.Figure()
            return (empty, empty, "no data yet — waiting for the first refresh", [], [],
                    info_line(snap), options)
        if w not in snap.wells.index:
            w = snap.status.index[0]
        # a just-added well has no data until its first fetch
        detail = well_figure(snap, w, rng, unit) if w in snap.status.index else go.Figure()
        return (map_figure(snap, w, mode), detail,
                status_block(snap, w, unit, mode), table_rows(snap, unit, mode), table_style(w),
                info_line(snap), options)

    return app


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--no-updater", action="store_true",
                   help="only read the store; run `python -m civica_forecasting.service` elsewhere")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8050)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg["db"])
    known = set(store.wells(active_only=False).index)
    new = [w for w in cfg["wells"] if w not in known]
    if new:
        add_wells(store, new)
    trigger = None
    if not a.no_updater:
        trigger = threading.Event()
        threading.Thread(target=run_forever, args=(cfg, None, trigger), daemon=True,
                         name="refresh").start()
    build_app(store, trigger, cfg).run(host=a.host, port=a.port, debug=False)


if __name__ == "__main__":
    main()
