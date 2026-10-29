"""Groundwater dashboard: wells on a map, level status, rain, forecasts.

    python -m civica_forecasting.service                   # the refresh loop (models, data)
    python -m civica_forecasting.dashboard                 # this page -> http://localhost:8050
    python -m civica_forecasting.dashboard --with-service  # both in one process (quick local use)

Reads only the SQLite store (``store.py``) and re-reads it every minute, so
whatever the refresh loop (``service.py``) writes shows up without a restart.
The loop is a process of its own, so the forecasts keep coming whether or not
anyone has the page open; "refresh now" and adding a well put a request into
the store, which the loop picks up within ``service.REQUEST_POLL_SECONDS``.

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
  overall (needs >= 1 year), and of the gwl-dist long-run estimate where
  there is one (``longrun.py``). Class: very low < 10 % <= low < 25 % <=
  normal <= 75 % < high <= 90 % < very high, from the first of: time of
  year, long run, overall.
"In 2 weeks" applies either to the forecast median of step 2.

LONG RUN. For wells gwl-dist has estimated (short records, the Odense
sensors), the status cards show the level's percentile in the expected
long-run distribution and how often the water is expected closer to the
surface than each threshold; the distribution graph sets it against the
observed one, month end by month end.

LAYOUT. The map fills the window; the summary and the well list float over
it on the left; a well's details open from the right on a click (marker or
list row) and close with ✕. The graph below it sets the estimate against the
observed distribution, the record up to each month end (all wells).

STALE. A red banner lists what is not current (``health.py``): refresh steps
without success for ``stale_after_hours``, the alert check, a forecast from
an old ENS run. Wells without new data for ``alerts.stale_days`` are marked
in the table, on the map and in their status.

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
import plotly.io as pio
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from plotly.subplots import make_subplots

from civica_forecasting import health, longrun
from civica_forecasting.alerts import (
    LEVELS,
    NO_TERRAIN,
    alert_config,
    classify_depth,
    thresholds_for,
)
from civica_forecasting.catalog import find, well_catalog, with_spans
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


def status(gwl: pd.Series, fc: pd.DataFrame | None = None,
           est: longrun.Estimate | None = None) -> dict:
    """The "compared with the usual" indicator. Its class comes from the
    first percentile that exists: time of year (>= 3 earlier years), the
    gwl-dist long-run estimate (wells with a short record), the record
    overall (>= 1 year) -- ``basis`` says which."""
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
    out["pct_longrun"], out["longrun_bound"] = (est.percentile(current) if est is not None
                                                else (None, ""))
    out["basis"], out["pct_basis"] = next(((name, p) for name, p in [
        ("time of year", out["pct_season"]), ("long run (gwl-dist)", out["pct_longrun"]),
        ("whole record", out["pct_overall"])] if p is not None), (None, None))
    out["class"], out["colour"] = classify(out["pct_basis"])
    out["fc_class"], out["fc_colour"], out["fc_value"] = None, None, None
    if fc is not None and not fc.empty and 2 in fc.index:
        v, date = float(fc.at[2, "median"]), fc.at[2, "target_date"]
        pct, _, _ = seasonal_percentile(gwl, v, date, cutoff)
        if pct is None and est is not None:
            pct = est.percentile(v)[0]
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
    def __init__(self, store: Store, cfg: dict | None = None):
        cfg = cfg or {}
        self.store = store
        self.acfg = alert_config(cfg)
        self.now = pd.Timestamp.now("UTC")
        self.problems = health.problems(store, cfg, self.now)
        self.longrun = longrun.from_store(store)
        self.wells = store.wells()
        self.gwl = {w: store.gwl(w) for w in self.wells.index}
        self.fc = {w: store.latest_forecast(w) for w in self.wells.index}
        self.newest_run = store.newest_forecast_run()
        rows = {w: status(g, self.fc[w], self.longrun.get(w)) | self._proximity(w, g)
                for w, g in self.gwl.items() if not g.empty}
        self.status = pd.DataFrame(rows).T
        self.log = store.recent_log(40)
        self.catalog = well_catalog(store, cfg)

    def stale_days(self, w: str) -> int | None:
        """Days without new data, if more than ``alerts.stale_days``."""
        age = health.well_age_days(self.gwl[w])
        return age if age is not None and age > self.acfg["stale_days"] else None

    def forecast_behind_days(self, w: str) -> int | None:
        """Days the well's latest forecast (its ENS run) is behind the newest
        in the store, e.g. after its data stopped. That every forecast is old
        is the banner's business (``health``)."""
        fc, newest = self.fc[w], self.newest_run
        if fc.empty or newest is None:
            return None
        behind = (newest - pd.Timestamp(fc.attrs["ens_run"])).days
        return behind if behind > 0 else None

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


def _longrun_pct(s) -> str:
    """'31 %', '< 5 %' (below the lowest estimated quantile) or '–'."""
    if s["pct_longrun"] is None:
        return "–"
    return f"{s['longrun_bound']}{s['pct_longrun']:.0f} %".lstrip()



# ---------------------------------------------------------------------------
# Look: figure chrome, status glyphs
# ---------------------------------------------------------------------------
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
INK, INK_2, MUTED, GRID, AXIS, SURFACE = ("#0b0b0b", "#52514e", "#898781", "#ecebe6",
                                          "#c3c2b7", "#fcfcfb")
pio.templates["gwl"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=12, color=INK_2),
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, showline=True, zeroline=False,
               tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED),
               title=dict(font=dict(color=INK_2, size=12))),
    hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e1e0d9",
                    font=dict(family=FONT, color=INK, size=12)),
    legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom",
                font=dict(size=12, color=INK_2), bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=60, r=16, t=8, b=32),
))
TEMPLATE = "gwl"

# a shape per class, so a status never rests on its colour alone
GLYPHS = {"ok": "●", "watch": "▲", "warning": "◆", "alarm": "■",
          "very low": "▼▼", "low": "▼", "normal": "●", "high": "▲", "very high": "▲▲"}


def _tint(colour: str, alpha: float = 0.16) -> str:
    c = colour.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{alpha})"


def pill(label: str | None, colour: str | None, large: bool = False,
         text: str | None = None) -> html.Span:
    """A class as glyph + label (or *text*) on a tint of its colour; '–'
    without one."""
    if not label:
        return html.Span("–", className="card-note")
    return html.Span([html.Span(GLYPHS.get(label, "○"), className="glyph",
                                style={"color": colour}), text or label],
                     className="pill lg" if large else "pill",
                     style={"background": _tint(colour or MUTED)})


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _zoom(lats, lons, px: int = 700) -> float:
    """A map zoom that fits the points into about *px* pixels."""
    span = max(float(np.ptp(lons)), 1.8 * float(np.ptp(lats)), 0.01)
    return float(np.clip(np.log2(px * 360 / (256 * span)) - 0.4, 4, 13))


def _markers(fig, lats, lons, ids, colours, sizes, hover, selected=None, sel_latlon=None):
    """Map markers with a white halo, and a dark ring under the selected one
    (Scattermap markers have no outline of their own)."""
    if selected is not None and sel_latlon is not None:
        fig.add_trace(go.Scattermap(lat=[sel_latlon[0]], lon=[sel_latlon[1]], mode="markers",
                                    customdata=[selected], hoverinfo="skip",
                                    marker=dict(size=max(sizes) + 12, color=INK, opacity=0.85)))
    fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="markers", customdata=ids,
                                hoverinfo="skip",
                                marker=dict(size=[s + 4 for s in sizes], color="#ffffff")))
    fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="markers", customdata=ids,
                                hovertext=hover, hoverinfo="text",
                                marker=dict(size=sizes, color=colours)))


def map_figure(snap: Snapshot, selected: str | None, mode: str) -> go.Figure:
    """The wells on the full-window background map, coloured by *mode*."""
    st, locs = snap.status, snap.wells.loc[snap.status.index]
    _, colour, _, _ = INDICATORS[mode]

    def hover_text(w, s) -> str:
        stale = snap.stale_days(w)
        return (f"<b>{w}</b> · {snap.label(w)}"
                + (f"<br><b>no new data for {stale} days</b>" if stale else "")
                + f"<br>surface: <b>{s['near_class']}</b>, {_near_text(s)}"
                f"<br>vs usual: <b>{s['class']}</b>"
                + f"<br>in 2 weeks: {s['fc_near_class'] or '–'} · {s['fc_class'] or '–'}"
                + "<br><i>click for details</i>")

    fig = go.Figure()
    _markers(fig, locs.lat, locs.lon, list(st.index), list(st[colour]),
             [18 if w == selected else 14 for w in st.index],
             [hover_text(w, s) for w, s in st.iterrows()], selected,
             (locs.at[selected, "lat"], locs.at[selected, "lon"]) if selected in st.index else None)
    # A fixed view, the same whatever is selected: centred on all wells, and
    # once the user pans or zooms, uirevision keeps their view (selecting a
    # well never moves the map).
    fig.update_layout(
        template=TEMPLATE, autosize=True, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        map=dict(style="carto-positron", zoom=_zoom(locs.lat, locs.lon),
                 center=dict(lat=float(locs.lat.mean()), lon=float(locs.lon.mean()))),
        uirevision="map")
    return fig


def _band(fig, x, lo, hi, fillcolor: str, name: str, group: str, row: int = 1, col: int = 1,
          legend: bool = True, line_shape: str = "linear") -> None:
    """A filled band between *lo* and *hi* as one legend item: both edges in
    one legendgroup (the legend toggles them together) and drawn as plain
    lines -- a short trace otherwise defaults to lines+markers and paints
    the invisible edge with dots in the template's colours."""
    common = dict(x=x, mode="lines", legendgroup=group, hoverinfo="skip", name=name,
                  line=dict(width=0, shape=line_shape))
    fig.add_trace(go.Scatter(y=hi, showlegend=False, **common), row, col)
    fig.add_trace(go.Scatter(y=lo, fill="tonexty", fillcolor=fillcolor, showlegend=legend,
                             **common), row, col)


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

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28],
                        vertical_spacing=0.05)
    band = seasonal_band(gwl, dates)
    if band is not None:
        _band(fig, dates, conv(band.p10), conv(band.p90), "rgba(120,120,120,0.16)",
              "usual 10–90 %", "usual")
        fig.add_trace(go.Scatter(x=dates, y=conv(band.p50), mode="lines", name="usual median",
                                 legendgroup="usual", hoverinfo="skip",
                                 line=dict(color="#9a9a9a", dash="dot", width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=obs.index, y=conv(obs), line=dict(color="#1f4e79", width=2),
                             mode="lines" if len(obs) > 1 else "markers",
                             name=f"observed ({res})",
                             hovertemplate="%{y:.2f} m<extra>observed</extra>"), 1, 1)
    if not fc.empty:
        # anchored at the origin, so the forecast visibly continues the record
        origin = pd.Timestamp(fc.attrs["origin"])
        start_val = float(gwl[:origin].iloc[-7:].mean())
        x = [origin, *fc.target_date]
        series = lambda col: conv(pd.Series([start_val, *fc[col]]))
        for lo, hi, colour, name, group in [
            ("model_p10", "model_p90", "rgba(214,96,77,0.10)", "forecast incl. model", "fc_m"),
            ("p10", "p90", "rgba(214,96,77,0.26)", "forecast 10–90 %", "fc_w"),
        ]:
            if fc[lo].notna().all():
                _band(fig, x, series(lo), series(hi), colour, name, group)
        fig.add_trace(go.Scatter(x=x, y=series("median"), mode="lines+markers",
                                 name="forecast median", line=dict(color="#d6604d", width=2),
                                 marker=dict(size=7, line=dict(color=SURFACE, width=2)),
                                 hovertemplate="%{y:.2f} m<extra>forecast</extra>"), 1, 1)
    _threshold_lines(fig, snap, w, unit, obs, fc)
    rain = snap.store.rain(cell, start)
    for src, colour, name in [("era5", "#4393c3", "rain observed"),
                              ("estimate", "#92c5de", "rain estimated")]:
        r = rain[rain.source == src].mm
        if len(r):
            fig.add_trace(go.Bar(x=r.index, y=r, marker_color=colour, name=name,
                                 marker_line_width=0,
                                 hovertemplate="%{y:.1f} mm<extra>" + name + "</extra>"), 2, 1)
    if not rain_fc.empty:
        fig.add_trace(go.Bar(
            x=rain_fc.index, y=rain_fc.p50, marker_color="#f4a582", marker_line_width=0,
            error_y=dict(type="data", symmetric=False, array=rain_fc.p90 - rain_fc.p50,
                         arrayminus=rain_fc.p50 - rain_fc.p10, color="#b2182b", thickness=1,
                         width=0),
            name="rain forecast", hovertemplate="%{y:.1f} mm<extra>rain forecast</extra>"),
            2, 1)
    for row in (1, 2):
        fig.add_vline(x=today, line=dict(color=MUTED, width=1), row=row, col=1)
    fig.add_annotation(x=today, y=1, xref="x", yref="y domain", text="today", showarrow=False,
                       yanchor="bottom", font=dict(size=11, color=MUTED))
    if unit == "depth":                               # 0 at the top: rising water goes up
        fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text=UNITS[unit], row=1, col=1)
    fig.update_yaxes(title_text="rain (mm/day)", row=2, col=1)
    fig.update_xaxes(range=[start, end + pd.Timedelta(days=1)])
    fig.update_layout(template=TEMPLATE, height=520, bargap=0.15, hovermode="x unified",
                      legend=dict(y=1.01), margin=dict(t=36),
                      uirevision=f"{w}|{rng}|{unit}")  # keep zoom until well/range/unit change
    return fig


def well_figure_note(snap: Snapshot, w: str) -> str:
    fc = snap.fc[w]
    if fc.empty:
        return "no forecast yet"
    return (f"forecast {fc.attrs['model']} from ENS {fc.attrs['ens_run']}, "
            f"weekly from {fc.attrs['origin']}")


DIST_Q = (0.05, 0.25, 0.5, 0.75, 0.95)
MIN_DAYS_DIST = 28        # a month end enters the history once this much record precedes it
DIST_MONTHS = 12          # month ends shown: more boxes get unreadable


def month_end_cutoff(today: pd.Timestamp | None = None) -> pd.Timestamp:
    """The first day of this month: the observed distribution uses the
    record before it, so it changes once a month, not with every refresh."""
    return (today or pd.Timestamp.now()).normalize().replace(day=1)


def observed_history(gwl: pd.Series, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Quantiles DIST_Q of the record up to each month end before *cutoff*
    (index: month end; one column per quantile)."""
    g = gwl[gwl.index < cutoff]
    ends = pd.date_range(g.index.min(), cutoff, freq="ME", inclusive="left") if len(g) else []
    rows = {}
    for m in ends:
        v = g[:m].to_numpy()
        if len(v) >= MIN_DAYS_DIST:
            rows[m] = np.quantile(v, DIST_Q)
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(DIST_Q))


def _box(fig, x, q05, q25, q50, q75, q95, colour: str, name: str, col: int = 1) -> None:
    """Precomputed boxes: 25-75 % box, 5-95 % whiskers, median line. In
    depth the values run the other way, hence the min / max."""
    q05, q25, q50, q75, q95 = (np.atleast_1d(np.asarray(v, dtype=float))
                               for v in (q05, q25, q50, q75, q95))
    fig.add_trace(go.Box(
        x=x, lowerfence=np.minimum(q05, q95), upperfence=np.maximum(q05, q95),
        q1=np.minimum(q25, q75), q3=np.maximum(q25, q75), median=q50,
        name=name, marker_color=colour, line=dict(width=1.5), fillcolor=_tint(colour, 0.25),
        boxpoints=False, whiskerwidth=0.5, hoverinfo="y"), 1, col)


def distribution_figure(snap: Snapshot, w: str, unit: str) -> go.Figure:
    """Expected (gwl-dist) against observed distribution. Left: one box per
    month end -- the record up to then (last DIST_MONTHS month ends) -- and
    the expected long run beside them; right: both as the share of the time
    the water stands higher than a level, for the record to the last month
    end."""
    unit = snap.unit_for(w, unit)
    conv = lambda v: snap.convert(w, np.asarray(v, dtype=float), unit)
    gwl, est = snap.gwl[w], snap.longrun.get(w)
    cutoff = month_end_cutoff()
    hist = observed_history(gwl, cutoff).iloc[-DIST_MONTHS:]
    obs = np.sort(gwl[gwl.index < cutoff].to_numpy())
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.62, 0.38],
                        horizontal_spacing=0.05,
                        subplot_titles=("record up to each month end",
                                        "share of the time the water stands higher"))
    for a, x in zip(fig.layout.annotations, (0.0, 0.62 + 0.05), strict=True):
        a.update(x=x, xanchor="left", font=dict(size=12, color=INK_2))
    blue, purple = "#1f4e79", "#762a83"
    labels = [f"{m:%b %y}" for m in hist.index]
    if len(hist):
        _box(fig, labels, *(conv(hist[q]) for q in DIST_Q), blue, "observed")
    if est is not None:
        _box(fig, ["expected"], *(conv(est.level(q)) for q in DIST_Q), purple,
             "expected long run")
        # the month the estimate's record ended in
        made = next((lab for m, lab in zip(hist.index, labels, strict=True)
                     if m >= est.stub_end), None)
        if made is not None:
            fig.add_vline(x=made, line=dict(color=purple, width=1, dash="dot"), row=1, col=1)
            fig.add_annotation(x=made, y=1, xref="x", yref="y domain", yanchor="bottom",
                               xanchor="left", showarrow=False, text=" estimate made",
                               font=dict(color=purple, size=11))
    fig.update_xaxes(type="category", categoryorder="array",
                     categoryarray=labels + (["expected"] if est is not None else []),
                     tickangle=0, row=1, col=1)
    if len(obs):
        share = 1 - np.arange(len(obs)) / len(obs)          # share of days >= each value
        fig.add_trace(go.Scatter(x=share, y=conv(obs), mode="lines", showlegend=False,
                                 line=dict(color=blue, width=2), name="observed",
                                 hovertemplate="%{x:.0%} of observed days higher than %{y:.2f}"
                                               "<extra></extra>"), 1, 2)
    if est is not None:
        cdf = est.cdf()
        fig.add_trace(go.Scatter(x=1 - cdf.to_numpy(), y=conv(cdf.index), mode="lines",
                                 showlegend=False, name="expected",
                                 line=dict(color=purple, width=2, dash="dot"),
                                 hovertemplate="%{x:.0%} of the time higher than %{y:.2f} "
                                               "(expected)<extra></extra>"), 1, 2)
    terrain = snap.terrain(w)
    if terrain is not None:
        shown = [conv(obs)] + ([conv(est.quantiles.to_numpy())] if est is not None else [])
        vals = np.concatenate(shown)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            lo, hi = vals.min(), vals.max()
            pad = max(0.3, 0.2 * (hi - lo))
            for depth, (label, colour) in zip(snap.thresholds(w), LEVELS[1:], strict=True):
                y = depth if unit == "depth" else terrain - depth
                if lo - pad <= y <= hi + pad:
                    for col in (1, 2):
                        fig.add_hline(y=y, line={"color": colour, "width": 1, "dash": "dot"},
                                      row=1, col=col,
                                      **({"annotation_text": f"{label} · {depth:g} m",
                                          "annotation_position": "top right",
                                          "annotation_font": dict(color=INK_2, size=11)}
                                         if col == 2 else {}))
    if unit == "depth":
        fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(title_text=UNITS[unit], row=1, col=1)
    fig.update_xaxes(range=[0, 1], tickformat=".0%", row=1, col=2)
    fig.update_layout(template=TEMPLATE, height=380, hovermode="closest", boxgap=0.35,
                      margin=dict(t=56), legend=dict(y=1.08),
                      uirevision=f"dist|{w}|{unit}")
    return fig


def distribution_note(snap: Snapshot, w: str) -> str:
    cutoff = month_end_cutoff()
    n = int((snap.gwl[w].index < cutoff).sum())
    est = snap.longrun.get(w)
    obs = (f"{n} days to {(cutoff - pd.Timedelta(days=1)).date()}, updated at each month end"
           if n else "no complete month yet")
    return (f"boxes 25–75 %, whiskers 5–95 %, line: median · {obs}"
            + (f" · expected: gwl-dist {est.model} from {est.stub_start:%Y-%m-%d}–"
               f"{est.stub_end:%Y-%m-%d}" if est is not None else " · no gwl-dist estimate"))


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
                          annotation_text=f"{label} · {depth:g} m below ground",
                          annotation_position="top left",
                          annotation_font=dict(color=INK_2, size=11))


# ---------------------------------------------------------------------------
# Page parts
# ---------------------------------------------------------------------------
def _card(title: str, *children, note=None, extra=None, flush: bool = False) -> html.Div:
    # `is not None`: an empty component is falsy, and dropping one that
    # carries a callback id stops the page's callbacks altogether
    head = html.Div([html.Div([html.H3(title, className="card-title"),
                               html.Div(note, className="card-note") if note is not None
                               else None]),
                     extra], className="card-head")
    return html.Div([head, *children], className="card flush" if flush else "card")


def tiles(snap: Snapshot, cfg: dict) -> list:
    """The summary row: wells by class, the one closest to the surface,
    the newest measurement, the forecast run."""
    st = snap.status

    def tile(label, value, sub):
        return html.Div([html.Div(label, className="tile-label"),
                         html.Div(value, className="tile-value"),
                         html.Div(sub, className="tile-sub")], className="card")

    counts = st.near_class.value_counts()
    by_class = [pill(lvl, colour, text=f"{counts[lvl]} {lvl}")
                for lvl, colour in [*LEVELS[::-1], NO_TERRAIN] if lvl in counts]
    depth = st.depth_now.dropna().astype(float)
    closest = (tile("Closest to the surface", f"{depth.min():.2f} m",
                    f"{depth.idxmin()} · {snap.label(depth.idxmin())}")
               if len(depth) else tile("Closest to the surface", "–", "no terrain levels"))
    stale = [w for w in st.index if snap.stale_days(w)]
    newest = max(st.latest_date)
    run = snap.newest_run
    models = ", ".join(m["name"] for m in cfg.get("models", [])) or "–"
    return [
        tile("Wells monitored", str(len(st)), by_class),
        closest,
        tile("Newest measurement", str(newest),
             f"{len(stale)} without new data for > {snap.acfg['stale_days']} days"
             if stale else "all wells current"),
        tile("Forecast", str(run.date()) if run is not None else "–",
             f"ECMWF ensemble run · {models}"),
    ]


def well_list(snap: Snapshot, selected: str | None, unit: str, mode: str) -> html.Table:
    """Every well as a clickable row: the chosen indicator now and in two
    weeks, and the latest value. Ordered by urgency: closest to the surface,
    or furthest from the usual."""
    cls, colour, fc_cls, fc_colour = INDICATORS[mode]
    st = snap.status
    if mode == "surface":
        order = st.depth_now.astype(float).fillna(np.inf).sort_values().index
    else:
        order = (st.pct_basis.astype(float) - 50).abs().fillna(-1).sort_values(
            ascending=False).index
    head = html.Tr([html.Th("Well"), html.Th("Now"), html.Th("In 2 weeks"),
                    html.Th("Depth" if unit == "depth" else "Level", style={"textAlign": "right"})])
    rows = []
    for w in order:
        s = st.loc[w]
        stale = snap.stale_days(w)
        value = _value(snap, w, s["latest"], unit)
        rows.append(html.Tr([
            html.Td([html.Div(w, className="id"),
                     html.Div([snap.label(w).removeprefix("DGU "),
                               html.Span(f"  ⚠ {stale} d old", className="stale") if stale
                               else None], className="sub")]),
            html.Td(pill(s[cls], s[colour])),
            html.Td(pill(s[fc_cls], s[fc_colour])),
            html.Td(f"{value:.2f} m" if value is not None else "–", className="num"),
        ], id={"type": "well-row", "index": w},
            className="row selected" if w == selected else "row"))
    return html.Table([html.Thead(head), html.Tbody(rows)], className="well-list")


def well_head(snap: Snapshot, w: str) -> html.Div:
    site = snap.site(w)
    return html.Div([html.H2(w), html.Span(" · ".join(filter(None, [snap.label(w), site])),
                                          className="sub")], className="well-head")


def well_warnings(snap: Snapshot, w: str) -> list:
    out = []
    if (d := snap.stale_days(w)) is not None:
        out.append(f"⚠ No new data for {d} days (last {snap.status.at[w, 'latest_date']}).")
    if (d := snap.forecast_behind_days(w)) is not None:
        out.append(f"⚠ Its forecast is from ENS run {snap.fc[w].attrs['ens_run']}, {d} days "
                   "behind the other wells' (too little recent data?).")
    return [html.Div(t, className="warning-line") for t in out]


def surface_card(snap: Snapshot, w: str, s) -> html.Div:
    thr = snap.thresholds(w)
    if s["depth_now"] is None:
        return _card("Distance to surface", html.Div(
            "No surveyed terrain level for this well, so no distance to the surface.",
            className="small"), extra=pill(*NO_TERRAIN, large=True))
    kv = [html.Span("In 2 weeks", className="k"),
          html.Span([f"{_fmt(s['fc_depth'], ' m')}  ", pill(s["fc_near_class"],
                                                             s["fc_near_colour"])]),
          html.Span("Thresholds", className="k"),
          html.Span(f"watch < {thr[0]:g} · warning < {thr[1]:g} · alarm < {thr[2]:g} m")]
    body = [html.Div([html.Span(f"{s['depth_now']:.2f}", className="big"),
                      html.Span("m below ground", className="big-unit")]),
            html.Div(f"daily mean, {s['latest_date']}", className="big-sub"),
            html.Div(kv, className="kv")]
    est = snap.longrun.get(w)
    shares = [(d, est.p_within(d, snap.terrain(w))) for d in thr] if est is not None else []
    shares = [(d, p) for d, p in shares if p is not None]
    if shares:
        body += [html.Div(className="divider"),
                 html.Div("Expected long run (gwl-dist): share of the time closer than",
                          className="small"),
                 html.Div([html.Div([
                     html.Span([html.Span(GLYPHS[lvl] + " ", style={"color": colour}),
                                f"{lvl} {d:g} m"]),
                     html.Div(html.Div(style={"width": f"{100 * p:.0f}%", "background": colour}),
                              className="meter"),
                     html.Span(f"{100 * p:.0f} %", style={"textAlign": "right"}),
                 ], className="meter-row") for (d, p), (lvl, colour) in zip(
                     shares, LEVELS[1:], strict=False)], className="meters")]
    return _card("Distance to surface", *body,
                 extra=pill(s["near_class"], s["near_colour"], large=True))


def usual_card(snap: Snapshot, w: str, s, unit: str) -> html.Div:
    what = "m below ground" if snap.unit_for(w, unit) == "depth" else "m DVR90"
    anomaly = lambda a: _fmt(_value(snap, w, a, unit, anomaly=True), " m", sign=True)
    kv = [
        ("Current level", f"{_value(snap, w, s['current'], unit):.2f} {what} (7-day mean)"),
        ("Time of year", f"{s['pct_season']:.0f} %, {anomaly(s['anom_season'])} vs usual "
                         f"({s['season_years']} years)" if s["pct_season"] is not None
         else f"needs ≥ {MIN_YEARS_SEASONAL} earlier years (has {s['season_years']})"),
        ("Long run (gwl-dist)", _longrun_pct(s) if s["pct_longrun"] is not None
         else "no estimate"),
        ("Whole record", f"{s['pct_overall']:.0f} %, {anomaly(s['anom_overall'])} vs mean"
         if s["pct_overall"] is not None else "needs ≥ 1 year"),
        ("Record", f"{s['years']:.1f} years"),
        ("In 2 weeks", pill(s["fc_class"], s["fc_colour"])),
    ]
    pct = s["pct_basis"]
    body = [html.Div([html.Span(f"{pct:.0f}" if pct is not None else "–", className="big"),
                      html.Span("% percentile" if pct is not None else "", className="big-unit")]),
            html.Div(f"of the {s['basis']}" if s["basis"] else
                     "record too short for a comparison", className="big-sub"),
            html.Div([x for k, v in kv for x in (html.Span(k, className="k"), html.Span(v))],
                     className="kv")]
    est = snap.longrun.get(w)
    if est is not None:
        q = lambda p: _value(snap, w, est.level(p), unit)
        lo, hi = sorted([q(0.05), q(0.95)])
        body += [html.Div(className="divider"), html.Div(
            f"Expected long run: median {q(0.5):.2f}, 5–95 % {lo:.2f}–{hi:.2f} {what} "
            f"(gwl-dist {est.model}, from {est.stub_start:%Y-%m-%d}–{est.stub_end:%Y-%m-%d})",
            className="small")]
    return _card("Compared with the usual", *body, extra=pill(s["class"], s["colour"], large=True))


def stale_banner(snap: Snapshot) -> html.Div | None:
    """What is not current (``health.problems``) -- above everything, since
    the page otherwise looks the same with week-old data."""
    if not snap.problems:
        return None
    return html.Div([
        html.B("⚠ Not current — what you see may be out of date"),
        html.Ul([html.Li(p.text(snap.now)) for p in snap.problems]),
    ], className="banner")


def meta_line(snap: Snapshot) -> str:
    log = snap.log
    refresh = log[log.step != "alerts"]
    parts = [f"last refresh {pd.Timestamp(refresh.time.iloc[0]):%Y-%m-%d %H:%M} UTC"
             if len(refresh) else "no refresh yet"]
    if not snap.acfg["mail"]["smtp_host"]:
        parts.append("alert mails off")
    return " · ".join(parts)


def log_table(snap: Snapshot) -> html.Table:
    return html.Table([html.Tr([
        html.Td(f"{pd.Timestamp(r.time):%m-%d %H:%M}", style={"whiteSpace": "nowrap"}),
        html.Td(r.step, style={"whiteSpace": "nowrap"}),
        html.Td("ok" if r.ok else "failed", className="" if r.ok else "fail"),
        html.Td((r.message or "")[:300]),
    ]) for r in snap.log.itertuples()], className="log")


# ---------------------------------------------------------------------------
# Add wells: every candidate on a map
# ---------------------------------------------------------------------------
CAND_COLOURS = {"monitored": "#1f4e79", "training": "#4d9221", "other": "#6f6f6f",
                "no data": "#c9c9c9"}
CAND_NAMES = {"monitored": "monitored", "training": "in the models' training data",
              "other": "other", "no data": "no data at WatsonC"}


def _record(r) -> str:
    """'data 2014-01 – 2026-10 (142 months)' from the stored span."""
    if pd.isna(r.months):
        return "record not checked yet"
    if not r.months:
        return "no data at WatsonC"
    return f"data {r.first} – {r.last} ({int(r.months)} months with data)"


def candidate_map(cat: pd.DataFrame, monitored: set[str], selected: str | None) -> go.Figure:
    group = np.select([cat.index.isin(list(monitored)), cat.in_training,
                       cat.months.fillna(1) > 0],          # not checked yet: "other"
                      ["monitored", "training", "other"], "no data")
    fig = go.Figure()
    if selected in cat.index:
        fig.add_trace(go.Scattermap(
            lat=[cat.at[selected, "lat"]], lon=[cat.at[selected, "lon"]], mode="markers",
            customdata=[selected], hoverinfo="skip",
            marker=dict(size=24, color=INK, opacity=0.85)))
    for g in ("no data", "other", "training", "monitored"):   # monitored on top
        sub = cat[group == g]
        hover = [f"<b>{w}</b> · {r.label}<br>{r.site + '<br>' if r.site else ''}{_record(r)}"
                 + ("<br>monitored" if g == "monitored" else "") for w, r in sub.iterrows()]
        fig.add_trace(go.Scattermap(
            lat=sub.lat, lon=sub.lon, mode="markers", customdata=list(sub.index),
            hovertext=hover, hoverinfo="text", name=g,
            marker=dict(size=12 if g == "monitored" else 8, color=CAND_COLOURS[g],
                        opacity=0.9)))
    fig.update_layout(
        template=TEMPLATE, height=640, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        map=dict(style="carto-positron", zoom=6.2, center=dict(lat=56.1, lon=10.6)),
        uirevision="cand-map")
    return fig


def candidate_info(w: str | None, monitored: set[str], cat: pd.DataFrame) -> html.Div:
    if not w:
        return html.Div("Click a well on the map or search for it.", className="small")
    r = cat.loc[w]
    rows = [
        ("well", w), ("GEUS / Jupiter", r.label), ("site", r.site or "–"),
        ("description", r.description or "–"),
        ("terrain", _fmt(r.terrain, " m DVR90")),
        ("record", _record(r)),
        ("training data", "yes — the DK models were trained on this well"
         if r.in_training else "no"),
        ("position", f"{r.lat:.4f} N, {r.lon:.4f} E"),
    ]
    table = html.Table([html.Tr([html.Td(k), html.Td(v)]) for k, v in rows],
                       className="info-table")
    note = (html.Div("already monitored", style={"marginTop": "8px", "fontWeight": 600,
                                                 "color": CAND_COLOURS["monitored"]})
            if w in monitored else None)
    return html.Div([table, note])


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def build_app(store: Store, cfg: dict | None = None) -> Dash:
    """Map-first: the wells' map fills the window; the summary and the well
    list float over it on the left, and a well's details slide in from the
    right when it is clicked (marker or list row) and close with ✕. "Add
    wells" switches the whole page to the candidate map."""
    from dash.exceptions import PreventUpdate

    cfg = cfg or {}

    app = Dash(__name__, title="Groundwater monitoring")
    wells0 = list(store.wells().index)
    seg = {"inline": True, "className": "segmented"}
    graph_cfg = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

    monitoring = html.Div([
        html.Div(dcc.Graph(id="map", responsive=True, style={"height": "100%"},
                           config={"scrollZoom": True, "displayModeBar": False}),
                 className="map-bg"),
        html.Div([
            html.Div(id="stale"),
            html.Div(id="tiles", className="tiles compact"),
            html.Div([
                html.Div([html.H3("Wells", className="card-title"),
                          dcc.RadioItems([{"label": "surface", "value": "surface"},
                                          {"label": "vs usual", "value": "usual"}],
                                         "surface", id="indicator", **seg)],
                         className="card-head"),
                html.Div(id="well-list"),
                html.Div([html.Button("Refresh now", id="refresh", className="btn"),
                          html.Span(id="msg", className="msg")], style={"marginTop": "12px"}),
            ], className="card"),
            html.Details([html.Summary("Refresh log"), html.Div(id="log")], className="footer"),
        ], className="panel panel-left"),
        html.Div([
            html.Div([html.Div(id="well-head"),
                      html.Button("✕", id="drawer-close", className="btn icon",
                                  title="close the details")], className="drawer-head"),
            html.Div([
                dcc.RadioItems([{"label": "last month", "value": "month"},
                                {"label": "last year", "value": "year"},
                                {"label": "all", "value": "all"}], "month", id="range", **seg),
                dcc.RadioItems([{"label": "depth below ground", "value": "depth"},
                                {"label": "level (m DVR90)", "value": "level"}], "depth",
                               id="unit", **seg),
            ], className="controls"),
            html.Div(id="well-warnings", className="warnings"),
            html.Div(id="status", className="cards-2"),
            _card("Level, forecast and rain", dcc.Graph(id="detail", config=graph_cfg),
                  note=html.Span(id="detail-note")),
            _card("Distribution: expected against observed",
                  dcc.Graph(id="dist", config=graph_cfg), note=html.Span(id="dist-note")),
        ], id="drawer", className="panel drawer closed"),
    ], id="view-monitor")
    adding = html.Div([
        html.Div(_card(
            "Find a well",
            dcc.Input(id="cand-search", debounce=True, className="input",
                      placeholder="DK id (35163) or DGU number (145.2424, 145.2424/3)"),
            html.Div(id="cand-found", className="card-note", style={"margin": "6px 0"}),
            dcc.RadioItems(id="cand-hits", options=[], value=None,
                           labelStyle={"display": "block", "fontSize": "13px"},
                           inputStyle={"marginRight": "6px"}),
            html.Div(id="cand-info", style={"margin": "12px 0"}),
            html.Div([html.Button("Add to monitoring", id="cand-add", className="btn primary",
                                  disabled=True),
                      html.Span(id="cand-msg", className="msg")]),
            html.Div([html.Span([html.Span(className="dot", style={"background": c}),
                                 CAND_NAMES[g]]) for g, c in CAND_COLOURS.items()],
                     className="legend-row"),
        ), className="sidebar"),
        _card("Candidate wells", dcc.Graph(id="cand-map", config={"scrollZoom": True}),
              note="every groundwater series with static features", flush=True),
        dcc.Store(id="cand"),
    ], id="view-add", className="layout page", style={"display": "none"})
    app.layout = html.Div([
        html.Div([
            html.H1("Groundwater monitoring"),
            dcc.RadioItems([{"label": "Monitoring", "value": "monitor"},
                            {"label": "Add wells", "value": "add"}], "monitor", id="view",
                           inline=True, className="nav"),
            html.Div(id="meta", className="meta"),
        ], className="topbar"),
        monitoring,
        adding,
        dcc.Store(id="well", data=wells0[0] if wells0 else None),
        dcc.Store(id="drawer-open", data=False),
        dcc.Interval(id="tick", interval=60_000),
    ], className="app")

    @app.callback(Output("view-monitor", "style"), Output("view-add", "style"),
                  Input("view", "value"))
    def switch_view(view):
        hide = {"display": "none"}
        return (None, hide) if view == "monitor" else (hide, None)

    @app.callback(Output("well", "data"), Output("drawer-open", "data"),
                  Input("map", "clickData"), Input({"type": "well-row", "index": ALL}, "n_clicks"),
                  Input("drawer-close", "n_clicks"), prevent_initial_call=True)
    def pick(click, _rows, _close):
        trig = ctx.triggered_id
        if trig == "drawer-close":
            return no_update, False
        if trig == "map" and click:
            return click["points"][0]["customdata"], True
        # rows are re-created on every render: only a real click counts
        if isinstance(trig, dict) and ctx.triggered and ctx.triggered[0]["value"]:
            return trig["index"], True
        raise PreventUpdate

    @app.callback(Output("drawer", "className"), Input("drawer-open", "data"))
    def drawer_class(is_open):
        return "panel drawer" if is_open else "panel drawer closed"

    @app.callback(Output("msg", "children"), Input("refresh", "n_clicks"),
                  prevent_initial_call=True)
    def refresh_now(_n):
        store.request_refresh("refresh now")
        return "requested — the service starts it within a minute"

    # -- Add wells tab ---------------------------------------------------------------
    @app.callback(Output("cand-hits", "options"), Output("cand-hits", "value"),
                  Output("cand-found", "children"), Input("cand-search", "value"),
                  prevent_initial_call=True)
    def search(query):
        hits = find(query or "", well_catalog(store, cfg))
        if not query:
            return [], None, ""
        if not hits:
            return [], None, f"no candidate matches “{query}”"
        cat = well_catalog(store, cfg)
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
            ids = add_wells(store, [w], cfg)
        except (SystemExit, ValueError, RuntimeError) as e:
            return f"not added: {e}"
        store.request_refresh(f"added {ids[0]}")
        return f"added {ids[0]} — the service fetches its record now"

    # not on the tick: the map carries ~1400 wells (~180 kB); it changes when
    # a well is added here (or on reload, when added elsewhere)
    @app.callback(Output("cand-map", "figure"), Output("cand-info", "children"),
                  Output("cand-add", "disabled"),
                  Input("cand", "data"), Input("cand-msg", "children"))
    def render_candidates(w, _msg):
        monitored = set(store.wells().index)
        cat = with_spans(well_catalog(store, cfg), store.well_spans())
        return (candidate_map(cat, monitored, w), candidate_info(w, monitored, cat),
                not w or w in monitored)

    # -- Monitoring tab --------------------------------------------------------------
    @app.callback(Output("map", "figure"), Output("well-list", "children"),
                  Output("tiles", "children"), Output("well-head", "children"),
                  Output("well-warnings", "children"), Output("status", "children"),
                  Output("detail", "figure"), Output("detail-note", "children"),
                  Output("dist", "figure"), Output("dist-note", "children"),
                  Output("meta", "children"), Output("stale", "children"),
                  Output("log", "children"),
                  Input("well", "data"), Input("range", "value"), Input("unit", "value"),
                  Input("indicator", "value"), Input("tick", "n_intervals"),
                  Input("msg", "children"), Input("cand-msg", "children"))
    def render(w, rng, unit, mode, _tick, _msg, _added):
        snap = Snapshot(store, cfg)
        common = (meta_line(snap), stale_banner(snap), log_table(snap))
        empty = go.Figure(layout=dict(template=TEMPLATE, height=200))
        if snap.status.empty:
            return (empty, html.Div("No data yet — waiting for the first refresh.",
                                    className="small"),
                    [], None, [], [], empty, "", empty, "", *common)
        if w not in snap.status.index:
            w = snap.status.index[0]
        s = snap.status.loc[w]
        return (map_figure(snap, w, mode), well_list(snap, w, unit, mode), tiles(snap, cfg),
                well_head(snap, w), well_warnings(snap, w),
                [surface_card(snap, w, s), usual_card(snap, w, s, unit)],
                well_figure(snap, w, rng, unit), well_figure_note(snap, w),
                distribution_figure(snap, w, unit), distribution_note(snap, w), *common)

    return app


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--with-service", action="store_true",
                   help="also run the refresh loop in this process (quick local use; "
                        "otherwise run `python -m civica_forecasting.service` separately)")
    p.add_argument("--no-updater", action="store_true", help=argparse.SUPPRESS)  # the default now
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8050)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg["db"])                   # the config's wells are added by the service
    if a.with_service:
        threading.Thread(target=run_forever, args=(cfg,), daemon=True, name="refresh").start()
    build_app(store, cfg).run(host=a.host, port=a.port, debug=False)


if __name__ == "__main__":
    main()
