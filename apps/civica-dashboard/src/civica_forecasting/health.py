"""Is the refresh pipeline keeping up? Read from the store's ``log`` table.

    python -m civica_forecasting.health        # prints what is stale; exit 1 if anything

Every refresh step logs a row (``service._Step``), the alert check too. A
step is **stale** when its last success is older than ``stale_after_hours``
(config; default twice ``refresh_hours``), the alert check when older than
twice ``alerts.check_hours``. So a step that keeps failing shows up with its
last error, and a refresh loop that died, hangs or was never started shows
up as every step stale at once -- the store cannot tell those apart, and the
remedy (look at the process) is the same.

Two things can be old although every step succeeds, and are checked too:

* the newest model forecast: ``ens.latest_run`` falls back up to 4 days when
  the ECMWF bucket lags, and a forecast step with nothing new to do is a
  success. Stale when its ENS run is more than ``FORECAST_MAX_AGE_DAYS`` old.
* a well's own data: a sensor that stops sending does not fail the GWL step.
  That is per well, not a pipeline problem (``well_age_days``; the dashboard
  marks it, the alert mail says "no data" after ``alerts.stale_days``).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from civica_forecasting.store import Store

#: The steps of one refresh, in order (``service.refresh``); plus one
#: ``forecast <name>`` per configured model.
REFRESH_STEPS = ("locations", "gwl", "era5", "model input", "rain", "ens")
FORECAST_MAX_AGE_DAYS = 2


@dataclass
class Problem:
    what: str                       # a step, "refresh" (all of them) or "forecast"
    last_ok: pd.Timestamp | None    # last success, UTC
    limit_h: float | None           # expected at least this often
    error: str | None = None        # the last failure, if it came after the last success
    note: str | None = None

    def text(self, now: pd.Timestamp) -> str:
        if self.note:
            return f"{self.what}: {self.note}"
        if self.last_ok is None:
            out = f"{self.what}: never succeeded"
        else:
            out = (f"{self.what}: last success {self.last_ok:%Y-%m-%d %H:%M} UTC, "
                   f"{_age(now - self.last_ok)} ago (stale after {self.limit_h:g} h)")
        return out + (f" — last error: {self.error[:200]}" if self.error else "")


def _age(td: pd.Timedelta) -> str:
    h = td.total_seconds() / 3600
    return f"{h:.0f} h" if h < 48 else f"{h / 24:.0f} days"


def stale_after_hours(cfg: dict) -> float:
    return float(cfg.get("stale_after_hours") or 2 * cfg.get("refresh_hours", 6))


def problems(store: Store, cfg: dict, now: pd.Timestamp | None = None) -> list[Problem]:
    """Everything that is not current, most general first; [] if all is."""
    from civica_forecasting.alerts import alert_config

    now = now or pd.Timestamp.now("UTC")
    st = store.step_status()
    limit = stale_after_hours(cfg)

    def check(step: str, hours: float) -> Problem | None:
        last_ok = st.at[step, "last_ok"] if step in st.index else pd.NaT
        last_fail = st.at[step, "last_fail"] if step in st.index else pd.NaT
        error = (st.at[step, "fail_message"]
                 if pd.notna(last_fail) and (pd.isna(last_ok) or last_fail > last_ok) else None)
        if pd.notna(last_ok) and now - last_ok <= pd.Timedelta(hours=hours):
            return None
        return Problem(step, None if pd.isna(last_ok) else last_ok, hours, error)

    steps = [*REFRESH_STEPS, *(f"forecast {m['name']}" for m in cfg.get("models", []))]
    stale = [p for s in steps if (p := check(s, limit))]
    out: list[Problem] = []
    if len(stale) == len(steps) and not any(p.error for p in stale):
        # nothing ran at all: one line, with the newest success of any step
        oks = [p.last_ok for p in stale if p.last_ok is not None]
        whole = check("refresh", 0)               # a failure of the loop itself
        out.append(Problem("refresh", max(oks) if oks else None, limit,
                           whole.error if whole else None))
    else:
        out += stale
    hours = alert_config(cfg)["check_hours"]
    if hours and (p := check("alerts", 2 * hours)):
        out.append(p)

    if not any(p.what.startswith("forecast") or p.what == "refresh" for p in out):
        run = store.newest_forecast_run()
        if run is not None:
            days = (now.tz_localize(None).normalize() - run).days
            if days > FORECAST_MAX_AGE_DAYS:
                out.append(Problem("forecast", None, None, note=(
                    f"the newest is from ENS run {run.date()}, {days} days old "
                    "(no newer run found in the ECMWF bucket?)")))
    return out


def well_age_days(gwl: pd.Series, today: pd.Timestamp | None = None) -> int | None:
    """Days since a well's last stored value."""
    if gwl.empty:
        return None
    today = today or pd.Timestamp.now().normalize()
    return int((today - gwl.index.max().normalize()).days)


def main(argv=None) -> None:
    from civica_forecasting.service import DEFAULT_CONFIG, load_config

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg["db"])
    now = pd.Timestamp.now("UTC")
    found = problems(store, cfg, now)
    for pr in found:
        print("STALE", pr.text(now))
    if not found:
        print("ok: every refresh step and the forecast are current")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
