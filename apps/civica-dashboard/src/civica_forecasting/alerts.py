"""High-water alerts: how close the groundwater is to the surface, and a mail
when a monitored well gets too close.

    python -m civica_forecasting.alerts --once          # fetch new GWL, check, mail
    python -m civica_forecasting.alerts --once --no-fetch   # check the store as it is
    python -m civica_forecasting.alerts --test-mail     # check the mail settings
    python -m civica_forecasting.alerts                 # loop every check_hours

(The dashboard and ``service`` run the loop in a background thread already.)

CLASSES by the depth of the water below ground (terrain level minus the
latest daily mean): watch < 2.0 m, warning < 1.5 m, alarm < 1.0 m, else ok;
thresholds in the config (``alerts.thresholds_m``, per well in
``alerts.per_well``). Wells without a terrain level are not classified.

A CHECK (every ``check_hours``) fetches the new GWL from WatsonC (only that;
the full refresh stays on its own schedule), classifies every active well and
compares with the last check (``alert_state`` in the store). One mail per
check, listing the events and the state of all wells:

  * **up**: a well reached a higher class (always mailed);
  * **down**: back to a lower class, "all clear" at ok (``notify_decreases``).
    Only once the water is ``hysteresis_m`` past the threshold, so a level
    hovering at a threshold does not mail on every check;
  * **reminder**: still at watch or above ``repeat_hours`` after the last mail
    (0: never);
  * **no data**: nothing new from the well for ``stale_days`` (a dead sensor
    is silent otherwise).

MAIL settings under ``alerts.mail``; the SMTP password is read from the
environment variable named by ``password_env``, never from the config.
Without ``smtp_host`` nothing is sent: events are written to ``alert_log``
(and the store log) only. When sending fails the state is not advanced, so
the next check tries again.
"""

from __future__ import annotations

import argparse
import copy
import os
import smtplib
import threading
import traceback
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd

from civica_forecasting.store import Store

DEFAULTS = {
    "thresholds_m": [2.0, 1.5, 1.0],   # depth below ground: watch / warning / alarm
    "per_well": {},                    # DK_<id>: [watch, warning, alarm]
    "check_hours": 2,                  # 0: no background checks
    "hysteresis_m": 0.05,
    "repeat_hours": 24,
    "notify_decreases": True,
    "stale_days": 3,
    "dashboard_url": None,
    "mail": {"to": [], "from": None, "smtp_host": None, "smtp_port": 587,
             "starttls": True, "user": None, "password_env": "GWL_SMTP_PASSWORD"},
}
LEVELS = [("ok", "#4d9221"), ("watch", "#c79a00"), ("warning", "#e66101"), ("alarm", "#b2182b")]
NO_TERRAIN = ("no terrain level", "#9e9e9e")

_lock = threading.Lock()               # one check at a time per process


def alert_config(cfg: dict) -> dict:
    """``cfg['alerts']`` on top of DEFAULTS."""
    out = copy.deepcopy(DEFAULTS)
    user = cfg.get("alerts") or {}
    out.update({k: v for k, v in user.items() if k != "mail"})
    out["mail"].update(user.get("mail") or {})
    return out


def thresholds_for(acfg: dict, w: str) -> list[float]:
    """[watch, warning, alarm] in m below ground, deepest first."""
    return sorted(map(float, acfg["per_well"].get(w, acfg["thresholds_m"])), reverse=True)


def severity(depth: float | None, thresholds: list[float]) -> int | None:
    """0 ok, 1 watch, 2 warning, 3 alarm; None without a depth."""
    if depth is None or not np.isfinite(depth):
        return None
    return sum(depth < t for t in thresholds)


def classify_depth(depth: float | None, thresholds: list[float]) -> tuple[str, str]:
    s = severity(depth, thresholds)
    return NO_TERRAIN if s is None else LEVELS[s]


# ---------------------------------------------------------------------------
# One check
# ---------------------------------------------------------------------------
def readings(store: Store, acfg: dict, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Per active well with a terrain level and data: latest depth below
    ground, its date, class, whether the data is stale, and the depth of
    the latest forecast median in 2 weeks."""
    today = today or pd.Timestamp.now().normalize()
    wells, rows = store.wells(), []
    for w, r in wells.iterrows():
        g = store.gwl(w)
        terrain = r.get("terrain")
        if g.empty or terrain is None or not np.isfinite(terrain):
            continue
        thr = thresholds_for(acfg, w)
        depth = float(terrain - g.iloc[-1])
        fc = store.latest_forecast(w)
        fc_depth = float(terrain - fc.at[2, "median"]) if not fc.empty and 2 in fc.index else None
        rows.append({"ts_id": w, "depth": depth, "date": g.index[-1].strftime("%Y-%m-%d"),
                     "severity": severity(depth, thr), "thresholds": thr,
                     "stale": (today - g.index[-1]).days > acfg["stale_days"],
                     "fc_depth": fc_depth})
    return pd.DataFrame(rows).set_index("ts_id") if rows else pd.DataFrame()


def evaluate(now_: pd.DataFrame, state: pd.DataFrame, acfg: dict,
             now: pd.Timestamp) -> tuple[list[dict], list[dict]]:
    """Events of this check and the new state rows (see the module docstring)."""
    events, new_state = [], []
    for w, r in now_.iterrows():
        prev = state.loc[w] if w in state.index else None
        prev_sev = int(prev.severity) if prev is not None else 0
        notified = pd.Timestamp(prev.notified) if prev is not None and prev.notified else None
        sev = int(r.severity)
        if sev < prev_sev:                      # down only once clearly past the threshold
            sev = min(prev_sev, severity(r.depth - acfg["hysteresis_m"], r.thresholds))
        base = {"ts_id": w, "severity": sev, "depth": r.depth, "date": r.date}
        if sev > prev_sev:
            events.append({**base, "event": "up"})
        elif sev < prev_sev and acfg["notify_decreases"]:
            events.append({**base, "event": "all clear" if sev == 0 else "down"})
        elif (sev > 0 and acfg["repeat_hours"] and notified is not None
              and now - notified >= pd.Timedelta(hours=acfg["repeat_hours"])):
            events.append({**base, "event": "reminder"})
        was_stale = bool(prev.stale) if prev is not None else False
        if r.stale and not was_stale:
            events.append({**base, "event": "no data"})
        mailed = any(e["ts_id"] == w for e in events)
        new_state.append({**{k: base[k] for k in ("ts_id", "severity", "depth", "date")},
                          "stale": int(r.stale),
                          "notified": now.isoformat() if mailed else
                          (prev.notified if prev is not None else None)})
    return events, new_state


def compose(events: list[dict], now_: pd.DataFrame, acfg: dict,
            cat: pd.DataFrame | None = None) -> EmailMessage:
    cat = cat if cat is not None else pd.DataFrame(columns=["label"])
    name = lambda w: f"{w} · {cat.at[w, 'label']}" if w in cat.index else w
    level = lambda s: LEVELS[s][0]
    worst = max(events, key=lambda e: (e["event"] != "all clear", e["severity"]))
    subject = {"up": f"{level(worst['severity'])}: {name(worst['ts_id'])} "
                     f"{worst['depth']:.2f} m below ground",
               "down": f"lower: {name(worst['ts_id'])} now {level(worst['severity'])}",
               "all clear": f"all clear: {name(worst['ts_id'])}",
               "reminder": f"still {level(worst['severity'])}: {name(worst['ts_id'])} "
                           f"{worst['depth']:.2f} m below ground",
               "no data": f"no data from {name(worst['ts_id'])}"}[worst["event"]]
    if len(events) > 1:
        subject += f" (+{len(events) - 1} more)"

    lines = ["Events:"]
    for e in events:
        what = {"no data": f"no new data since {e['date']}"}.get(
            e["event"], f"{e['event']}: {level(e['severity'])}, "
                        f"{e['depth']:.2f} m below ground ({e['date']})")
        lines.append(f"  {name(e['ts_id'])}: {what}")
    lines += ["", "All monitored wells (latest daily mean; forecast median in 2 weeks):"]
    for w, r in now_.sort_values("depth").iterrows():
        fc = f", in 2 weeks {r.fc_depth:.2f} m" if r.fc_depth is not None and np.isfinite(r.fc_depth) else ""
        stale = "  NO NEW DATA" if r.stale else ""
        lines.append(f"  {name(w):40s} {level(int(r.severity)):8s} {r.depth:6.2f} m "
                     f"({r.date}){fc}{stale}")
    thr = acfg["thresholds_m"]
    lines += ["", f"Classes (m below ground): watch < {thr[0]}, warning < {thr[1]}, "
                  f"alarm < {thr[2]}" + (" (some wells have their own)" if acfg["per_well"] else "")]
    if acfg["dashboard_url"]:
        lines.append(f"Dashboard: {acfg['dashboard_url']}")

    msg = EmailMessage()
    msg["Subject"] = f"[GWL] {subject}"
    msg["From"] = acfg["mail"]["from"] or acfg["mail"]["user"] or "gwl-alerts@localhost"
    msg["To"] = ", ".join(acfg["mail"]["to"])
    msg.set_content("\n".join(lines))
    return msg


def send(msg: EmailMessage, mail: dict) -> bool:
    """True if sent; False without ``smtp_host`` (logged only). Raises on
    SMTP errors."""
    if not mail["smtp_host"] or not mail["to"]:
        return False
    password = os.environ.get(mail["password_env"] or "", "")
    smtp_cls = smtplib.SMTP_SSL if int(mail["smtp_port"]) == 465 else smtplib.SMTP
    with smtp_cls(mail["smtp_host"], int(mail["smtp_port"]), timeout=30) as s:
        if smtp_cls is smtplib.SMTP and mail["starttls"]:
            s.starttls()
        if mail["user"]:
            s.login(mail["user"], password)
        s.send_message(msg)
    return True


def check(cfg: dict, store: Store | None = None, fetch: bool = True, say=print) -> str:
    """One check: optionally fetch the new GWL, classify, mail the events."""
    from civica_forecasting.catalog import well_catalog
    from civica_forecasting.service import fetch_gwl

    acfg = alert_config(cfg)
    store = store or Store(cfg["db"])
    with _lock:
        if fetch:
            try:
                fetch_gwl(store, store.wells().index, cfg.get("gwl_overlap_days", 30))
            except Exception as e:  # noqa: BLE001 - check on what is stored
                store.log("alerts", False, f"GWL fetch failed, checking stored data: {e}")
        now = pd.Timestamp.now("UTC").tz_localize(None)
        now_ = readings(store, acfg)
        # wells no longer classified (terrain level found to be a placeholder,
        # well deactivated): forget their state, so it cannot set off a
        # "down" / "all clear" if they come back
        gone = sorted(set(store.alert_state().index) - set(now_.index))
        if gone:
            store.drop_alert_state(gone)
        if now_.empty:
            return "no wells to check"
        events, state = evaluate(now_, store.alert_state(), acfg, now)
        if not events:
            store.set_alert_state(state)
            return f"{len(now_)} wells, no events"
        msg = compose(events, now_, acfg, well_catalog(store, cfg))
        try:
            sent = send(msg, acfg["mail"])
        except Exception as e:  # noqa: BLE001 - keep the state, retry next check
            store.log("alerts", False, f"mail failed ({e}); {msg['Subject']}")
            store.log_alerts(events, sent=False, message=f"mail failed: {e}")
            return f"mail failed: {e}"
        store.set_alert_state(state)
        how = "mailed" if sent else "logged only (no smtp_host)"
        store.log_alerts(events, sent=sent, message=msg["Subject"])
        store.log("alerts", True, f"{how}: {msg['Subject']}")
        say(f"[alerts] {how}: {msg['Subject']}")
        return f"{how}: {msg['Subject']}"


def run_notifier(cfg: dict, stop: threading.Event | None = None, say=print) -> None:
    """Check now, then every ``alerts.check_hours``."""
    stop = stop or threading.Event()
    hours = alert_config(cfg)["check_hours"]
    store = Store(cfg["db"])
    while not stop.is_set():
        try:
            check(cfg, store, say=say)
        except Exception:  # noqa: BLE001
            store.log("alerts", False, traceback.format_exc()[-2000:])
        stop.wait(timeout=hours * 3600)


def main(argv=None) -> None:
    from civica_forecasting.service import DEFAULT_CONFIG, load_config

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--once", action="store_true", help="one check, then exit")
    p.add_argument("--no-fetch", action="store_true", help="check the store without fetching GWL")
    p.add_argument("--test-mail", action="store_true", help="send a test mail and exit")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    if a.test_mail:
        acfg = alert_config(cfg)
        msg = EmailMessage()
        msg["Subject"] = "[GWL] test mail"
        msg["From"] = acfg["mail"]["from"] or acfg["mail"]["user"] or "gwl-alerts@localhost"
        msg["To"] = ", ".join(acfg["mail"]["to"])
        msg.set_content("The GWL alert mail settings work.")
        print("sent" if send(msg, acfg["mail"]) else "not sent: no smtp_host or no recipients")
    elif a.once:
        print(check(cfg, fetch=not a.no_fetch))
    else:
        run_notifier(cfg)


if __name__ == "__main__":
    main()
