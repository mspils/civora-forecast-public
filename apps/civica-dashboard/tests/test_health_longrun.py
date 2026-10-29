import numpy as np
import pandas as pd
import pytest

from civica_forecasting import health, longrun
from civica_forecasting.store import Store

NOW = pd.Timestamp("2026-10-29 12:00", tz="UTC")
CFG = {"refresh_hours": 6, "models": [{"name": "m"}], "alerts": {"check_hours": 2}}
STEPS = [*health.REFRESH_STEPS, "forecast m"]


def _log(store: Store, rows):
    store._write("INSERT INTO log (time, step, ok, message) VALUES (?, ?, ?, ?)",
                 [(t.isoformat(timespec="seconds"), s, ok, msg) for t, s, ok, msg in rows])


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "s.sqlite")


def test_all_current(store):
    _log(store, [(NOW - pd.Timedelta(hours=1), s, 1, "") for s in [*STEPS, "alerts"]])
    assert health.problems(store, CFG, NOW) == []


def test_nothing_ran_collapses_to_one_line(store):
    old = NOW - pd.Timedelta(days=3)
    _log(store, [(old, s, 1, "") for s in [*STEPS, "alerts"]])
    found = health.problems(store, CFG, NOW)
    assert [p.what for p in found] == ["refresh", "alerts"]
    assert found[0].last_ok == old


def test_failing_step_reports_its_error(store):
    recent = NOW - pd.Timedelta(hours=1)
    _log(store, [(recent, s, 1, "") for s in [*STEPS, "alerts"] if s != "ens"])
    _log(store, [(NOW - pd.Timedelta(days=1), "ens", 1, ""), (recent, "ens", 0, "boom")])
    found = health.problems(store, CFG, NOW)
    assert [(p.what, p.error) for p in found] == [("ens", "boom")]


def test_old_forecast_although_steps_succeed(store):
    _log(store, [(NOW - pd.Timedelta(hours=1), s, 1, "") for s in [*STEPS, "alerts"]])
    store._write("INSERT INTO forecast (model, ts_id, origin, ens_run, member, step, target_date)"
                 " VALUES (?, ?, ?, ?, ?, ?, ?)",
                 [("m", "DK_1", "2026-10-19", "2026-10-24", 0, 1, "2026-10-26")])
    assert [p.what for p in health.problems(store, CFG, NOW)] == ["forecast"]


def _estimate(curve=True):
    q = pd.Series([9.0, 9.5, 10.0, 10.5, 11.0], index=[0.05, 0.25, 0.5, 0.75, 0.95])
    grid = np.round(np.arange(0, 3.001, 0.05), 3)
    # P(depth <= d) for terrain 12: depth = 12 - level
    c = pd.Series(np.clip((grid - 1.0) / 2.0, 0, 1), index=grid) if curve else None
    return longrun.Estimate("DK_1", "nn:x", pd.Timestamp("2025-11-01"),
                            pd.Timestamp("2026-06-01"), 12.0, q, c)


def test_percentile_interpolates_and_flags_outside():
    e = _estimate()
    assert e.percentile(10.0) == (50.0, "")
    assert e.percentile(9.25) == pytest.approx((15.0, ""))
    assert e.percentile(8.0) == (5.0, "<")
    assert e.percentile(12.0) == (95.0, ">")
    assert e.level(0.5) == 10.0


def test_p_within_shifts_to_the_stores_terrain():
    e = _estimate()
    assert e.p_within(2.0) == pytest.approx(0.5)
    # the store's terrain 10 cm higher: 2.0 m there is 1.9 m for gwl-dist
    assert e.p_within(2.0, terrain=12.1) == pytest.approx(0.45)
    assert e.p_within(3.5) is None
    assert _estimate(curve=False).p_within(2.0) is None


def test_import_keeps_every_estimate_and_shows_the_newest(tmp_path, store):
    import os

    est = pd.DataFrame({
        "well": ["DK_1", "DK_1"], "stub_start": ["2025-11-01"] * 2,
        "stub_end": ["2026-06-01"] * 2, "terrain_m": [12.0, 12.0], "model": ["nn:x"] * 2,
        "variant": ["v"] * 2, "odense_excluded": [True, False],
        "gwl_q05_m": [0.0, 9.0], "gwl_q50_m": [0.0, 10.0], "gwl_q95_m": [0.0, 11.0]})
    curves = pd.DataFrame({"well": "DK_1", "model": "nn:x", "variant": "v",
                           "depth_m": [0.0, 1.0, 2.0], "p_within": [0.0, 0.1, 0.6]})
    e, c = tmp_path / "e.parquet", tmp_path / "c.parquet"
    est.to_parquet(e)
    curves.to_parquet(c)
    cfg = {"longrun": {"estimates": str(e), "curves": str(c)}}
    assert longrun.import_files(store, cfg).startswith("1 new")
    assert longrun.import_files(store, cfg).startswith("up to date")     # same file: no-op
    got = longrun.from_store(store)["DK_1"]
    assert got.quantiles.tolist() == [9.0, 10.0, 11.0]    # the all-wells model
    assert got.p_within(1.0) == pytest.approx(0.1)
    # gwl-dist writes a new report: imported next to the old one, which is kept
    est.assign(gwl_q50_m=[0.0, 10.2]).to_parquet(e)
    os.utime(e, (1e9 + 5e8, 2e9))
    assert longrun.import_files(store, cfg).startswith("1 new")
    assert len(store.longrun(latest_only=False)) == 2
    assert longrun.from_store(store)["DK_1"].level(0.5) == pytest.approx(10.2)
    assert longrun.import_files(store, {"longrun": {"estimates": str(tmp_path / "x")}}) \
        .startswith("no estimates")


def test_refresh_requests_reach_the_loop(store, monkeypatch):
    import threading

    from civica_forecasting import service

    runs, stop = [], threading.Event()

    def fake_refresh(cfg, store_, say):
        runs.append(1)
        if len(runs) == 2:
            stop.set()

    monkeypatch.setattr(service, "refresh", fake_refresh)
    monkeypatch.setattr(service, "REQUEST_POLL_SECONDS", 0.05)
    store.request_refresh("old")                      # covered by the first refresh
    cfg = {"db": store.path, "refresh_hours": 6, "alerts": {"check_hours": 0}}
    t = threading.Thread(target=service.run_forever, args=(cfg, stop, lambda *_: None))
    t.start()
    t.join(0.5)
    assert len(runs) == 1                             # waiting for refresh_hours
    store.request_refresh("added DK_1")
    t.join(5)
    assert not t.is_alive() and len(runs) == 2
    assert store.take_refresh_requests() == []


def test_cdf_is_monotone_and_uses_the_curve():
    c = _estimate().cdf()
    assert c.is_monotonic_increasing and c.index.is_monotonic_increasing
    assert c[9.0] == 0.05 and c[10.0] == 0.5
    # from the curve: level 11.5 = depth 0.5 -> P(within) 0 -> P(level <= 11.5) = 1
    assert c[11.5] == 1.0


def test_observed_history_changes_only_at_month_ends():
    from civica_forecasting.dashboard import month_end_cutoff, observed_history

    days = pd.date_range("2026-01-01", "2026-04-15", freq="D")
    gwl = pd.Series(np.arange(len(days), dtype=float), index=days)
    cutoff = month_end_cutoff(pd.Timestamp("2026-04-15 13:00"))
    assert cutoff == pd.Timestamp("2026-04-01")
    h = observed_history(gwl, cutoff)
    assert list(h.index) == list(pd.to_datetime(["2026-01-31", "2026-02-28", "2026-03-31"]))
    assert h.loc["2026-01-31", 0.5] == 15.0              # median of days 0..30
    # April's days do not count until May
    assert observed_history(gwl, cutoff).equals(
        observed_history(gwl[:"2026-04-01"], cutoff))


def test_terrain_placeholder_is_no_terrain():
    from civica_forecasting.catalog import surveyed_terrain
    from civica_forecasting.service import terrain_levels

    got = surveyed_terrain(pd.Series([0.0, -0.67, 12.3, np.nan]))
    assert got.isna().tolist() == [True, False, False, True]
    t = terrain_levels(["DK_3055", "DK_35163"])        # 0.0 in watsonc_locations.csv
    assert "DK_3055" not in t and t["DK_35163"] == pytest.approx(10.319)


def test_every_callback_id_is_in_the_layout(store):
    """Dash's browser side refuses to fire a callback whose ids are missing
    from the layout -- the page stays empty and no request is ever sent."""
    import json

    from civica_forecasting.dashboard import build_app

    app = build_app(store, {})
    layout = json.dumps(app.layout.to_plotly_json(), default=lambda o: o.to_plotly_json())
    ids = {dep["id"] for cb in app.callback_map.values()
           for dep in [*cb["inputs"], *cb.get("state", [])]
           if isinstance(dep["id"], str) and not dep["id"].startswith("{")}  # patterns
    ids |= {part.rsplit(".", 1)[0] for key in app.callback_map
            for part in key.strip(".").split("...") if not part.startswith("{")}
    assert {i for i in ids if f'"id": "{i}"' not in layout} == set()
