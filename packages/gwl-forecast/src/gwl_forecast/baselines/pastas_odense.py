"""Short-term (7-day) pastas forecasts for the five Odense sensors.

Standalone by design: no ``transfer_eval`` import, so this runs in a notebook
without pulling in the torch/lightning model stack. Metrics are the same four
(mae / rmse / nse / bias) computed here in ten lines.

DATA comes from ``preprocessing_scripts/odense_download.py``:
``dataset/groundwater/odense/odense_hourly.csv`` -- five wells, DMI rain from
station 05408 and Makkink reference ET derived from station 06126, since DMI
publishes no evaporation of its own.

WHY HOURLY. The signal itself is smooth -- sd of 1 h differences is 50-100x
below the record's spread, lag-1 autocorrelation is 1.000 to three decimals,
the diurnal cycle spans 5-12 mm -- which argues that the *dynamics* are daily.
Measured, though, hourly wins at every lead:

    lead   daily MAE   NSE  |  hourly MAE   NSE
       1      0.0194 0.989  |     0.0147 0.994
       3      0.0466 0.947  |     0.0321 0.975
       7      0.0958 0.788  |     0.0631 0.908

34% lower error at day 7. Not because the dynamics are sub-daily, but because
of the ANCHOR: each forecast is conditioned on the last observation before its
origin, and hourly that observation is at most an hour old instead of up to a
day. Note the fit statistics move the OTHER way (EVP 12-33% hourly vs 21-78%
daily) -- EVP scores the simulation against observations on the model grid, and
hourly has more variation to explain. Fit quality and forecast skill are not
the same question here.

``freq="D"`` remains available; ``load_data`` / ``fit_all`` / ``forecast_all``
all take it and thread it through consistently.

WHAT IS BEING MEASURED. Forecasts use OBSERVED weather over the horizon, so
this is the perfect-foresight ceiling -- what the groundwater model can do when
the weather is known. It is not an operational forecast score; no weather
forecast enters anywhere.

Each forecast is anchored on the last observation before its origin: the
residual there decays into the horizon with the fitted AR timescale,
``sim(t) + res(t0) * exp(-(t - t0) / alpha)``. Over a 7-day horizon that
anchoring dominates -- without it the forecast is just a slice of one long
simulation and starts wherever the fit happens to sit.

    from gwl_forecast.baselines import pastas_odense as bpo
    data = bpo.load_data()
    fits = bpo.fit_all(data)
    fc   = bpo.forecast_all(fits, data)
    bpo.plot_skill(bpo.skill_by_lead(fc))
"""

from __future__ import annotations


import numpy as np
import pandas as pd
from gwl_data import paths
from gwl_forecast.baselines import pastas_shim  # noqa: F401 - patches pastas on import
from forecastlib import PastasWrapper

DATA_DAILY = paths.ODENSE_ROOT / "odense_daily.csv"
DATA_HOURLY = paths.ODENSE_ROOT / "odense_hourly.csv"
LOG_BASE = paths.LOGS_ROOT / "pastas_odense"
WELLS = ["DK_35163", "DK_35196", "DK_35229", "DK_35230", "DK_35262"]

#: Fit before this, score after. ~6 months of fit and ~3.5 of test out of the
#: 9.5 available. Moving it earlier buys origins at the cost of a shorter fit,
#: which a 9-month record can ill afford.
TEST_START = pd.Timestamp("2026-05-01")
HORIZON = 7          # days
MODEL = dict(stress_model="recharge", recharge_class="linear",
             rfunc_class="exponential", noise_model=True, warmup=180)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data(freq: str = "h") -> dict[str, pd.Series | pd.DataFrame]:
    """Observations + stresses, tz-naive (pastas rejects tz-aware indices).

    ``prec`` and ``evap`` are returned in **metres/day**: pastas' recharge model
    expects both stresses in the same unit as the head, and the heads here are
    metres.
    """
    path = DATA_DAILY if freq == "D" else DATA_HOURLY
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = df.index.tz_localize(None) if df.index.tz is not None else df.index
    have = [w for w in WELLS if w in df.columns]
    # ET0 inherits the radiation gaps (~0.4% hourly). Interpolated, not
    # zero-filled: unlike a rain SUM, evaporation is a smooth driver and a zero
    # would assert "no evaporation happened", which is a stronger claim than
    # "not measured". prec keeps its zero-fill for the opposite reason.
    evap = (df["et0_mm"] / 1000.0).interpolate(limit_direction="both")
    return {
        "obs": df[have],
        "prec": (df["rain_mm"] / 1000.0).fillna(0.0).rename("prec"),
        "evap": evap.rename("evap"),
        "freq": freq,
        "wells": have,
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit_well(ts_id: str, obs: pd.Series, prec: pd.Series, evap: pd.Series,
             test_start: pd.Timestamp = TEST_START, freq: str = "h",
             model_cfg: dict | None = None, save: bool = True) -> PastasWrapper:
    """One PastasWrapper fitted strictly before *test_start*.

    Full-length stresses are attached at construction so ``predict(tmax=...)``
    can simulate past the fit period without re-supplying them.

    ``freq`` needs setting in TWO places, and PastasWrapper does neither.
    It stores its own ``freq`` only in the saved hyperparameters; the pastas
    Model keeps ``settings["freq"] = "D"``. The consequences are both silent:

    * the fit runs with hourly observations but a DAILY simulation grid, so an
      "hourly" run is really hourly-obs-on-daily-dynamics;
    * ``predict`` then returns a daily series, every hourly forecast step lands
      on a NaN, and the evaluation comes back empty rather than wrong.

    So the frequency is written onto ``model.settings`` before solving and
    passed to ``solve(freq=...)`` explicitly.
    """
    cfg = {**MODEL, **(model_cfg or {})}
    log_dir = LOG_BASE / f"{ts_id}_{cfg.get('model_id', 'odense_v1')}"
    wrapper = PastasWrapper({
        "freq": freq,
        "model_name": ts_id,
        "model_id": cfg.get("model_id", "odense_v1"),
        "stress_model": cfg["stress_model"],
        "recharge_class": cfg["recharge_class"],
        "rfunc_class": cfg["rfunc_class"],
        "noise_model": cfg["noise_model"],
        "noise": cfg["noise_model"],
        # 180 d, not the 365 used for Husum: with a 9-month record a one-year
        # warmup would consume the entire fit period.
        "warmup": int(cfg["warmup"]),
        "obs_train": obs[obs.index < test_start].dropna(),
        "prec": prec, "evap": evap,
        "include_well": False,
        "evap_name": "evap", "prec_name": "prec",
        "target_sensor_name": ts_id,
        "log_dir": str(log_dir),
    })
    # Set the frequency on the model BEFORE fitting. wrapper.fit() calls
    # solve() without a freq argument, and solve() then falls back to
    # settings["freq"] -- so this is what actually moves the simulation grid.
    # Calling solve() directly instead is not an option: this pastas version
    # raises on the `noise=` argument that fit() knows how to avoid.
    wrapper.model.settings["freq"] = freq
    wrapper.fit(report=cfg.get("report", False))
    if save:
        log_dir.mkdir(parents=True, exist_ok=True)
        wrapper.save(log_dir=str(log_dir))
    return wrapper


def fit_all(data: dict, **kw) -> dict[str, PastasWrapper]:
    kw.setdefault("freq", data.get("freq", "h"))
    out = {}
    for w in data["wells"]:
        obs = data["obs"][w].dropna()
        try:
            out[w] = fit_well(w, obs, data["prec"], data["evap"], **kw)
            r = out[w].model.stats
            print(f"  {w}: fitted   EVP={r.evp():.1f}%  RMSE={r.rmse():.4f} m")
        except Exception as e:  # noqa: BLE001 - one bad well must not stop the rest
            print(f"  {w}: FAILED   {type(e).__name__}: {e}")
    return out


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------
def anchor_simulation(sim: pd.Series, obs: pd.Series, origin: pd.Timestamp,
                      alpha: float | None, step: pd.Timedelta) -> pd.Series:
    """Condition a simulation on the last observation at or before *origin*.

    The elapsed time in the decay is in DAYS as a float, not ``.days``: pastas
    fits ``noise_alpha`` in days, and integer ``.days`` truncates, which at
    hourly resolution makes the whole first day decay by exactly zero.
    """
    if alpha is None:
        return sim
    t0 = obs.loc[:origin].last_valid_index()
    if t0 is None or t0 not in sim.index:
        return sim
    res0 = float(obs.loc[t0] - sim.loc[t0])
    tail = sim.loc[t0:]
    elapsed_d = (tail.index - t0).total_seconds() / 86400.0
    decay = np.exp(-elapsed_d / alpha)
    return pd.concat([sim.loc[:t0 - step], tail + res0 * decay])


def forecast_frame(wrapper: PastasWrapper, obs: pd.Series, ts_id: str,
                   test_start: pd.Timestamp = TEST_START, horizon_days: int = HORIZON,
                   freq: str = "h", origin_every: int = 1,
                   anchor: bool = True) -> pd.DataFrame:
    """Rolling forecasts out to *horizon_days*, long format.

    ``freq`` sets the step size, so the horizon is 7 leads daily and 168 hourly
    while covering the same physical week -- ``lead`` is therefore in units of
    ``freq``, and ``lead_days`` is added so the two resolutions can be plotted
    on one axis.

    Origins are a regular grid rather than issuance dates: with no weather
    forecast involved nothing pins them to a release schedule, so a dense grid
    simply buys more samples. ``origin_every`` is counted in DAYS at both
    resolutions, otherwise the hourly run would produce 24x more origins and
    the two would not be comparable.
    """
    alpha = None
    if anchor and "noise_alpha" in wrapper.model.parameters.index:
        alpha = float(wrapper.model.parameters.loc["noise_alpha", "optimal"])

    step = pd.Timedelta(1, unit=freq)
    n_steps = int(pd.Timedelta(days=horizon_days) / step)
    # model.simulate, not wrapper.predict: the wrapper drops the freq argument,
    # so predict() would hand back a daily series regardless (see fit_well).
    sim = wrapper.model.simulate(tmax=obs.index.max(), freq=freq)
    origins = pd.date_range(test_start,
                            obs.index.max() - pd.Timedelta(days=horizon_days),
                            freq=f"{origin_every}D")
    rows = []
    for R in origins:
        pred_s = anchor_simulation(sim, obs, R, alpha, step)
        steps = pd.date_range(R + step, periods=n_steps, freq=freq)
        pred, true = pred_s.reindex(steps), obs.reindex(steps)
        if pred.isna().any() or true.isna().any():
            continue
        lead = np.arange(1, n_steps + 1)
        rows.append(pd.DataFrame({
            "ts_id": ts_id, "origin": R, "lead": lead,
            "lead_days": lead * (step / pd.Timedelta(days=1)),
            "pred": pred.to_numpy(), "true": true.to_numpy(),
            # Carry the last observation before the origin forward. Not a
            # nicety: groundwater barely moves in a week, so a model can post
            # NSE 0.9 at 7 days and still add nothing. Every number this module
            # produces has to be read against this column.
            "pers": float(obs.loc[:R].iloc[-1]),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def forecast_all(fits: dict, data: dict, **kw) -> pd.DataFrame:
    kw.setdefault("freq", data.get("freq", "h"))
    frames = [forecast_frame(w, data["obs"][k].dropna(), k, **kw)
              for k, w in fits.items()]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Structural hyperparameter search
# ---------------------------------------------------------------------------
# Pastas estimates its own PARAMETERS; what is searched here are the structural
# choices. The default exponential response pinned `recharge_f` at its -2 bound
# on these wells - the same pathology the Husum config documents, where the
# spline response fixed it - so the response function has to be searched, not
# assumed.
HYPEROPT_GRID = {
    "recharge_class": ["linear", "flex", "berendrecht", "peterson"],
    "rfunc_class": ["exponential", "gamma", "spline", "doubleexponential"],
}


def optimize_well(ts_id: str, obs: pd.Series, prec: pd.Series, evap: pd.Series,
                  freq: str = "h", grid: dict | None = None,
                  test_start: pd.Timestamp = TEST_START,
                  val_days: int = 60,
                  selection: str = "forecast") -> tuple[dict, pd.DataFrame]:
    """Grid-search the structural choices for one well.

    ``selection="aic"`` fits on everything before *test_start* and ranks by
    Akaike information criterion. ``selection="forecast"`` instead holds out a
    validation window and ranks by 7-day forecast MAE relative to persistence.

    ``selection="forecast"`` is the DEFAULT, and the reason is measured, not
    assumed. Selecting by AIC picks the gamma response for all five wells and
    forecasts **25-39% WORSE than persistence**, where the unsearched
    exponential was 3% better. The culprit is visible in the fitted
    ``noise_alpha``: 85-872 days. At that autocorrelation the effective sample
    size is a tiny fraction of the nominal one, but AIC's complexity penalty
    scales with the nominal count -- which is enormous at hourly resolution --
    so it licenses a flexible response that is fitting noise.

    Fit quality and forecast skill are not merely different here; on this record
    they point in opposite directions. So the search scores what the system is
    for: 7-day forecast MAE on a validation window, relative to persistence.
    ``selection="aic"`` remains available, and preserves the full fit length,
    but do not use it without checking the persistence column.
    """
    from itertools import product

    grid = grid or HYPEROPT_GRID
    # For forecast selection the fit has to stop before the validation window,
    # otherwise the combos are ranked on data they were fitted to.
    val_start = test_start - pd.Timedelta(days=val_days)
    fit_until = val_start if selection == "forecast" else test_start

    rows, models = [], {}
    for rch, rfunc in product(grid["recharge_class"], grid["rfunc_class"]):
        combo = {"recharge_class": rch, "rfunc_class": rfunc}
        row = {"ts_id": ts_id, **combo}
        try:
            w = fit_well(ts_id, obs, prec, evap, test_start=fit_until, freq=freq,
                         model_cfg={**combo, "report": False}, save=False)
            row["aic"] = float(w.model.stats.aic())
            row["evp"] = float(w.model.stats.evp())
            pars = w.model.parameters
            # A parameter sitting on its bound means the fit could not place it;
            # such a combo is reported but must not be selected.
            row["at_bound"] = bool(((pars.optimal <= pars.pmin * 1.001)
                                    | (pars.optimal >= pars.pmax * 0.999))
                                   .where(pars.vary).any())
            row["noise_alpha"] = float(pars.optimal.get("noise_alpha", np.nan))
            if selection == "forecast":
                v = forecast_frame(w, obs, ts_id, test_start=val_start,
                                   freq=freq, origin_every=2)
                v = v[v.origin < test_start]
                if len(v):
                    mae = (v.pred - v.true).abs().mean()
                    mae_p = (v.pers - v.true).abs().mean()
                    row["val_mae"] = mae
                    row["val_gain"] = 1 - mae / mae_p
            models[(rch, rfunc)] = w
        except Exception as e:  # noqa: BLE001 - a failing combo just scores nan
            row["error"] = f"{type(e).__name__}: {e}"
        rows.append(row)

    res = pd.DataFrame(rows)
    key, better_is = ("val_gain", "max") if selection == "forecast" else ("aic", "min")
    if key not in res.columns:
        raise RuntimeError(f"{ts_id}: every hyperopt combination failed "
                           f"(no {key} produced)")
    finite = res[key].notna()
    # at_bound is NaN for combos that raised, and a NaN must count as "unusable"
    # rather than propagate through the mask - `~` on a float NaN raises.
    clean = ~res.get("at_bound", pd.Series(False, index=res.index)).fillna(True).astype(bool)
    ok = res[finite & clean]
    if ok.empty:                      # every surviving combo hit a bound
        ok = res[finite]
    if ok.empty:
        raise RuntimeError(f"{ts_id}: every hyperopt combination failed")
    best = ok.loc[ok[key].idxmax() if better_is == "max" else ok[key].idxmin()]
    return {"recharge_class": best["recharge_class"],
            "rfunc_class": best["rfunc_class"]}, res


def optimize_all(data: dict, **kw) -> tuple[dict, pd.DataFrame]:
    """Search every well; returns (best per well, full result table)."""
    kw.setdefault("freq", data.get("freq", "h"))
    best, tables = {}, []
    for w in data["wells"]:
        obs = data["obs"][w].dropna()
        try:
            b, res = optimize_well(w, obs, data["prec"], data["evap"], **kw)
            best[w] = b
            tables.append(res)
            print(f"  {w}: {b['recharge_class']}/{b['rfunc_class']}")
        except Exception as e:  # noqa: BLE001
            print(f"  {w}: FAILED {type(e).__name__}: {e}")
    return best, (pd.concat(tables, ignore_index=True) if tables else pd.DataFrame())


def fit_best(data: dict, best: dict, **kw) -> dict[str, PastasWrapper]:
    """Refit each well with its winning structure."""
    kw.setdefault("freq", data.get("freq", "h"))
    out = {}
    for w, combo in best.items():
        obs = data["obs"][w].dropna()
        out[w] = fit_well(w, obs, data["prec"], data["evap"],
                          model_cfg=combo, **kw)
        m = out[w].model
        print(f"  {w}: {combo['recharge_class']}/{combo['rfunc_class']}  "
              f"EVP={m.stats.evp():.1f}%  noise_alpha="
              f"{m.parameters.optimal.get('noise_alpha', float('nan')):.0f} d")
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def skill_by_lead(fc: pd.DataFrame, pooled: bool = True) -> pd.DataFrame:
    """mae / rmse / nse / bias per lead.

    ``pooled`` sums the squared errors over wells before forming the ratio,
    rather than averaging per-well NSEs. NSE's denominator is a per-well
    variance, so a plain mean is steered by whichever well has the flattest
    record -- with five wells that is a real risk, not a technicality.
    """
    out = []
    for lead, g in fc.groupby("lead"):
        row = {"lead": lead, "lead_days": g.lead_days.iloc[0],
               "n_origins": g.origin.nunique(),
               "mae": (g.pred - g.true).abs().mean(),
               "bias": (g.pred - g.true).mean(),
               "mae_pers": (g.pers - g.true).abs().mean()}
        row["gain_vs_pers"] = 1 - row["mae"] / row["mae_pers"]
        if pooled:
            sse = ((g.true - g.pred) ** 2).sum()
            sst = g.groupby("ts_id").true.transform(lambda s: (s - s.mean()) ** 2).sum()
            row["rmse"] = np.sqrt(sse / len(g))
            row["nse"] = 1 - sse / sst
            row["nse_pers"] = 1 - ((g.true - g.pers) ** 2).sum() / sst
        else:
            per = g.groupby("ts_id").apply(
                lambda d: 1 - ((d.true - d.pred) ** 2).sum()
                / ((d.true - d.true.mean()) ** 2).sum(), include_groups=False)
            row["rmse"] = np.sqrt(((g.true - g.pred) ** 2).mean())
            row["nse"] = per.mean()
        out.append(row)
    return pd.DataFrame(out).set_index("lead")


def skill_by_well(fc: pd.DataFrame) -> pd.DataFrame:
    """Per-well skill pooled over all leads and origins."""
    out = []
    for ts, g in fc.groupby("ts_id"):
        sse = ((g.true - g.pred) ** 2).sum()
        sst = ((g.true - g.true.mean()) ** 2).sum()
        out.append({"ts_id": ts, "n": len(g),
                    "mae": (g.pred - g.true).abs().mean(),
                    "rmse": np.sqrt(sse / len(g)),
                    "nse": 1 - sse / sst,
                    "bias": (g.pred - g.true).mean()})
    return pd.DataFrame(out).set_index("ts_id")
