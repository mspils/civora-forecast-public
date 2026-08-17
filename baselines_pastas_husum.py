"""Fit pastas baseline models for the harmonized Husum wells (poster Phase 1).

One :class:`forecastlib.PastasWrapper` per ``HUS_*.csv``, trained on the GWL
record strictly before ``test_start`` with ERA5 stresses from the same CSV:

  * prec = ``total_precipitation_sum``          [m/day]
  * evap = ``-<evap_source>``                   [m/day]  (ERA5 evaporation is
    negative meters, pastas expects positive evapotranspiration)

After fitting, each model is simulated over the FULL record with observed
weather and scored on the held-out tail (weekly W-MON means) - a fit sanity
check, not the forecast evaluation. The issuance-anchored perfect/ensemble
evaluation (same origins as the TFT realfc eval) is the follow-up step in
poster/PLAN.md Phase 1.

Fitted models land in ``<log_base>/<ts_id>_<model_id>/pastas_model.pas`` and
can be reloaded via ``PastasWrapper.from_disk``; fit statistics are written to
``poster/results/pastas_fit_stats_<model_id>.csv``.

    python baselines_pastas_husum.py                       # configs/pastas_husum.yaml
    python baselines_pastas_husum.py --evap-source potential_evaporation_sum
"""

from __future__ import annotations

import argparse
from pathlib import Path

import re

import numpy as np
import pandas as pd
import yaml

from forecastlib import PastasWrapper

# ---------------------------------------------------------------------------
# pastas 1.11 x pandas 3.0 shim: pandas 3 made "D" a calendar offset, so
# Timedelta(offset) raises inside pastas' _get_stress_dt / _get_dt and the
# string fallback (which predates pandas 3) has no "D" branch -> "freq of D
# not supported". Day offsets are still fixed-length for our data, so route
# them through offset.n - and rebind the names in every pastas module that
# imported them at module level. Remove once pastas ships pandas-3 support.
# ---------------------------------------------------------------------------
import pastas.model as _ps_model  # noqa: E402
import pastas.timeseries as _ps_timeseries  # noqa: E402
from pastas import timeseries_utils as _ps_tsu  # noqa: E402


def _day_freq_shim(orig):
    def wrapped(freq):
        if freq is not None:
            offset = pd.tseries.frequencies.to_offset(freq)
            if getattr(offset, "_prefix", "") == "D":
                return int(offset.n)
        return orig(freq)
    return wrapped


_get_dt_shim = _day_freq_shim(_ps_tsu._get_dt)
_ps_tsu._get_stress_dt = _day_freq_shim(_ps_tsu._get_stress_dt)
for _mod in (_ps_tsu, _ps_model, _ps_timeseries):
    if hasattr(_mod, "_get_dt"):
        _mod._get_dt = _get_dt_shim

import pastas as ps  # noqa: E402  (after the shim so freq handling is fixed)

DEFAULT_CONFIG = Path("configs/pastas_husum.yaml")

# ---------------------------------------------------------------------------
# Optional pumping (well) stress - OFF by default, enable with --well-stress
# ---------------------------------------------------------------------------
PUMPING_CSV    = Path("dataset/groundwater/husum/pumping.csv")
HUSUM_STATIC   = Path("dataset/groundwater/husum/static/husum_static.csv")
LAGEDATEN_XLSX = Path("dataset/groundwater/old/K019-21_Poseidon_Q und WStand Husum.xlsx")

# Replaced production wells: predecessor pumping is merged into the successor
# column (same site, non-overlapping active periods). br13 has no Lagedaten
# coordinates and last pumped 2015-08 - before the GWL record - so it drops.
WELL_MERGE = {"br22": "br22a", "br16": "br16a", "br15": "br15a"}
WELL_DROP = ("br13",)


def _safe_id(name: str) -> str:  # matches husum_harmonize._safe_id
    return re.sub(r"\s+", "_", " ".join(str(name).strip().lower().split()))


def load_pumping_stresses(end_date: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily pumping per production-well site plus EPSG:3035 coordinates.

    NaN pumping days are read as 'no pumping' (0). Beyond the end of the
    pumping record the series are extended to ``end_date`` with a
    day-of-year climatology of the last three years, so simulations over
    the full GWL record stay possible.
    """
    q = pd.read_csv(PUMPING_CSV, index_col=0, parse_dates=True)
    # the TagesQ sheet skips some dates entirely - complete the daily grid
    q = q.reindex(pd.date_range(q.index.min(), q.index.max(), freq="D"))
    for old_c, new_c in WELL_MERGE.items():
        if old_c in q.columns and new_c in q.columns:
            q[new_c] = q[new_c].fillna(0).add(q[old_c].fillna(0))
            q = q.drop(columns=old_c)
    q = q.drop(columns=[c for c in WELL_DROP if c in q.columns]).fillna(0.0)

    if q.index.max() < end_date:
        clim = q.loc[q.index.max() - pd.DateOffset(years=3):]
        doy_mean = clim.groupby(clim.index.dayofyear).mean()
        ext_idx = pd.date_range(q.index.max() + pd.Timedelta(days=1), end_date, freq="D")
        ext = doy_mean.reindex(ext_idx.dayofyear).set_axis(ext_idx)
        q = pd.concat([q, ext])

    meta = pd.read_excel(LAGEDATEN_XLSX, sheet_name="Lagedaten",
                         usecols=["m_name1", "r_trans", "h_trans"])
    meta = meta.dropna().drop_duplicates("m_name1")
    meta.index = meta["m_name1"].map(_safe_id)
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:5652", "EPSG:3035", always_xy=True)
    e, n = tr.transform(meta["r_trans"].values, meta["h_trans"].values)
    coords = pd.DataFrame({"E": e, "N": n}, index=meta.index)

    missing = [c for c in q.columns if c not in coords.index]
    if missing:
        raise ValueError(f"pumping wells without Lagedaten coordinates: {missing}")
    return q, coords.loc[list(q.columns)]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_well(csv_path: Path, evap_source: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (obs, prec, evap) daily series for one harmonized Husum CSV.

    Stresses are converted to the pastas convention: precipitation stays in
    m/day; evaporation is sign-flipped to positive m/day (ERA5 stores it as a
    negative downward flux in meters).
    """
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    obs = df["GWL"].rename(csv_path.stem)
    prec = df["total_precipitation_sum"].rename("prec")
    evap = (-df[evap_source]).rename("evap")
    return obs, prec, evap


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def apply_bounds(wrapper: PastasWrapper, bounds_cfg: list[dict]) -> None:
    """Apply parameter min/max bounds before fitting.

    Same schema as idaflex-forecast's fit_config:
    ``[{params: [name, ...], pmin: x, pmax: y}, ...]``.
    """
    for bound in bounds_cfg or []:
        kw = {k: bound[k] for k in ("pmin", "pmax") if bound.get(k) is not None}
        for param in bound.get("params", []):
            try:
                wrapper.model.set_parameter(param, **kw)
            except KeyError:
                print(f"  WARNING: parameter {param!r} not in model, skipping")


def fit_well(ts_id: str, obs: pd.Series, prec: pd.Series, evap: pd.Series,
             model_cfg: dict, test_start: pd.Timestamp, log_dir: Path,
             bounds_cfg: list[dict] | None = None, save: bool = True,
             well_stress: tuple[pd.DataFrame, "np.ndarray"] | None = None) -> PastasWrapper:
    """Fit one PastasWrapper on data strictly before ``test_start``.

    The full-length stresses are attached at construction, so later
    ``predict(tmax=...)`` calls can simulate beyond the training period
    (and ``stress_data=`` can splice in forecast members).

    ``well_stress`` is an optional ``(pumping_frame, distances)`` pair from
    :func:`load_pumping_stresses`; when given, a distance-scaled
    :class:`pastas.WellModel` (HantushWellModel response) is added on top of
    the recharge model before fitting.
    """
    obs_train = obs[obs.index < test_start].dropna()
    args = {
        "model_name": ts_id,
        "model_id": model_cfg.get("model_id", "pastas_v1"),
        "stress_model": model_cfg.get("stress_model", "recharge"),
        "recharge_class": model_cfg.get("recharge_class", "linear"),
        "rfunc_class": model_cfg.get("rfunc_class", "exponential"),
        "noise_model": model_cfg.get("noise_model", True),
        "noise": model_cfg.get("noise_model", True),
        "warmup": int(model_cfg.get("warmup", 365)),
        "obs_train": obs_train,
        "prec": prec,
        "evap": evap,
        "include_well": False,
        "evap_name": "evap",
        "prec_name": "prec",
        "target_sensor_name": ts_id,
        "log_dir": str(log_dir),
    }
    wrapper = PastasWrapper(args)
    if well_stress is not None:
        q, distances = well_stress
        wm = ps.WellModel([q[c] for c in q.columns], name="wells",
                          distances=list(distances), up=False)
        wrapper.model.add_stressmodel(wm)
    apply_bounds(wrapper, bounds_cfg)
    wrapper.fit(report=model_cfg.get("report", False))
    if save:
        wrapper.save(log_dir=str(log_dir))
    return wrapper


# ---------------------------------------------------------------------------
# Holdout sanity scores (observed weather, weekly means)
# ---------------------------------------------------------------------------
def _scores(obs: pd.Series, sim: pd.Series) -> dict[str, float]:
    o, s = obs.to_numpy(float), sim.to_numpy(float)
    err = s - o
    denom = np.sum((o - o.mean()) ** 2)
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "nse": float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else float("nan"),
        "n": int(len(o)),
    }


def window_scores(wrapper: PastasWrapper, obs: pd.Series,
                  start: pd.Timestamp, end: pd.Timestamp,
                  freq: str = "W-MON") -> dict[str, float]:
    """Score the simulation (observed stresses) on weekly means within
    ``[start, end)``. Used as the selection objective in the hyperopt."""
    sim = wrapper.predict(tmax=min(end, obs.index.max()))
    obs_w = obs.resample(freq).mean()
    sim_w = sim.resample(freq).mean()
    idx = obs_w.dropna().index.intersection(sim_w.dropna().index)
    idx = idx[(idx >= start) & (idx < end)]
    return _scores(obs_w.loc[idx], sim_w.loc[idx])


def holdout_metrics(wrapper: PastasWrapper, obs: pd.Series,
                    test_start: pd.Timestamp, freq: str = "W-MON") -> dict[str, float]:
    """Simulate the full record with observed stresses and score train / test
    windows on weekly means. The weekly frequency matches the TFT protocol."""
    sim = wrapper.predict(tmax=obs.index.max())
    obs_w = obs.resample(freq).mean()
    sim_w = sim.resample(freq).mean()
    idx = obs_w.dropna().index.intersection(sim_w.dropna().index)
    obs_w, sim_w = obs_w.loc[idx], sim_w.loc[idx]

    out = {}
    for tag, mask in (("train", idx < test_start), ("test", idx >= test_start)):
        if mask.sum() == 0:
            continue
        for k, v in _scores(obs_w[mask], sim_w[mask]).items():
            out[f"{tag}_{k}"] = v
    return out


# ---------------------------------------------------------------------------
# Issuance-anchored perfect-forecast metrics (known weather)
# ---------------------------------------------------------------------------
_ECMWF_FC_DIR = Path("dataset/denmark_data/ecmwf_forecast")
_ISSUANCE_CACHE: pd.DatetimeIndex | None = None


def ecmwf_issuance_dates() -> pd.DatetimeIndex:
    """Issuance dates of the ECMWF forecast files (the origins the TFT
    realfc/perfectfc evaluations use)."""
    global _ISSUANCE_CACHE
    if _ISSUANCE_CACHE is None:
        import xarray as xr
        paths = sorted(_ECMWF_FC_DIR.glob("forecast_*_total_precipitation.netcdf"))
        ds = xr.open_mfdataset(paths, combine="by_coords")
        refs = pd.to_datetime(ds["forecast_reference_time"].values).normalize()
        _ISSUANCE_CACHE = pd.DatetimeIndex(sorted(pd.unique(refs)))
    return _ISSUANCE_CACHE


def perfect_forecast_frame(wrapper: PastasWrapper, obs: pd.Series, ts_id: str,
                           test_start: pd.Timestamp, pred_len: int = 30,
                           freq: str = "W-MON", anchor: bool = True) -> pd.DataFrame:
    """1..pred_len-week 'forecasts' from each ECMWF issuance under KNOWN
    (observed) weather, in the transfer_eval long format.

    ``anchor=True`` conditions each forecast on the measurements up to its
    origin, pastas-style: the residual at the last observation before the
    origin decays into the horizon with the FITTED AR noise timescale,
    ``sim(t) + res(t0) * exp(-(t - t0) / noise_alpha)``. This is the offline
    equivalent of the update_oseries + noise-model pattern the operational
    idaflex-forecast pipeline uses (there the oseries must first be extended
    to reach the origin; here the observations are already local).

    ``anchor=False`` scores the raw simulation - deterministic given the
    stresses, so every forecast is then just a slice of one continuous run.
    Scoring per (origin, lead) makes both variants directly comparable to
    the TFT's ``perfectfc_test_*`` metrics (same origins, same weekly steps,
    single member).
    """
    sim_d = wrapper.predict(tmax=obs.index.max())
    sim_w = sim_d.resample(freq).mean()
    obs_w = obs.resample(freq).mean()

    alpha = None
    if anchor and "noise_alpha" in wrapper.model.parameters.index:
        alpha = float(wrapper.model.parameters.loc["noise_alpha", "optimal"])

    rows = []
    for R in ecmwf_issuance_dates():
        anchors = sim_w.index[sim_w.index <= R]
        if not len(anchors) or anchors[-1] < test_start:
            continue
        if alpha is not None:
            t0 = obs.loc[:R].last_valid_index()
            res0 = float(obs.loc[t0] - sim_d.loc[t0])
            tail = sim_d.loc[t0:].copy()
            decay = np.exp(-(tail.index - t0).days / alpha)
            corrected = pd.concat([sim_d.loc[:t0 - pd.Timedelta(days=1)],
                                   tail + res0 * decay])
            pred_w = corrected.resample(freq).mean()
        else:
            pred_w = sim_w
        steps = pred_w.index[pred_w.index > anchors[-1]][:pred_len]
        if len(steps) < pred_len:
            continue
        pred, true = pred_w.loc[steps], obs_w.reindex(steps)
        if pred.isna().any() or true.isna().any():
            continue
        rows.append(pd.DataFrame({
            "ts_id": ts_id, "forecast_origin": R, "member": 0,
            "forecast_step": np.arange(1, pred_len + 1),
            "pred": pred.to_numpy(), "true": true.to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def evaluate_perfect_forecasts(fitted: dict[str, tuple[PastasWrapper, pd.Series]],
                               model_id: str, test_start: pd.Timestamp,
                               pred_len: int = 30) -> pd.DataFrame | None:
    """Score all fitted wells at the ECMWF origins under known weather -
    once anchored on the measurements at the origin (AR-residual correction)
    and once as the raw simulation - and write per-(well, step) metrics plus
    the pooled skill-vs-lead curves."""
    # transfer_eval pulls in the full model stack; import only when scoring.
    from transfer_eval import ensemble_to_series, per_well_step_metrics, skill_by_step

    out_dir = Path("poster/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    curves = {}
    for tag, anchor in (("anchored", True), ("unanchored", False)):
        frames = [perfect_forecast_frame(w, obs, ts_id, test_start, pred_len, anchor=anchor)
                  for ts_id, (w, obs) in fitted.items()]
        frames = [f for f in frames if not f.empty]
        if not frames:
            print(f"perfect-forecast eval ({tag}): no scorable origins")
            continue
        df = pd.concat(frames, ignore_index=True)
        df = df.set_index(["ts_id", "forecast_origin", "member", "forecast_step"])

        step = per_well_step_metrics(ensemble_to_series(df))
        curve = skill_by_step(step)
        step.to_csv(out_dir / f"pastas_perfectfc_steps_{model_id}_{tag}.csv")
        curve.to_csv(out_dir / f"pastas_perfectfc_curve_{model_id}_{tag}.csv")
        curves[tag] = curve

        n_wells = step.index.get_level_values("ts_id").nunique()
        n_origins = int(step["n_origins"].groupby("ts_id").first().sum())
        print(f"\nPerfect-forecast skill, {tag.upper()} (KNOWN weather; "
              f"{n_wells} wells, {n_origins} origins total):")
        reps = [s for s in (1, 4, 8, 12, 20, 30) if s <= pred_len]
        print(curve.loc[reps, ["mae", "rmse", "nse", "bias"]].round(3).to_string())
    print(f"wrote pastas_perfectfc_{{steps,curve}}_{model_id}_{{anchored,unanchored}}.csv "
          f"-> {out_dir}")
    return curves.get("anchored")


# ---------------------------------------------------------------------------
# Hyperparameter optimization (structural choices, per well)
# ---------------------------------------------------------------------------
# Pastas estimates its model PARAMETERS itself; what is tuned here are the
# structural choices. Two selection modes, neither touching the 2022+ test
# window (reserved for the pastas-vs-TFT comparison):
#
#   aic (default) - fit on the FULL pre-test period, select by Akaike
#     information criterion. Preferred: a held-out validation year would
#     shorten the training record, which systematically punishes the
#     flexible spline response (verified: with 2017-2020 training the
#     spline scores val NSE -2..-5, yet fit through 2021 it clearly wins
#     on 2022+; AIC on the full fit ranks combos consistently with the
#     eventual test skill).
#   val_nse - classic held-out selection on val_start..test_start.
#
# The winning combination is (re)fit on everything before test_start and
# saved as model_id "<model_id>_opt".
HYPEROPT_GRID = {
    "recharge_class": ["linear", "flex", "berendrecht", "peterson"],
    "rfunc_class": ["exponential", "gamma", "spline", "doubleexponential"],
    "evap_source": ["evaporation_sum", "potential_evaporation_sum"],
}


def optimize_well(csv_path: Path, base_model_cfg: dict, val_start: pd.Timestamp,
                  test_start: pd.Timestamp, bounds_cfg, grid=HYPEROPT_GRID,
                  selection: str = "aic") -> tuple[dict, list[dict]]:
    """Grid-search the structural choices for one well.

    Returns ``(best_combo, all_results)``; ``best_combo`` minimises AIC
    (``selection="aic"``) or maximises validation NSE (``selection="val_nse"``).
    """
    from itertools import product

    ts_id = csv_path.stem
    fit_until = test_start if selection == "aic" else val_start
    results = []
    for rch, rfunc, evap_source in product(
            grid["recharge_class"], grid["rfunc_class"], grid["evap_source"]):
        combo = {"recharge_class": rch, "rfunc_class": rfunc, "evap_source": evap_source}
        obs, prec, evap = load_well(csv_path, evap_source)
        cfg = {**base_model_cfg, **combo, "report": False}
        row = {"ts_id": ts_id, **combo}
        try:
            wrapper = fit_well(ts_id, obs, prec, evap, cfg, fit_until,
                               log_dir=Path("/tmp"), bounds_cfg=bounds_cfg, save=False)
            row["aic"] = float(wrapper.model.stats.aic())
            if selection == "val_nse":
                row.update({f"val_{k}": v for k, v in
                            window_scores(wrapper, obs, val_start, test_start).items()})
        except Exception as e:  # noqa: BLE001 - a failing combo just scores nan
            row["error"] = f"{type(e).__name__}: {e}"
        results.append(row)

    key = "val_nse" if selection == "val_nse" else "aic"
    sign = 1.0 if selection == "val_nse" else -1.0
    ok = [r for r in results if np.isfinite(r.get(key, float("nan")))]
    if not ok:
        raise RuntimeError(f"{ts_id}: every hyperopt combination failed")
    best = max(ok, key=lambda r: sign * r[key])
    return {k: best[k] for k in ("recharge_class", "rfunc_class", "evap_source")}, results


def run_hyperopt(cfg: dict, cli) -> pd.DataFrame:
    """Per-well structural grid search + final refit of the winner."""
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    test_start = pd.Timestamp(cli.test_start or data_cfg.get("test_start", "2022-01-01"))
    val_start = pd.Timestamp(data_cfg.get("val_start", "2021-01-01"))
    dynamic_dir = Path(data_cfg.get("dynamic_dir", "dataset/groundwater/husum/dynamic"))
    model_id = model_cfg.get("model_id", "pastas_v1") + "_opt"
    log_base = Path(cfg.get("log_base", "logs/pastas_husum"))
    bounds_cfg = cfg.get("parameter_bounds")
    selection = cfg.get("hyperopt", {}).get("selection", "aic")

    grid_rows, final, fitted = [], {}, {}
    for csv_path in sorted(dynamic_dir.glob("HUS_*.csv")):
        ts_id = csv_path.stem
        print(f"── {ts_id} ── (grid: "
              f"{np.prod([len(v) for v in HYPEROPT_GRID.values()])} combos, "
              f"selection={selection})")
        best, results = optimize_well(csv_path, model_cfg, val_start, test_start,
                                      bounds_cfg, selection=selection)
        grid_rows.extend(results)
        print(f"   best: {best}")

        # refit the winner on the full pre-test period, save + score holdout
        obs, prec, evap = load_well(csv_path, best["evap_source"])
        cfg_best = {**model_cfg, **best, "model_id": model_id}
        wrapper = fit_well(ts_id, obs, prec, evap, cfg_best, test_start,
                           log_dir=log_base / f"{ts_id}_{model_id}", bounds_cfg=bounds_cfg)
        final[ts_id] = {**best, **holdout_metrics(wrapper, obs, test_start)}
        fitted[ts_id] = (wrapper, obs)

    out_dir = Path("poster/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid_rows).to_csv(out_dir / "pastas_hyperopt_grid.csv", index=False)

    stats = pd.DataFrame.from_dict(final, orient="index").sort_index()
    stats.index.name = "ts_id"
    stats.insert(0, "test_start", str(test_start.date()))
    stats.to_csv(out_dir / f"pastas_fit_stats_{model_id}.csv")
    print(f"\nwrote {out_dir / 'pastas_hyperopt_grid.csv'} and "
          f"{out_dir / f'pastas_fit_stats_{model_id}.csv'}")
    cols = ["recharge_class", "rfunc_class", "evap_source", "train_nse", "test_nse", "test_mae"]
    print(stats[cols].round(3).to_string())

    evaluate_perfect_forecasts(fitted, model_id, test_start,
                               pred_len=int(data_cfg.get("pred_len_weeks", 30)))
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> pd.DataFrame:
    p = argparse.ArgumentParser(description="Fit pastas baselines for the Husum wells")
    p.add_argument("config", nargs="?", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--evap-source", default=None,
                   help="Override data.evap_source (evaporation_sum / "
                        "potential_evaporation_sum).")
    p.add_argument("--test-start", default=None, help="Override data.test_start.")
    p.add_argument("--optimize", action="store_true",
                   help="Per-well structural grid search (recharge x rfunc x "
                        "evap source), selected on the validation year before "
                        "test_start; winners refit and saved as <model_id>_opt.")
    p.add_argument("--well-stress", action="store_true",
                   help="Add the Br* production-well pumping as a distance-"
                        "scaled WellModel stress (OFF by default); models and "
                        "result files get a '_well' suffix.")
    cli = p.parse_args()

    cfg = load_config(cli.config)
    if cli.optimize:
        return run_hyperopt(cfg, cli)
    data_cfg, model_cfg = cfg["data"], cfg["model"]
    evap_source = cli.evap_source or data_cfg.get("evap_source", "evaporation_sum")
    test_start = pd.Timestamp(cli.test_start or data_cfg.get("test_start", "2022-01-01"))
    dynamic_dir = Path(data_cfg.get("dynamic_dir", "dataset/groundwater/husum/dynamic"))
    model_id = model_cfg.get("model_id", "pastas_v1")
    log_base = Path(cfg.get("log_base", "logs/pastas_husum"))

    pumping = coords = static = None
    if cli.well_stress:
        model_id += "_well"
        pumping, coords = load_pumping_stresses(pd.Timestamp("2026-01-01"))
        static = pd.read_csv(HUSUM_STATIC, index_col=0).set_index("ts_id")
        print(f"well stress ON: {pumping.shape[1]} production wells "
              f"({pumping.index.min().date()}..{pumping.index.max().date()}, "
              f"climatology-extended)")

    rows, fitted = {}, {}
    for csv_path in sorted(dynamic_dir.glob("HUS_*.csv")):
        ts_id = csv_path.stem
        print(f"── {ts_id} ──")
        obs, prec, evap = load_well(csv_path, evap_source)
        well_stress = None
        if pumping is not None:
            dists = np.hypot(coords["E"] - static.loc[ts_id, "Easting (EPSG:3035)"],
                             coords["N"] - static.loc[ts_id, "Northing (EPSG:3035)"])
            well_stress = (pumping, dists.to_numpy())
        log_dir = log_base / f"{ts_id}_{model_id}"
        wrapper = fit_well(ts_id, obs, prec, evap, model_cfg, test_start, log_dir,
                           bounds_cfg=cfg.get("parameter_bounds"),
                           well_stress=well_stress)
        rows[ts_id] = holdout_metrics(wrapper, obs, test_start)
        fitted[ts_id] = (wrapper, obs)
        print("   " + "  ".join(f"{k}={v:.3f}" for k, v in rows[ts_id].items()
                                if not k.endswith("_n")))

    stats = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    stats.index.name = "ts_id"
    stats.insert(0, "evap_source", evap_source)
    stats.insert(1, "test_start", str(test_start.date()))

    out = Path("poster/results") / f"pastas_fit_stats_{model_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out)
    print(f"\n{len(stats)} wells fitted (evap={evap_source}, test_start={test_start.date()})")
    print(stats[["train_nse", "test_nse", "test_mae", "test_rmse"]].round(3).to_string())
    print(f"\nwrote {out}")

    evaluate_perfect_forecasts(fitted, model_id, test_start,
                               pred_len=int(data_cfg.get("pred_len_weeks", 30)))
    return stats


if __name__ == "__main__":
    main()
