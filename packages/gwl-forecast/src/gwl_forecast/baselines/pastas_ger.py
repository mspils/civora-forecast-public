#!/usr/bin/env python
"""Fit one pastas model per GEMS-GER well (3207 of them), resumably.

Why: every pastas-vs-TFT statement so far rests on 11 Husum wells, i.e. two
independent sites. GEMS-GER has 3207 wells with 32-year records, which is the
only set large enough to say anything about the two model families in general
rather than about Husum in particular.

Designed to be started and forgotten:

* **Resumable.** A well whose model directory already exists is skipped, so
  re-running after a crash costs only the wells that were still missing.
* **Parallel.** One process per well via a worker pool; pastas is single-
  threaded and each fit is independent.
* **Robust.** A failing well is recorded and the pool continues. With 3207
  wells something always fails; losing the batch to it would be absurd.
* **Incremental.** Fit statistics are appended per chunk, so a kill -9 at
  hour three does not throw away hours one and two.

    python -m gwl_forecast.baselines.pastas_ger                       # all wells, all cores
    python -m gwl_forecast.baselines.pastas_ger --workers 8 --limit 50
    python -m gwl_forecast.baselines.pastas_ger --refit               # ignore existing models

** UNITS: the two stresses do NOT arrive in the same unit. **
Verified across wells, on 2000-2010 annual totals:

    HYRAS_pr     annual SUM 552-1328 mm      -> a WEEKLY SUM   [mm/week]
    DWD_evapo_p  annual sum   83-97 mm (no)  -> a DAILY MEAN   [mm/day]
                 daily-mean x365 582-677 mm (yes)

Feeding those to a recharge model unchanged is wrong by a factor of 7. A linear
recharge absorbs it into its free `f` parameter, so the fit still converges --
which is exactly why this is worth stating: it fails silently, `f` stops meaning
anything physical, the parameter bounds no longer bracket what they were meant
to, and the non-linear recharge models (flex/berendrecht/peterson) are not
scale-invariant in E at all. Both are converted to mm/day here.

** FREQUENCY: GEMS-GER is WEEKLY (W-MON, 1669 rows, 1991-2022). ** The Husum
models are fitted on daily data. Pastas handles either, but response-function
timescales come out in the series' own time unit, so the fitted parameters are
not comparable between the two sources. The skill metrics are.
"""

from __future__ import annotations

import argparse
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Importing the Husum module also installs its pastas x pandas-3 shim and gives
# us fit_well / holdout_metrics, so the two sources are fitted by identical code.
from gwl_forecast.baselines import pastas_husum as bph
from forecastlib import PastasWrapper
from gwl_data import paths

from gwl_forecast import CONFIGS

GER_ROOT = paths.GER_ROOT
GER_DYNAMIC = GER_ROOT / "dynamic"
DEFAULT_LOG_BASE = paths.LOGS_ROOT / "pastas_ger"
OUT_DIR = Path("poster/results")

# Raw GEMS-GER column names (pre-rename; this script reads the CSVs directly).
COL_GWL = "GWL"
COL_PRECIP = "HYRAS_pr"        # weekly sum, mm
COL_EVAP_POT = "DWD_evapo_p"   # daily mean, mm/day
COL_EVAP_ACT = "DWD_evapo_r"   # daily mean, mm/day
DAYS_PER_STEP = 7              # W-MON


def load_well(csv_path: Path, evap_source: str = COL_EVAP_POT):
    """(obs, prec, evap) for one GER well, both stresses in m/day.

    Precipitation is divided by 7 (weekly sum -> daily mean) before the mm -> m
    conversion; evaporation is already a daily mean. See the module docstring
    for how that was established. Pastas wants positive evapotranspiration and
    DWD already reports it positive, so unlike the ERA5 path in
    baselines_pastas_husum there is no sign flip here.
    """
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    missing = [c for c in (COL_GWL, COL_PRECIP, evap_source) if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")

    obs = df[COL_GWL].dropna()
    prec = (df[COL_PRECIP] / DAYS_PER_STEP / 1000.0).dropna()
    evap = (df[evap_source] / 1000.0).dropna()
    if obs.empty or prec.empty or evap.empty:
        raise ValueError("empty series after dropna")
    return obs, prec, evap


def fit_one(args_tuple) -> dict:
    """Fit a single well. Returns a row dict; never raises."""
    csv_path, model_cfg, test_start, log_base, evap_source, bounds_cfg, refit = args_tuple
    ts_id = csv_path.stem
    log_dir = Path(log_base) / f"{ts_id}_{model_cfg.get('model_id', 'pastas_ger')}"
    row = {"ts_id": ts_id}
    t0 = time.time()

    if log_dir.exists() and not refit:
        row["status"] = "skipped (exists)"
        return row
    try:
        obs, prec, evap = load_well(csv_path, evap_source)
        wrapper = bph.fit_well(ts_id, obs, prec, evap, model_cfg,
                               pd.Timestamp(test_start), log_dir,
                               bounds_cfg=bounds_cfg)
        row.update(bph.holdout_metrics(wrapper, obs, pd.Timestamp(test_start)))
        row["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - one bad well must not sink 3200
        row["status"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc(limit=3)
    row["seconds"] = round(time.time() - t0, 2)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIGS / "pastas_ger.yaml",
                   help="Same schema as the Husum config, different values: "
                        "GEMS-GER is weekly and 32 years long, which changes "
                        "both the response function and the recharge model. "
                        "The yaml carries the measurements behind those "
                        "choices; read it before overriding them.")
    p.add_argument("--model-id", default="pastas_ger",
                   help="Names the model dirs and the output CSV.")
    p.add_argument("--evap-source", default=None,
                   choices=[COL_EVAP_POT, COL_EVAP_ACT],
                   help="Default: data.evap_source from the config.")
    p.add_argument("--test-start", default=None,
                   help="Default: data.test_start from the config.")
    p.add_argument("--log-base", type=Path, default=DEFAULT_LOG_BASE)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    p.add_argument("--limit", type=int, default=None,
                   help="Fit only the first N wells (smoke test).")
    p.add_argument("--refit", action="store_true",
                   help="Re-fit wells whose model directory already exists.")
    p.add_argument("--chunk", type=int, default=100,
                   help="Flush fit stats to disk every N completed wells.")
    args = p.parse_args()

    cfg = bph.load_config(args.config)
    model_cfg = {**cfg["model"], "model_id": args.model_id, "report": False}
    test_start = args.test_start or cfg["data"].get("test_start", "2018-01-01")
    evap_source = args.evap_source or cfg["data"].get("evap_source", COL_EVAP_POT)
    bounds_cfg = cfg.get("parameter_bounds")

    wells = sorted(GER_DYNAMIC.glob("MW_*.csv"))
    if args.limit:
        wells = wells[: args.limit]
    if not wells:
        p.error(f"no MW_*.csv under {GER_DYNAMIC}")

    args.log_base.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"pastas_fit_stats_{args.model_id}.csv"

    print(f"[pastas-ger] {len(wells)} wells, {args.workers} workers, "
          f"test_start={test_start}, evap={evap_source}, "
          f"model={model_cfg.get('recharge_class')}/{model_cfg.get('rfunc_class')}")
    print(f"[pastas-ger] models -> {args.log_base}/  stats -> {out_csv}")
    if not args.refit:
        have = sum(1 for w in wells
                   if (args.log_base / f"{w.stem}_{args.model_id}").exists())
        print(f"[pastas-ger] {have} already fitted, will be skipped (--refit to redo)")

    payload = [(w, model_cfg, test_start, args.log_base, evap_source,
                bounds_cfg, args.refit) for w in wells]

    rows, done, failed, t0 = [], 0, 0, time.time()
    header_written = out_csv.exists() and not args.refit
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fit_one, t): t[0].stem for t in payload}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            done += 1
            if not str(row.get("status", "")).startswith(("ok", "skipped")):
                failed += 1
                print(f"  FAIL {row['ts_id']}: {row['status']}")
            if len(rows) >= args.chunk:
                pd.DataFrame(rows).to_csv(out_csv, mode="a" if header_written else "w",
                                          header=not header_written, index=False)
                header_written = True
                rows = []
                rate = done / max(time.time() - t0, 1e-9)
                eta = (len(wells) - done) / rate / 60 if rate else float("nan")
                print(f"  {done}/{len(wells)} done, {failed} failed, "
                      f"{rate * 60:.0f}/min, ETA {eta:.0f} min")
    if rows:
        pd.DataFrame(rows).to_csv(out_csv, mode="a" if header_written else "w",
                                  header=not header_written, index=False)

    stats = pd.read_csv(out_csv)
    ok = stats[stats.status == "ok"] if "status" in stats else stats
    print(f"\n[pastas-ger] finished in {(time.time() - t0) / 60:.1f} min: "
          f"{len(ok)} fitted, {failed} failed, {done - len(ok) - failed} skipped")
    if "test_nse" in ok and len(ok):
        q = ok.test_nse.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3)
        print(f"[pastas-ger] holdout NSE quantiles: {q.to_dict()}")
        print(f"[pastas-ger] wells with NSE > 0: {(ok.test_nse > 0).mean() * 100:.1f}%")
    print(f"[pastas-ger] wrote {out_csv}")


if __name__ == "__main__":
    main()
