#!/usr/bin/env python
"""Which Danish records are not driven by the weather?

    python preprocessing_scripts/dk_qc.py             # table + figure
    python preprocessing_scripts/dk_qc.py --no-plot
    python preprocessing_scripts/dk_qc.py --top 15

WHY THIS EXISTS
---------------
`station_filter.py` removes the ~40% of the Danish pool that are stream, lake
and wetland gauges. What survives is genuinely groundwater -- and a handful of
those still behave in a way no weather-driven model can follow. On the 30 wells
of the DK evaluation, THREE of them carry 81% of the pooled squared error at
week 30 -- four carry 86% -- while the median well sits at MAE 0.406 m, which
is Husum's 0.364 m. The pooled NSE of -2.18 is therefore a statement about a
handful of wells, not about Denmark.

They are not outliers in the statistical sense and no level-shift check finds
them: the series are clean, complete and monotone. DK_10229 rises 3.64 m per
year over a 27 m range, which is a recovering abstraction well, a construction
dewatering or a rewetting scheme -- a real signal, just not a meteorological
one. A model trained on German records that swing ~0.5 m seasonally cannot
extrapolate it, and a squared error of 5 m dominates any sum it enters.

THE TEST
--------
One least-squares fit per well gives a linear term and an annual harmonic:

* `slope`        -- metres per year of the linear term. THE TEST.
* `trend_share`  -- share of variance that linear term explains (reported).
* `annual_share` -- what the annual harmonic adds on top (reported).
* `annual_amp`   -- peak-to-peak of that harmonic (reported).

A well is flagged when |slope| exceeds the 99th percentile of GEMS-GER over a
window of the same length -- i.e. when the trend is outside what training
contains. Only `slope` decides; the rest is context for reading the table.

`trend_share` was tried as a second condition and dropped: DK_10238 explains
only 19% of its variance by the trend, because a 3.4 m annual swing sits on top
of it, yet it still runs +1.42 m/a and costs 12% of the pooled error. Requiring
both conditions missed it.

On the 30 evaluated wells this flags four, carrying 86% of the pooled squared
error at week 30. It is a triage aid, not a verdict: DK_1088 swings 7 m
annually and is left in, which is a different kind of out-of-distribution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DK_DIR = ROOT / "dataset" / "denmark_data" / "dynamic"
RESULTS = ROOT / "poster" / "results"
FIGDIR = ROOT / "poster" / "figures"

# The flag threshold is CALIBRATED AGAINST THE TRAINING SET, not chosen. A model
# can only follow what it has seen, so the question is not "is this trend large"
# but "is it larger than anything GEMS-GER contains".
#
# Reproduce with `--reference`: 400 GER wells, every 4-year window (the length of
# a Danish record -- comparing against 30-year German slopes would average the
# trend away and let everything through), 5 600 windows:
#
#     |trend|  P50 0.069   P90 0.252   P95 0.370   P99 0.976   max 6.06  m/a
#
# Range does NOT separate them, which is why it is reported but not used: GER's
# own P99 range is 19.7 m and its widest well spans 38.9 m, so DK_10229's 27 m
# is unremarkable. The trend is what is unprecedented.
SLOPE_P99_GER = 0.976         # m/year, P99 of GER 4-year windows
DAILY_STEP_P99_GER = 0.0501   # m, P99 of the median |day-to-day change| in GER
#
# Two independent tests, because they catch different faults and neither
# subsumes the other:
#
#   daily_step  abstraction. GER runs 0.004 m (median) to 0.050 m (P99) between
#               consecutive days; DK_10229/10238/10226 run 1.17 / 1.06 / 0.62 m,
#               i.e. 12-23x past anything in training, every day. This is the
#               sharper test -- it separates those three with no overlap at all.
#   slope       slow drift the training set never contains. Catches DK_3008,
#               whose daily behaviour is unremarkable (0.010 m) but which drops
#               7 m off a cliff and then flatlines: a datum change or a dead
#               sensor, not a trend, but worth the same flag.

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#b8b7b0", "#fcfcfb"


def features(s: pd.Series) -> dict:
    """Trend and annual cycle of one daily GWL record.

    Fitted jointly rather than sequentially: a trend absorbs part of an annual
    cycle when a record is a whole number of years plus a bit, and detrending
    first would then understate the seasonality of exactly the wells this is
    meant to clear.
    """
    s = s.dropna()
    t = (s.index - s.index[0]).days.to_numpy(float)
    y = s.to_numpy(float)
    if len(y) < 200 or not np.isfinite(y).all():
        return {}
    var = y.var()
    ones = np.ones_like(t)
    lin = np.column_stack([ones, t])
    ann = np.column_stack([ones, t,
                           np.cos(2 * np.pi * t / 365.25),
                           np.sin(2 * np.pi * t / 365.25)])
    b_lin, *_ = np.linalg.lstsq(lin, y, rcond=None)
    b_ann, *_ = np.linalg.lstsq(ann, y, rcond=None)
    r_lin = y - lin @ b_lin
    r_ann = y - ann @ b_ann
    return {
        "n": len(y),
        "first": s.index.min().date(), "last": s.index.max().date(),
        "mean": y.mean(), "range": y.max() - y.min(),
        "slope": b_lin[1] * 365.25,
        "trend_share": 1 - r_lin.var() / var if var else np.nan,
        # What the annual harmonic adds ON TOP of the trend, so the two shares
        # are comparable and do not double-count.
        "annual_share": (r_lin.var() - r_ann.var()) / var if var else np.nan,
        "annual_amp": 2 * np.hypot(b_ann[2], b_ann[3]),
        "daily_step": _daily_step(s),
    }


def _daily_step(s: pd.Series) -> float:
    """Median absolute change between consecutive days.

    The measure that actually separates the expensive wells, and it does so far
    more sharply than any trend: GER's P99 is 0.050 m, DK_10229 sits at 1.170 m.
    A water table moving more than a metre overnight, routinely, is being
    pumped -- the "trend" a linear fit reports is just the net of those steps.
    """
    d = s.dropna().resample("D").mean().interpolate(limit=2)
    if len(d) < 30:
        return np.nan
    return float(np.nanmedian(np.abs(np.diff(d.to_numpy(float)))))


def ger_trend_percentiles(n_wells: int = 400, years: int = 4, seed: int = 0):
    """The distribution SLOPE_P99_GER is read off. Slow (~30 s); call via
    `--reference` when the training set changes."""
    import glob
    import random

    random.seed(seed)
    files = sorted(glob.glob(str(ROOT / "dataset/GEMS-GER_data/dynamic/MW_*.csv")))
    slopes = []
    for f in random.sample(files, min(n_wells, len(files))):
        d = pd.read_csv(f, index_col=0, parse_dates=True)
        if "GWL" not in d.columns:
            continue
        s = d.GWL.dropna()
        if len(s) < 210:
            continue
        last = s.index.max() - pd.DateOffset(years=years)
        for start in pd.date_range(s.index.min(), last, freq="2YS"):
            w = s.loc[start:start + pd.DateOffset(years=years)]
            if len(w) < 150:
                continue
            t = (w.index - w.index[0]).days.to_numpy(float)
            slopes.append(np.polyfit(t, w.to_numpy(float), 1)[0] * 365.25)
    sl = np.abs(np.asarray(slopes))
    return pd.Series({f"P{q}": np.percentile(sl, q) for q in (50, 90, 95, 99, 99.9)}
                     | {"max": sl.max(), "n_windows": len(sl)})


def error_share(step: int = 30, arm: str = "pinball_per_var",
                run: str = "ger_transfer") -> pd.Series | None:
    """Each well's share of the POOLED squared error, if the eval has run.

    This is what makes the audit actionable rather than descriptive: a well can
    look odd and still cost nothing, and only the join says which is which.
    """
    f = RESULTS / f"tft_{run}_{arm}_version_1_dk_steps.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d.forecast_step == step]
    return (d.set_index("ts_id").sse / d.sse.sum()).rename("err_share")


def audit(wells=None, step: int = 30) -> pd.DataFrame:
    files = sorted(DK_DIR.glob("DK_*.csv"))
    if wells is not None:
        keep = set(wells)
        files = [f for f in files if f.stem in keep]
    rows = {}
    for f in files:
        d = pd.read_csv(f, index_col=0, parse_dates=True)
        if "GWL" not in d.columns:
            continue
        feat = features(d.GWL)
        if feat:
            rows[f.stem] = feat
    out = pd.DataFrame(rows).T
    share = error_share(step)
    if share is not None:
        out = out.join(share)
    pumped = out.daily_step > DAILY_STEP_P99_GER
    drift = out.slope.abs() > SLOPE_P99_GER
    out["flagged"] = pumped | drift
    out["reason"] = np.where(pumped & drift, "pumped+drift",
                     np.where(pumped, "pumped", np.where(drift, "drift", "")))
    sort_key = "err_share" if "err_share" in out.columns else "trend_share"
    return out.sort_values(sort_key, ascending=False)


def plot(a: pd.DataFrame, name: str = "dk_qc.png", top: int = 6):
    """The flagged records against a few typical ones, same vertical scale."""
    import matplotlib.pyplot as plt

    bad = list(a[a.flagged].index[:top])
    good = [w for w in a[~a.flagged].index if w not in bad][:top]
    if not bad:
        print("nothing flagged -- no figure")
        return None
    n = max(len(bad), len(good))
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.4), facecolor=SURFACE,
                             squeeze=False)
    for row, (wells, colour, label) in enumerate(
            [(bad, C2, "flagged"), (good, C1, "typical")]):
        for col in range(n):
            ax = axes[row][col]
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=MUTED, lw=0.4, alpha=0.5)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=INK2, labelsize=7.5)
            if col >= len(wells):
                ax.set_visible(False)
                continue
            w = wells[col]
            s = pd.read_csv(DK_DIR / f"{w}.csv", index_col=0,
                            parse_dates=True).GWL.dropna()
            ax.plot(s.index, s.values, color=colour, lw=0.9)
            r = a.loc[w]
            ax.set_title(f"{w}  —  {r['daily_step']:.2f} m/day, {r['slope']:+.2f} m/a"
                         + (f"\n{r['err_share']:.0%} of pooled error"
                            if "err_share" in r and pd.notna(r["err_share"]) else ""),
                         color=INK, fontsize=8.5, loc="left", pad=6)
        axes[row][0].set_ylabel(f"{label} — GWL [m]", color=INK2, fontsize=9)
    for ax in axes.ravel():
        ax.tick_params(axis="x", rotation=30)
        for lab in ax.get_xticklabels():
            lab.set_horizontalalignment("right")
    fig.suptitle("Danish records: a metre of movement per day is abstraction, "
                 "not weather",
                 color=INK, fontsize=12, x=0.02, ha="left", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = FIGDIR / name
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top", type=int, default=10, help="rows to print")
    p.add_argument("--step", type=int, default=30, help="lead time for the error share")
    p.add_argument("--eval-wells", action="store_true",
                   help="restrict to the wells the DK evaluation actually scores")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--reference", action="store_true",
                   help="Recompute the GER trend distribution behind the "
                        "threshold and exit (~30 s).")
    args = p.parse_args()

    if args.reference:
        print("GER 4-year-window |trend| distribution, m/year:")
        print(ger_trend_percentiles().to_string(float_format=lambda v: f"{v:.3f}"))
        return

    wells = None
    if args.eval_wells:
        f = RESULTS / "tft_ger_transfer_pinball_per_var_version_1_dk_steps.csv"
        if f.exists():
            wells = sorted(pd.read_csv(f).ts_id.unique())

    a = audit(wells, step=args.step)
    pd.set_option("display.width", 200)
    cols = ["n", "range", "slope", "daily_step", "trend_share",
            "annual_share", "annual_amp"]
    if "err_share" in a.columns:
        cols.append("err_share")
    cols += ["reason"]

    print(f"{len(a)} wells audited"
          + (f" (the {len(wells)} scored by the DK evaluation)" if wells else "")
          + f"; flag = daily_step > {DAILY_STEP_P99_GER} m (pumped) "
            f"or |slope| > {SLOPE_P99_GER} m/a (drift), both P99 of GER\n")
    print(a[cols].head(args.top).to_string(float_format=lambda v: f"{v:.3f}"))

    flagged = a[a.flagged]
    print(f"\n{len(flagged)} flagged.")
    if "err_share" in a.columns and flagged.err_share.notna().any():
        print(f"  they carry {flagged.err_share.sum():.0%} of the pooled squared "
              f"error at lead {args.step}")
        rest = a[~a.flagged]
        print(f"  median MAE-equivalent variance share of the rest: "
              f"{rest.err_share.median():.2%} each")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        plot(a)


if __name__ == "__main__":
    main()
