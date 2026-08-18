"""Figures for the civica threshold-exceedance benchmark.

    python -m thresholds.plots                      # all figures, light mode
    python -m thresholds.plots --dark --only bias

Reads ``logs/civica/benchmark_{matched,random}.parquet`` and writes PNGs to
``logs/civica/figures/``.

Colour follows the validated reference palette, categorical slots assigned in
fixed order and never cycled: an estimator keeps its colour across every figure
so the eye can track it, and the ordering is the colourblind-safety mechanism
rather than a cosmetic choice. Forms that put every pair of series side by side
(the calibration scatter) are drawn as small multiples with one series each
instead of overplotting, because the full palette only clears the all-pairs
gates for three slots.

Bias is drawn as position against a zero rule rather than encoded in colour --
sign is already carried by the axis, and colouring it too would double-encode
and steal the categorical channel from estimator identity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.use("Agg")

# Reference palette. Categorical slots in fixed order; dark is the same hues
# re-stepped for the dark surface, not an automatic flip.
THEME = {
    "light": dict(
        series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#4a3aa7", "#e34948"],
        surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e3e2de",
    ),
    "dark": dict(
        series=["#3987e5", "#d95926", "#199e70", "#c98500",
                "#d55181", "#008300", "#9085e9", "#e66767"],
        surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", grid="#383835",
    ),
}

# Fixed display order -> fixed colour slot. Adding an estimator appends; it
# never re-colours the existing ones.
ORDER = [
    "stub_empirical",
    "regional",
    "regional_seasonal",
    "regional_climate",
    "regional_variance",
    "regional_variance_climate",
    "regional_debiased",
    "regional_variance_static",
    "regional_static_climate",
    "ml_skewnorm",
    "ml_quantiles",
]
LABEL = {
    "stub_empirical": "stub only (naive)",
    "regional": "regional shape",
    "regional_seasonal": "+ seasonal moments",
    "regional_climate": "+ climate anomaly",
    "regional_variance": "+ interannual variance",
    "regional_variance_climate": "+ variance + climate",
    "regional_debiased": "+ fitted offset (control)",
    "regional_variance_static": "+ variance from statics (M1)",
    "regional_static_climate": "+ statics + climate",
    "ml_skewnorm": "learned (skew-normal)",
    "ml_quantiles": "learned (quantiles)",
}
STAT_LABEL = {
    "rate_over_stubmax": "rate above stub max",
    "rate_over_stubq90": "rate above stub q90",
    "rate_depth0.0": "rate at/above terrain",
    "rate_depth0.25": "rate within 0.25 m of terrain",
    "rate_depth0.5": "rate within 0.5 m of terrain",
    "rate_depth1.0": "rate within 1 m of terrain",
    "q50": "median (m)", "q80": "q80 (m)", "q90": "q90 (m)",
    "q95": "q95 (m)", "q98": "q98 (m)",
}


# Explicit slot per estimator, independent of list position or of how many
# series a given figure happens to draw. There are 9 estimators and 8 hues, so
# position-based assignment would wrap the 9th onto slot 1 and silently claim
# two estimators are the same. The six headline estimators own slots 0-5; the
# two intermediates take 6-7; `regional_debiased` is a control and is neutral
# grey by intent rather than by overflow.
SLOT = {
    "stub_empirical": 0,
    "regional": 1,
    "regional_variance": 2,
    "regional_variance_static": 3,
    "regional_variance_climate": 4,
    "regional_static_climate": 5,
    "ml_skewnorm": 6,
    "ml_quantiles": 7,
    "regional_seasonal": 6,
    "regional_climate": 7,
}


def colour(est, t):
    """Fixed hue per estimator: stable across figures, never cycled."""
    i = SLOT.get(est)
    return t["series"][i] if i is not None else t["ink2"]


def _style(ax, t, xgrid=False):
    """Recessive axes: grid behind the marks, only the two spines that carry
    meaning, ticks in secondary ink."""
    ax.set_facecolor(t["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(t["grid"])
    ax.tick_params(colors=t["ink2"], labelsize=9, length=3)
    ax.grid(axis="x" if xgrid else "y", color=t["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def _figure(t, **kw):
    fig, ax = plt.subplots(facecolor=t["surface"], **kw)
    return fig, ax


def group_scores(res):
    """Two-stage aggregation: mean within loc_id, then across groups.

    Wells sharing a loc_id are different filters in one borehole, so case-level
    aggregation would treat near-duplicates as independent evidence.
    """
    pg = (res.groupby(["estimator", "stat", "loc_id"])
             .agg(err=("err", "mean"), ae=("err", lambda e: e.abs().mean()))
             .reset_index())
    return (pg.groupby(["estimator", "stat"])
              .agg(bias=("err", "mean"), mae=("ae", "mean"),
                   se=("err", lambda e: e.std(ddof=1) / np.sqrt(len(e))),
                   n_groups=("loc_id", "nunique"))
              .reset_index())


# ---------------------------------------------------------------------------
# The headline progression. `regional_seasonal`, `regional_climate` and
# `regional_debiased` are diagnostics (controls and intermediate steps) and are
# omitted here; they remain in the parquet and the printed scoreboard.
BIAS_SERIES = ["stub_empirical", "regional", "regional_variance",
               "regional_variance_static", "regional_variance_climate",
               "regional_static_climate"]


def fig_bias(res, stats, out, t, title="Estimator bias by statistic", estimators=None):
    """Grouped horizontal bars against a zero rule.

    Bars, not dots, because the comparison is magnitude against a meaningful
    zero. Error bars are +/-1 SE across loc_id groups, which is the honest
    precision -- 61 groups, not 5000 cases.
    """
    board = group_scores(res)
    keep = set(estimators or BIAS_SERIES)
    ests = [e for e in ORDER if e in set(board.estimator) and e in keep]
    n = len(ests)
    if n > len(t["series"]):
        raise ValueError(f"{n} series exceeds the {len(t['series'])}-slot palette; "
                         "curate the list rather than cycling hues")
    fig, axes = plt.subplots(1, len(stats), figsize=(4.6 * len(stats), 0.42 * n + 2.2),
                             facecolor=t["surface"], squeeze=False)
    for j, stat in enumerate(stats):
        ax = axes[0][j]
        _style(ax, t, xgrid=True)
        sub = board[board.stat == stat].set_index("estimator").reindex(ests)
        y = np.arange(n)[::-1]
        ax.barh(y, sub["bias"], height=0.62,
                color=[colour(e, t) for e in ests], zorder=3)
        ax.errorbar(sub["bias"], y, xerr=sub["se"], fmt="none",
                    ecolor=t["ink2"], elinewidth=1.2, capsize=2.5, zorder=4)
        ax.axvline(0, color=t["ink"], lw=1.2, zorder=5)
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[e] for e in ests] if j == 0 else [], fontsize=9,
                           color=t["ink2"])
        if j:                       # labels only on the first panel; drop the
            ax.tick_params(axis="y", length=0)   # orphan ticks beside the rest
        truth = res[res.stat == stat].truth.mean()
        ax.set_title(f"{STAT_LABEL.get(stat, stat)}\ntruth = {truth:.3f}",
                     fontsize=10, color=t["ink"], pad=8)
        ax.set_xlabel("bias (pred - truth)", fontsize=9, color=t["ink2"])
    fig.suptitle(title, fontsize=12.5, color=t["ink"], y=0.99, ha="left", x=0.01)
    fig.text(0.01, 0.005, "negative = under-estimates; bars are +/-1 SE across loc_id groups",
             fontsize=8.5, color=t["ink2"])
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


# The middle estimators are near-duplicates of `regional` on this figure; seven
# overlapping lines hide the result rather than showing it, so the line chart
# carries only the four that separate.
LENGTH_SERIES = ["stub_empirical", "regional", "regional_variance",
                 "regional_static_climate"]


def fig_stub_length(res, stat, out, t, estimators=None):
    """Error against record length -- the 'how much data do I need' figure."""
    board = (res[res.stat == stat]
             .groupby(["estimator", "stub_months", "loc_id"])
             .agg(err=("err", "mean"), ae=("err", lambda e: e.abs().mean()))
             .reset_index()
             .groupby(["estimator", "stub_months"])
             .agg(bias=("err", "mean"), mae=("ae", "mean")).reset_index())
    keep = set(estimators or LENGTH_SERIES)
    ests = [e for e in ORDER if e in set(board.estimator) and e in keep]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor=t["surface"])
    for ax, metric, lab in zip(axes, ["bias", "mae"], ["bias (pred - truth)", "mean absolute error"]):
        _style(ax, t)
        for e in ests:
            s = board[board.estimator == e].sort_values("stub_months")
            ax.plot(s.stub_months, s[metric], lw=2, marker="o", ms=7,
                    color=colour(e, t), label=LABEL[e], zorder=3)
        if metric == "bias":
            ax.axhline(0, color=t["ink"], lw=1.2, zorder=2)
        ax.set_xlabel("months of data available", fontsize=9.5, color=t["ink2"])
        ax.set_ylabel(lab, fontsize=9.5, color=t["ink2"])
        ax.set_xticks(sorted(board.stub_months.unique()))
    # Legend below the plots, never over the marks.
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4,
                     loc="lower center", bbox_to_anchor=(0.5, -0.01))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.suptitle(f"{STAT_LABEL.get(stat, stat)} vs record length",
                 fontsize=12.5, color=t["ink"], ha="left", x=0.01, y=0.99)
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


def fig_calibration(res, stat, estimators, out, t):
    """Predicted vs true, one small multiple per estimator.

    Small multiples rather than one overplotted scatter: a scatter puts every
    series pair side by side, and the palette only clears the all-pairs
    colourblind gates for three slots. One series per panel sidesteps that
    entirely and is easier to read besides.
    """
    ests = [e for e in ORDER if e in estimators and e in set(res.estimator)]
    fig, axes = plt.subplots(1, len(ests), figsize=(3.3 * len(ests), 3.6),
                             facecolor=t["surface"], sharex=True, sharey=True,
                             squeeze=False)
    sub_all = res[res.stat == stat]
    lim = (0, max(sub_all.truth.max(), sub_all.pred.max()) * 1.05)
    for ax, e in zip(axes[0], ests):
        _style(ax, t)
        s = sub_all[sub_all.estimator == e]
        ax.plot(lim, lim, color=t["ink2"], lw=1.2, ls="--", zorder=2)
        ax.scatter(s.truth, s.pred, s=14, alpha=0.35, color=colour(e, t),
                   edgecolors="none", zorder=3)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_title(LABEL[e], fontsize=9.5, color=t["ink"])
        ax.set_xlabel("true rate", fontsize=9, color=t["ink2"])
    axes[0][0].set_ylabel("predicted rate", fontsize=9, color=t["ink2"])
    fig.suptitle(f"Calibration: {STAT_LABEL.get(stat, stat)}",
                 fontsize=12.5, color=t["ink"], ha="left", x=0.01, y=0.99)
    fig.text(0.01, 0.015, "points below the dashed 1:1 line are under-estimates",
             fontsize=8.5, color=t["ink2"])
    fig.tight_layout(rect=[0, 0.09, 1, 0.92])
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


def fig_variance_budget(fracs, out, t):
    """Where a well's variance lives, and what a stub of each length can see.

    The point of the figure: the interannual slice is invisible to any stub
    confined to one year, which is why short records under-scale the
    distribution and under-predict the tail.
    """
    frac_seasonal, frac_interannual, frac_residual = fracs
    fig, ax = _figure(t, figsize=(7.6, 2.5))
    _style(ax, t, xgrid=True)
    parts = [("seasonal", frac_seasonal, t["series"][2]),
             ("interannual", frac_interannual, t["series"][1]),
             ("within-year residual", frac_residual, t["series"][0])]
    left = 0.0
    for name, val, col in parts:
        ax.barh([0], [val], left=left, height=0.5, color=col, zorder=3,
                edgecolor=t["surface"], linewidth=2)
        ax.text(left + val / 2, 0, f"{name}\n{val:.0%}", ha="center", va="center",
                fontsize=9.5, color="#ffffff" if name != "seasonal" else "#ffffff",
                zorder=4)
        left += val
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of within-well variance", fontsize=9.5, color=t["ink2"])
    ax.set_title("A stub inside one year observes no interannual variance at all",
                 fontsize=11, color=t["ink"], loc="left", pad=10)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


def fig_wells(estimates, curves, out, t):
    """Per-well exceedance curves against depth below terrain.

    Depth increases to the LEFT so that moving right means approaching the
    surface -- the direction of concern -- and the terrain line sits at the
    right edge where the eye ends up. Each panel is one well with three
    series, so the palette's adjacent-pair gates apply rather than all-pairs.
    """
    ests = [e for e in ORDER if e in set(curves.estimator)]
    wells = list(dict.fromkeys(estimates.ts_id))
    ncol = 3
    nrow = int(np.ceil(len(wells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.1 * nrow),
                             facecolor=t["surface"], squeeze=False, sharey=True)
    for ax, ts in zip(axes.ravel(), wells):
        _style(ax, t)
        row = estimates[estimates.ts_id == ts].iloc[0]
        for e in ests:
            c = curves[(curves.ts_id == ts) & (curves.estimator == e)].sort_values("depth_m")
            ax.plot(c.depth_m, 100 * c.rate, lw=2, color=colour(e, t), label=LABEL[e], zorder=3)
        obs_depth = row.terrainlevel - row.observed_max
        ax.axvline(obs_depth, color=t["ink2"], lw=1.2, ls=":", zorder=2)
        # Anchor the label to the axis bottom, where no curve runs: at the top
        # it crossed the naive series in the shallower panels.
        ax.annotate("observed max", (obs_depth, 0), fontsize=7.5, color=t["ink2"],
                    rotation=90, va="bottom", ha="right", xytext=(-3, 4),
                    textcoords="offset points")
        ax.invert_xaxis()                      # surface (0 m) on the right
        ax.axvline(0, color=t["ink"], lw=1.4, zorder=5)
        name = str(row.loc_name).split(" - ")[-1]
        ax.set_title(f"DK_{ts}  {name}", fontsize=9.5, color=t["ink"])
        ax.set_xlabel("depth below terrain (m)", fontsize=8.5, color=t["ink2"])
    for ax in axes[:, 0]:
        ax.set_ylabel("% of time above this level", fontsize=8.5, color=t["ink2"])
    for ax in axes.ravel()[len(wells):]:
        ax.set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, ncol=3,
                     loc="lower center", bbox_to_anchor=(0.5, -0.005))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.suptitle("How often the water table sits above a given depth",
                 fontsize=12.5, color=t["ink"], ha="left", x=0.01, y=0.995)
    fig.text(0.01, 0.055, "solid rule at 0 m = terrain surface; dotted = highest level so far observed",
             fontsize=8.5, color=t["ink2"])
    fig.tight_layout(rect=[0, 0.085, 1, 0.95])
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


def fig_expected_vs_actual(curves, out, t):
    """Predicted distributions against the one the well actually has.

    The scoreboard gives one error number per estimator; this shows *where* the
    error is. Truth is drawn in ink rather than taking a categorical slot --
    it is not one series among peers, it is the thing the others are trying to
    match, and giving it a hue would invite reading it as another method.
    """
    ests = [e for e in ORDER if e in set(curves.estimator)]
    wells = list(dict.fromkeys(curves.ts_id))
    ncol = 3
    nrow = int(np.ceil(len(wells) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.2 * nrow),
                             facecolor=t["surface"], squeeze=False, sharey=True)
    for ax, ts in zip(axes.ravel(), wells):
        _style(ax, t)
        sub = curves[curves.ts_id == ts]
        act = sub.drop_duplicates("depth_m").sort_values("depth_m")
        ax.plot(act.depth_m, 100 * act.actual, lw=3, color=t["ink"],
                label="actual (full record)", zorder=6, alpha=0.85)
        for e in ests:
            c = sub[sub.estimator == e].sort_values("depth_m")
            ax.plot(c.depth_m, 100 * c.rate, lw=2, color=colour(e, t),
                    label=LABEL[e], zorder=4)
        ax.invert_xaxis()
        ax.axvline(0, color=t["ink"], lw=1.4, zorder=5)
        row = sub.iloc[0]
        tag = "HOLDOUT " if bool(row.is_holdout) else ""
        ax.set_title(f"{tag}DK_{ts}  {str(row.loc_name)[:22]}\n"
                     f"{row.stub_months:.0f}-month stub vs {row.obs_span_years:.1f} y record",
                     fontsize=9, color=t["ink"])
        ax.set_xlabel("depth below terrain (m)", fontsize=8.5, color=t["ink2"])
    for ax in axes[:, 0]:
        ax.set_ylabel("% of time above this level", fontsize=8.5, color=t["ink2"])
    for ax in axes.ravel()[len(wells):]:
        ax.set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, frameon=False, fontsize=9, ncol=4,
                     loc="lower center", bbox_to_anchor=(0.5, -0.005))
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    fig.suptitle("Expected vs actual distribution, from a short stub",
                 fontsize=12.5, color=t["ink"], ha="left", x=0.01, y=0.995)
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out, dpi=160, facecolor=t["surface"])
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-dir", type=Path, default=Path("logs/civica"))
    p.add_argument("--dark", action="store_true")
    p.add_argument("--only", default=None, help="bias|length|calib|variance")
    args = p.parse_args(argv)

    t = THEME["dark" if args.dark else "light"]
    suffix = "_dark" if args.dark else ""
    figs = args.log_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    written = []

    matched_p = args.log_dir / "benchmark_matched.parquet"
    random_p = args.log_dir / "benchmark_random.parquet"

    if matched_p.exists() and args.only in (None, "bias"):
        m = pd.read_parquet(matched_p)
        written.append(fig_bias(
            m, ["rate_over_stubmax", "rate_depth1.0", "q98"],
            figs / f"bias_matched{suffix}.png", t,
            title="Matched case (7-month November stub): estimator bias"))
    if matched_p.exists() and args.only in (None, "calib"):
        m = pd.read_parquet(matched_p)
        written.append(fig_calibration(
            m, "rate_over_stubmax",
            {"stub_empirical", "regional", "regional_static_climate"},
            figs / f"calibration_matched{suffix}.png", t))
    if random_p.exists() and args.only in (None, "length"):
        r = pd.read_parquet(random_p)
        written.append(fig_stub_length(r, "rate_over_stubmax",
                                       figs / f"stub_length{suffix}.png", t))
    est_p, cur_p = args.log_dir / "odense_estimates.parquet", args.log_dir / "odense_curves.parquet"
    if est_p.exists() and cur_p.exists() and args.only in (None, "wells"):
        written.append(fig_wells(pd.read_parquet(est_p), pd.read_parquet(cur_p),
                                 figs / f"odense_wells{suffix}.png", t))
    val_p = args.log_dir / "validation_curves.parquet"
    if val_p.exists() and args.only in (None, "validate"):
        written.append(fig_expected_vs_actual(pd.read_parquet(val_p),
                                              figs / f"expected_vs_actual{suffix}.png", t))
    if args.only in (None, "variance"):
        from thresholds.benchmark import variance_components
        from thresholds.inventory import load_config, load_series
        cfg = load_config(Path("configs/civica/thresholds.yaml"))
        inv = pd.read_parquet(args.log_dir / "inventory.parquet")
        don = set(inv[inv.is_donor].index)
        S = {k: v for k, v in load_series(cfg).items() if k in don}
        written.append(fig_variance_budget(variance_components(S, list(S)),
                                           figs / f"variance_budget{suffix}.png", t))

    for w in written:
        print(f"wrote {w}")
    return written


if __name__ == "__main__":
    main()
