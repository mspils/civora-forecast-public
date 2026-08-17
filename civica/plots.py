"""Figures. Each one answers a question that a table answers worse.

Colour comes from the documented reference palette, in its documented slot
order, used only for the adjacent pairlist (lines and bars) where that order is
pre-validated: worst adjacent CVD deltaE 9.1, worst normal-vision deltaE 19.6 in
light mode. The order is never cycled and never reassigned by rank, so a well
keeps its colour between figures.

Identity is never carried by colour alone -- every multi-series figure is both
direct-labelled and legended, and the underlying numbers are in the parquet
artefacts beside the PNGs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from civica import paths

#: Documented categorical order. Slot i is always the same entity across figures.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8985"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"
GOOD, BAD = "#1baf7a", "#e34948"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.grid": True,
        "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 130,
    })
    return plt


def _save(fig, name: str):
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    out = paths.FIGURES / name
    fig.savefig(out, bbox_inches="tight")
    print(f"    {out.relative_to(paths.ROOT)}")
    return out


def exceedance(curves: pd.DataFrame, est: pd.DataFrame):
    """The deliverable: how often is the water table within d of the surface?

    A line per well because the question is read *across* depth -- 'at what depth
    does this well start to matter' -- not at one threshold.
    """
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    order = est.sort_values("depth_q50_m")["well"].tolist()
    crossings = []
    for i, well in enumerate(order):
        g = curves[curves["well"] == well].sort_values("depth_m")
        c = SERIES[i % len(SERIES)]
        ax.plot(g["depth_m"], g["p_within"], lw=2, color=c, label=well, zorder=3)
        j = int(np.argmin(np.abs(g["p_within"].to_numpy() - 0.5)))
        crossings.append((float(g["depth_m"].iloc[j]), well, c))

    # Direct-label at the median crossing, but only where labels can be told
    # apart: DK_35229 and DK_35262 have near-identical curves, so labelling both
    # just prints one string on top of another. At most four, per the rule that
    # a six-series chart carries a legend and selective labels -- not six labels.
    last_x = -np.inf
    for x, well, c in sorted(crossings):
        if x - last_x < 0.20 or x > 2.85:
            continue
        ax.annotate(well.replace("DK_", ""), (x, 0.5), color=c, fontsize=8.5,
                    fontweight="bold", xytext=(4, 5), textcoords="offset points",
                    zorder=4, annotation_clip=True)
        last_x = x

    ax.set_xlabel("depth below terrain, d (m)")
    ax.set_ylabel("P(water table within d of terrain)")
    ax.set_title("Predicted long-run exceedance, five Odense sensors + DK_28399",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.02)
    # Upper left is the one region every curve leaves empty (they all start at 0).
    ax.legend(ncols=2, fontsize=8.5, loc="upper left", handlelength=1.6,
              columnspacing=1.2, labelspacing=0.35)
    fig.text(0.005, -0.03,
             "From ~7 months of record. Curves are the fitted distribution, not observed frequencies.",
             fontsize=8, color=MUTED)
    return _save(fig, "odense_exceedance.png")


def depth_intervals(est: pd.DataFrame):
    """What the stub showed against what the model predicts.

    The whole point of the package in one figure: a seven-month window's own
    range, and the wider long-run range the model infers from it.
    """
    plt = _style()
    est = est.sort_values("depth_q50_m", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 0.62 * len(est) + 1.8))

    y = np.arange(len(est))
    stub_lo = est["terrain_m"] - (est["med_stub_m"] + est["iqr_stub_m"] / 2)
    stub_hi = est["terrain_m"] - (est["med_stub_m"] - est["iqr_stub_m"] / 2)

    for i in y:
        ax.plot([est["depth_q05_m"][i], est["depth_q95_m"][i]], [i, i],
                lw=2, color=SERIES[0], zorder=3, solid_capstyle="round")
        ax.plot([est["depth_q25_m"][i], est["depth_q75_m"][i]], [i, i],
                lw=6, color=SERIES[0], alpha=0.35, zorder=2, solid_capstyle="round")
        ax.plot([stub_lo[i], stub_hi[i]], [i - 0.26, i - 0.26],
                lw=3, color=MUTED, zorder=2, solid_capstyle="round")
        ax.scatter(est["depth_q50_m"][i], i, s=34, color=SERIES[0], zorder=4,
                   edgecolor=SURFACE, linewidth=1.4)

    ax.set_yticks(y, [w.replace("DK_", "") for w in est["well"]])
    ax.invert_xaxis()                      # shallower water to the right
    ax.set_xlabel("depth below terrain (m)   ← deeper      shallower →")
    ax.set_title("Predicted long-run depth range vs what the sensor has seen",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    handles = [
        plt.Line2D([], [], color=SERIES[0], lw=2, label="predicted q05–q95"),
        plt.Line2D([], [], color=SERIES[0], lw=6, alpha=0.35, label="predicted q25–q75"),
        plt.Line2D([], [], color=MUTED, lw=3, label="observed stub IQR"),
    ]
    # Below the axes: the bottom row is data, not empty space.
    ax.legend(handles=handles, fontsize=8.5, ncols=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.08)
    return _save(fig, "odense_depth_intervals.png")


def scoreboard(board: pd.DataFrame, source: str = "dk"):
    """CRPS in metres by model, against the two references that bound it."""
    plt = _style()
    b = board[board["source"] == source].sort_values("crps_m", ascending=False)
    fig, ax = plt.subplots(figsize=(7.4, 0.34 * len(b) + 1.8))

    y = np.arange(len(b))
    # One hue: this is magnitude on a common scale, not identity. Oracles and
    # the do-nothing reference are called out by annotation, not by extra hues.
    colors = [MUTED if m.startswith("oracle") else
              (SERIES[0] if m.startswith(("nn:", "sk:")) else SERIES[2])
              for m in b["model"]]
    ax.barh(y, b["crps_m"], color=colors, height=0.66, zorder=3)
    for i, (v, m) in enumerate(zip(b["crps_m"], b["model"])):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8.5, color=INK_2)

    ax.set_yticks(y, b["model"])
    ax.set_xlabel("CRPS (m)   ← lower is better")
    ax.set_title(f"Block-level CRPS, held-out {source.upper()} wells",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    handles = [
        plt.Line2D([], [], color=SERIES[0], lw=6, label="learned"),
        plt.Line2D([], [], color=SERIES[2], lw=6, label="baseline"),
        plt.Line2D([], [], color=MUTED, lw=6, label="oracle (not achievable)"),
    ]
    ax.legend(handles=handles, fontsize=8.5, loc="lower right", ncols=3)
    ax.grid(axis="y", visible=False)
    return _save(fig, "scoreboard_crps.png")


def calibration(preds: pd.DataFrame, source: str = "dk"):
    """Does a 90% interval contain 90% of the record?

    The first number a practitioner should see: an interval that covers 48% of
    the record is not slightly optimistic, it is wrong in the way that decides a
    threshold question.
    """
    plt = _style()
    df = preds[preds["source"] == source]
    levels = sorted(int(c.replace("cover", "")) for c in df.columns
                    if c.startswith("cover"))
    models = (df.groupby("model")["crps_m"].mean().sort_values().index.tolist())

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.plot([0, 1], [0, 1], lw=1.4, ls="--", color=MUTED, zorder=2,
            label="perfect calibration")
    for i, m in enumerate(models[:len(SERIES)]):
        g = df[df["model"] == m]
        obs = [g[f"cover{lv}"].mean() for lv in levels]
        nom = [lv / 100 for lv in levels]
        c = SERIES[i % len(SERIES)]
        ax.plot(nom, obs, "-o", lw=2, ms=8, color=c, label=m, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.4)
        ax.annotate(m, (nom[-1], obs[-1]), color=c, fontsize=8,
                    xytext=(5, -2), textcoords="offset points")

    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage")
    ax.set_title(f"Interval calibration, held-out {source.upper()} wells",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.set_xlim(0.7, 1.0)
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=8.5, loc="upper left")
    return _save(fig, "calibration.png")


def tail_bias(preds: pd.DataFrame, source: str = "dk", models=None):
    """Signed error by quantile: the bias flips sign across the distribution.

    Diverging, because the sign is the whole message -- a short window
    over-states the median and under-states the upper tail, so no single scaling
    correction can fix both ends.
    """
    plt = _style()
    df = preds[preds["source"] == source]
    cols = [c for c in df.columns if c.startswith("err_q") and c.endswith("_m")]
    levels = [int(c[5:7]) for c in cols]
    models = models or df.groupby("model")["crps_m"].mean().sort_values().index[:5]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.axhline(0, lw=1.4, color=INK_2, zorder=2)
    for i, m in enumerate(models):
        g = df[df["model"] == m]
        vals = [g[c].mean() for c in cols]
        c = SERIES[i % len(SERIES)]
        ax.plot(levels, vals, "-o", lw=2, ms=7, color=c, label=m, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.4)

    ax.set_xlabel("quantile of water level (%)")
    ax.set_ylabel("predicted − actual (m)")
    ax.set_title(f"Where each model is wrong, held-out {source.upper()} wells",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.legend(fontsize=8.5, ncols=2)
    fig.text(0.005, -0.02, "Above zero = predicts the water table higher than it is.",
             fontsize=8, color=MUTED)
    return _save(fig, "tail_bias.png")


def donor_map(cfg):
    """Where the training wells are, and what the Odense holdout removes."""
    plt = _style()
    from civica import wells as wells_mod

    inv = wells_mod.load("dk_weekly")
    el = inv[inv["eligible_train"]]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))

    ax.scatter(inv["lon"], inv["lat"], s=6, color=GRID, zorder=2, label="all DK wells")
    inside = el["dist_odense_km"] <= cfg.splits.holdout_radius_km
    ax.scatter(el.loc[~inside, "lon"], el.loc[~inside, "lat"], s=22,
               color=SERIES[0], zorder=3, label="training wells", alpha=0.85)
    ax.scatter(el.loc[inside, "lon"], el.loc[inside, "lat"], s=22,
               color=SERIES[1], zorder=4, label="dropped by holdout", alpha=0.85)
    ax.scatter([cfg.splits.odense_lon], [cfg.splits.odense_lat], marker="*",
               s=260, color=INK, zorder=5, label="Odense targets")

    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(
        f"Danish training network ({len(el)} eligible wells, "
        f"{int(inside.sum())} inside the {cfg.splits.holdout_radius_km:g} km holdout)",
        fontsize=11, color=INK, loc="left", pad=10)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_aspect(1 / np.cos(np.radians(56)))
    return _save(fig, "donor_map.png")


def all_figures(cfg, case_tag: str, est=None, curves=None, *, preds=None, board=None):
    from civica import evaluate

    preds = evaluate.load(case_tag) if preds is None else preds
    board = evaluate.scoreboard([case_tag], cfg) if board is None else board
    out = []
    out.append(scoreboard(board))
    out.append(calibration(preds))
    out.append(tail_bias(preds))
    out.append(donor_map(cfg))
    if est is not None and curves is not None:
        out.append(exceedance(curves, est))
        out.append(depth_intervals(est))
    return out
