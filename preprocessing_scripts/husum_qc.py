#!/usr/bin/env python
"""Evidence for the Husum cleaning decisions in husum_harmonize.py.

``husum_harmonize`` carries the DECISIONS (``DROPS`` / ``LEVEL_SHIFTS`` /
``TRUNCATE`` / ``MASK``) but not the measurements behind them. This module
carries the measurements, so every number in poster/PLAN.md Phase 3f can be
re-derived rather than taken on trust:

    python preprocessing_scripts/husum_qc.py            # table + both figures
    python preprocessing_scripts/husum_qc.py --no-plot

The three tests, in the order they have to be applied:

1. :func:`seam_offset` -- level difference across the 2024-06-18 logger
   changeover.
2. :func:`seasonal_reference` -- the NULL MODEL for that difference. The naive
   seam comparison puts Jan-Apr against Jun-Sep, i.e. winter against summer, so
   an apparent -0.4 m step can be ordinary recession. Only offsets outside the
   well's own Jan-Apr -> Jun-Sep range in other years are artefacts. Skipping
   this test would have "corrected" the four clean wells and introduced a step.
3. :func:`neighbour_step` -- for steps that are NOT at the seam. A sensor jump
   shows up as one well moving while its neighbours do not, and the size has to
   be measured against a reference: the raw median difference nets off the
   seasonal move the well should have followed.

Sources are the two raw files, merged as ``husum_harmonize`` merges them:
``grundwater.csv`` (2017-02..2024-04) plus the logger sheet (2024-04..2025-06).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

AGUA = Path("dataset/groundwater/agua")
OLD_CSV = AGUA / "grundwasser.csv"
LOGGER_XLSX = AGUA / "K019-21_251029_Poseidon_TagesQ und WStand Husum.xlsx"
LOGGER_SHEET = "Wasserstand 4-24 bis 6-25"
CLEAN_DIR = Path("dataset/groundwater/husum/dynamic")
FIGDIR = Path("poster/figures")

SEAM = pd.Timestamp("2024-06-18")   # start of dense logger coverage
OLD_END = pd.Timestamp("2024-04-13")  # last day of the old record

C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#b8b7b0", "#fcfcfb"


def _norm(name) -> str:
    """Well name -> the id convention husum_harmonize._safe_id produces."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_merged() -> pd.DataFrame:
    """Raw daily GWL for all 13 wells: old record up to OLD_END, logger from SEAM.

    The gap between the two (2024-04-16..2024-06-17) is left empty on purpose --
    it is logger start-up junk that husum_harmonize nulls and interpolates.
    """
    old = pd.read_csv(OLD_CSV, index_col=0, parse_dates=True)
    ext = pd.read_excel(LOGGER_XLSX, sheet_name=LOGGER_SHEET)
    ext = ext.rename(columns={"datzeit_gekuerzt": "date"}).set_index("date")
    ext.index = pd.to_datetime(ext.index)
    ext = ext[[c for c in ext.columns if str(c).startswith("Beo")]]
    ext = ext.apply(pd.to_numeric, errors="coerce").resample("D").mean()
    ext.columns = [_norm(c) for c in ext.columns]
    old.columns = [_norm(c) for c in old.columns]

    out = {}
    for w in old.columns:
        o = old[w].dropna()
        o = o[o.index <= OLD_END]
        l = ext[w].dropna() if w in ext.columns else pd.Series(dtype=float)
        l = l[l.index >= SEAM]
        out[w] = pd.concat([o, l]).sort_index()
    return pd.DataFrame(out)


def seam_offset(s: pd.Series, window: int = 90) -> float:
    """median(first `window` logger days) - median(last `window` old days)."""
    a = s[s.index <= OLD_END].tail(window).median()
    b = s[s.index >= SEAM].head(window).median()
    return float(b - a)


def seasonal_reference(s: pd.Series) -> pd.Series:
    """The same Jan-Apr -> Jun-Sep change in every year, as the null model.

    A seam offset inside this per-well range is recession, not an artefact.
    """
    vals = {}
    for y in range(2017, 2026):
        a = s[(s.index >= f"{y}-01-15") & (s.index <= f"{y}-04-13")].median()
        b = s[(s.index >= f"{y}-06-18") & (s.index <= f"{y}-09-15")].median()
        if np.isfinite(a) and np.isfinite(b):
            vals[y] = b - a
    return pd.Series(vals)


def neighbour_step(df: pd.DataFrame, well: str, date, reference: list[str],
                   months: int = 18) -> dict:
    """Size of a sensor step, measured against healthy neighbours.

    The raw median difference understates a step whenever the well should have
    moved with everyone else: on 2020-05-06 all eleven other working wells FELL
    0.21-0.70 m (spring recession) while beo15 rose, so its true step is larger
    than the +0.441 m the medians show. Regressing the well on a reference built
    from clean wells over the pre-step period and taking the jump in the
    residual gives +0.579 m instead.
    """
    d0 = pd.Timestamp(date)
    ref = df[reference].dropna(how="any").mean(axis=1)
    s = df[well].dropna()
    idx = s.index.intersection(ref.index)
    pre = idx[(idx >= d0 - pd.Timedelta(days=30 * months)) & (idx < d0)]
    post = idx[(idx >= d0) & (idx <= d0 + pd.Timedelta(days=30 * months))]
    b, a = np.polyfit(ref.loc[pre], s.loc[pre], 1)
    res_pre = float((s.loc[pre] - (a + b * ref.loc[pre])).median())
    res_post = float((s.loc[post] - (a + b * ref.loc[post])).median())
    naive = float(s[s.index >= d0].head(90).median() - s[s.index < d0].tail(90).median())
    return {"well": well, "date": str(d0.date()), "slope": b, "intercept": a,
            "residual_before": res_pre, "residual_after": res_post,
            "step": res_post - res_pre, "naive_median_diff": naive}


def audit(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per raw well: seam offset against its own seasonal range."""
    df = load_merged() if df is None else df
    rows = []
    for w in df.columns:
        s = df[w].dropna()
        ref = seasonal_reference(s)
        y24 = ref.get(2024, np.nan)
        others = ref.drop(2024, errors="ignore")
        artefact = bool(np.isfinite(y24) and len(others)
                        and not (others.min() <= y24 <= others.max()))
        rows.append(dict(
            well=w, n=len(s), first=s.index.min().date(), last=s.index.max().date(),
            zeros=int((s == 0).sum()), seam_offset=seam_offset(s),
            seasonal_min=others.min() if len(others) else np.nan,
            seasonal_max=others.max() if len(others) else np.nan,
            seam_is_artefact=artefact))
    return pd.DataFrame(rows).set_index("well").sort_index()


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _panel(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=MUTED, lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=7.5)


def plot_raw(df=None, name="husum_all13_raw.png"):
    """All 13 raw series with the seam marked, coloured by verdict."""
    import matplotlib.pyplot as plt

    df = load_merged() if df is None else df
    a = audit(df)
    fig, axes = plt.subplots(5, 3, figsize=(16, 15), facecolor=SURFACE)
    for ax, w in zip(axes.ravel(), sorted(df.columns)):
        s = df[w].dropna()
        art = bool(a.loc[w, "seam_is_artefact"])
        ax.plot(s.index, s.values, color=C2 if art else C1, lw=0.9)
        ax.axvline(SEAM, color=MUTED, lw=1.0, ls="--")
        tag = f"seam {a.loc[w, 'seam_offset']:+.2f} m" + ("  ARTEFACT" if art else "  (seasonal)")
        ax.set_title(f"{w}  —  {tag}", color=INK, fontsize=10, loc="left", pad=6)
        _panel(ax)
    for ax in axes.ravel()[len(df.columns):]:
        ax.set_visible(False)
    fig.suptitle("Husum raw series — dashed = 2024-06-18 logger changeover",
                 color=INK, fontsize=13, x=0.09, ha="left", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / name, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {FIGDIR / name}")
    return fig


def plot_cleaned(df=None, name="husum_all13_cleaned.png"):
    """The series that survive, raw underneath, corrections annotated."""
    import matplotlib.pyplot as plt

    from husum_harmonize import LEVEL_SHIFTS, TRUNCATE  # decisions live there

    df = load_merged() if df is None else df
    clean = {p.stem[4:]: pd.read_csv(p, index_col=0, parse_dates=True).GWL.dropna()
             for p in sorted(CLEAN_DIR.glob("HUS_*.csv"))}
    shifts = {k: v[0][1] for k, v in LEVEL_SHIFTS.items()}

    order = sorted(clean, key=lambda w: (w not in shifts, w))
    fig, axes = plt.subplots(4, 3, figsize=(16, 12), facecolor=SURFACE)
    for ax, w in zip(axes.ravel(), order):
        if w in df.columns:
            r = df[w].dropna()
            ax.plot(r.index, r.values, color=MUTED, lw=0.8, label="raw")
        s = clean[w]
        ax.plot(s.index, s.values, color=C2 if w in shifts else C1, lw=1.0,
                label="cleaned")
        ax.axvline(SEAM, color=MUTED, lw=0.9, ls="--")
        tag = f"  —  shift {shifts[w]:+.3f} m" if w in shifts else ""
        if w in TRUNCATE:
            tag += f"  —  truncated {TRUNCATE[w]}"
        ax.set_title(f"{w}{tag}", color=INK, fontsize=10, loc="left", pad=6)
        _panel(ax)
    axes.ravel()[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    fig.suptitle(f"Husum after cleaning — {len(order)} series reach the models "
                 "(grey = raw, dashed = logger changeover)",
                 color=INK, fontsize=13, x=0.085, ha="left", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGDIR / name, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {FIGDIR / name}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

    df = load_merged()
    a = audit(df)
    pd.set_option("display.width", 200)
    print("Seam audit — an offset counts only if it is OUTSIDE the well's own "
          "Jan-Apr -> Jun-Sep range in other years:\n")
    print(a.round(3).to_string())

    print("\nbeo15: step away from the seam, measured against clean neighbours")
    ref = ["beo06", "beo29f1", "beo29f2", "beo29f3"]
    r = neighbour_step(df, "beo15", "2020-05-06", ref)
    for k, v in r.items():
        print(f"    {k:20s} {v if isinstance(v, str) else round(v, 4)}")
    print("    -> the naive median difference understates it: the well should "
          "have FALLEN with its neighbours.")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        plot_raw(df)
        plot_cleaned(df)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
