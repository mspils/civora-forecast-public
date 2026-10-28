"""
Created on Tue May 27 15:20:20 2025
@author: Marc (adapted for the per-well gems-dk format)

Detects outliers in groundwater (GWL) time series using five methods and
combines them by a voting threshold.

Data format
-----------
Unlike the original (one wide CSV with a column per well), gems-dk stores
each well in its own file ``dynamic/DK_<id>.csv`` with a ``date`` column, a
``GWL`` column and a bunch of weather columns. This script loads the GWL
column from every file and concatenates them into one wide DataFrame
(index = date union, one column per ts_id), which is what the detectors
below operate on column-by-column.

Output
------
- ``<out_dir>/DK_<id>.csv`` : a copy of each *modified* well file with the
  flagged GWL values set to NaN (only files that actually had outliers
  removed are written; the rest are untouched originals).
- ``<out_dir>/removed_outliers.csv`` : audit log of every removed point
  (ts_id, date, value) so the removal is reviewable / reversible.
- ``figures/outlier/*.png`` : a plot per well that had outliers.
"""

import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

from gwl_data import paths

# === CONFIG ===========================================================
base_dir = paths.DK_ROOT
dyn_dir = base_dir / "dynamic"          # per-well input files
file_pattern = "DK_*.csv"
target = "GWL"                          # column to scan for outliers

out_dir = base_dir / "dynamic_cleaned"  # cleaned per-well files go here
removed_log = out_dir / "removed_outliers.csv"

# Daily data. Set RESAMPLE = "W" to aggregate to weekly first, in which
# case the original (weekly-tuned) PERIOD/WINDOW defaults apply. Resampling
# only affects detection; cleaned values are written back at daily
# resolution by mapping flagged dates onto the original rows.
RESAMPLE = None                         # None (daily) or "W"

# Seasonal period and rolling windows, expressed in *samples* of the
# detection frequency. Originals (52 / 26 / 11) were tuned for weekly data;
# scaled up ~7x here for daily. Override if your sampling differs.
if RESAMPLE == "W":
    PERIOD = 52
    WIN_LONG, WIN_SHORT = 26, 11
else:
    PERIOD = 365
    WIN_LONG, WIN_SHORT = 181, 75

VOTE_THRESHOLD = 4     # a point is an outlier if >= this many of 5 methods flag it
CONTAMINATION = 0.001  # IsolationForest / LOF expected outlier fraction

# Interactive mode prompts y/n per well (original behaviour). With 800+
# wells that is impractical, so default to non-interactive: auto-remove,
# save every outlier plot for review, and log every removed point.
INTERACTIVE = True
AUTO_REMOVE = True     # only used when INTERACTIVE is False

fig_outlier_path = base_dir / "figures" / "outlier"
fig_no_outlier_path = base_dir / "figures" / "no_outlier"


# === LOAD DATA ========================================================
def load_gwl_wide(dyn_dir: Path, pattern: str, target: str, resample=None):
    """Read ``target`` from every per-well file into a wide DataFrame.

    Returns ``(wide_df, paths)`` where ``wide_df`` is indexed by the date
    union with one float column per ts_id (file stem), and ``paths`` maps
    ts_id -> source Path for writing cleaned files back out.
    """
    series = {}
    paths = {}
    files = sorted(dyn_dir.glob(pattern))
    print(f"Loading {target} from {len(files)} files in {dyn_dir} ...")
    for f in files:
        ts_id = f.stem
        # Only parse the columns we need (date + target) for speed.
        df = pd.read_csv(f, usecols=["date", target], parse_dates=["date"])
        df = df.dropna(subset=["date"]).set_index("date").sort_index()
        # Collapse accidental duplicate dates so reindexing stays clean.
        s = df[target].groupby(level=0).mean()
        if resample is not None:
            rule = "W-MON" if str(resample).upper() == "W" else resample
            s = s.resample(rule).mean()
        series[ts_id] = s
        paths[ts_id] = f
    wide = pd.DataFrame(series).sort_index()
    return wide, paths


# === DETECTION FUNCTIONS ==============================================
# All detectors operate per column and ignore NaNs (wells only overlap
# partially over the date union), so empty/short columns are skipped.
def detect_isolation_forest(df, contamination=CONTAMINATION):
    outliers = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        series = df[col].dropna()
        if len(series) < 10:
            continue
        scaled = StandardScaler().fit_transform(series.values.reshape(-1, 1))
        model = IsolationForest(contamination=contamination, random_state=42)
        pred = model.fit_predict(scaled)
        outliers.loc[series.index, col] = (pred == -1)
    return outliers


def detect_lof(df, contamination=CONTAMINATION, n_neighbors=50):
    outliers = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        series = df[col].dropna()
        if len(series) <= n_neighbors:
            continue
        scaled = StandardScaler().fit_transform(series.values.reshape(-1, 1))
        model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        pred = model.fit_predict(scaled)
        outliers.loc[series.index, col] = (pred == -1)
    return outliers


def detect_zscore(df, window, threshold):
    outliers = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        s = df[col].interpolate(method="time", limit_area="inside")
        roll_mean = s.rolling(window=window, center=True).mean()
        roll_std = s.rolling(window=window, center=True).std()
        z = (s - roll_mean) / roll_std
        outliers[col] = z.abs() > threshold
    return outliers.fillna(False)


def detect_seasonal_decompose(df, threshold=4, period=PERIOD):
    outliers = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        series = df[col].dropna()
        if len(series) < period * 2:
            continue
        scaled = pd.Series(
            StandardScaler().fit_transform(series.values.reshape(-1, 1)).ravel(),
            index=series.index,
        )
        result = seasonal_decompose(
            scaled, model="additive", period=period, extrapolate_trend="freq"
        )
        resid = result.resid.dropna()
        mask = resid.abs() > threshold * resid.std()
        outliers.loc[mask.index, col] = mask
    return outliers


def main():
    # === FIGURE FOLDERS ===================================================
    fig_outlier_path.mkdir(parents=True, exist_ok=True)
    fig_no_outlier_path.mkdir(parents=True, exist_ok=True)
    if not INTERACTIVE:
        matplotlib.use("Agg")  # no display needed when we only save figures


    df, well_paths = load_gwl_wide(dyn_dir, file_pattern, target, RESAMPLE)
    print(f"Wide GWL frame: {df.shape[0]} dates x {df.shape[1]} wells")


    # === RUN DETECTION ====================================================
    print("Running outlier detection (5 methods)...")
    outliers_if = detect_isolation_forest(df)
    outliers_lof = detect_lof(df)
    outliers_zlong = detect_zscore(df, window=WIN_LONG, threshold=3)
    outliers_zshort = detect_zscore(df, window=WIN_SHORT, threshold=2.65)
    outliers_sdc = detect_seasonal_decompose(df)


    # === COMBINE + WRITE CLEANED PER-WELL FILES ===========================
    out_dir.mkdir(parents=True, exist_ok=True)

    # Seed from existing logs so a re-run resumes where it left off.
    removed_records = (
        pd.read_csv(removed_log, parse_dates=["date"]).to_dict("records")
        if removed_log.exists() else []
    )
    review_records = []
    existing_review = {}
    if INTERACTIVE:
        _review_path = out_dir / "review_answers.csv"
        if _review_path.exists():
            _rdf = pd.read_csv(_review_path)
            existing_review = _rdf.set_index("ts_id")[["n_outliers_detected", "answer"]].to_dict("index")
            print(f"Resuming: {len(existing_review)} wells already reviewed, skipping those.")

    n_wells_with_outliers = 0
    n_wells_cleaned = 0

    for col in df.columns:
        combined = (
            outliers_if[col].astype(int)
            + outliers_lof[col].astype(int)
            + outliers_zlong[col].astype(int)
            + outliers_zshort[col].astype(int)
            + outliers_sdc[col].astype(int)
        )
        significant = combined >= VOTE_THRESHOLD
        # Only consider positions where the well actually has a value.
        significant &= df[col].notna()
        if not significant.any():
            continue

        n_wells_with_outliers += 1
        outlier_dates = df.index[significant]

        # Skip wells already reviewed in a previous run (log entry + figure both present).
        if col in existing_review and (
            (fig_outlier_path / f"{col}_outliers.png").exists()
            or (fig_no_outlier_path / f"{col}_outliers.png").exists()
        ):
            stored = existing_review[col]
            review_records.append({
                "ts_id": col,
                "n_outliers_detected": stored["n_outliers_detected"],
                "answer": stored["answer"],
            })
            if stored["answer"] in ("y", "m"):
                n_wells_cleaned += 1
            continue

        # Decide whether to remove.
        if INTERACTIVE:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(df.index, df[col], label="Original", linewidth=1)
            ax.scatter(outlier_dates, df[col][significant], color="red",
                       label="Outliers", zorder=5)
            ax.set_title(
                f"{col} — {int(significant.sum())} outliers  |  y = remove  m = remove (more missed)  n = skip"
            )
            ax.legend()
            fig.tight_layout()

            answer = []

            def on_key(event, _answer=answer, _fig=fig):
                if event.key in ("y", "m", "n"):
                    _answer.append(event.key)
                    plt.close(_fig)

            fig.canvas.mpl_connect("key_press_event", on_key)
            plt.show()  # blocks until the figure is closed
            key = answer[0] if answer else "n"
            remove = key in ("y", "m")
            review_records.append({
                "ts_id": col,
                "n_outliers_detected": int(significant.sum()),
                "answer": key,            # y = ok, m = more missed, n = skipped
            })
        else:
            remove = AUTO_REMOVE

        # Save a static figure (outlier folder if removed, else no_outlier).
        save_dir = fig_outlier_path if remove else fig_no_outlier_path
        plt.figure(figsize=(7, 4))
        plt.plot(df.index, df[col], label="Original", linewidth=1)
        plt.scatter(outlier_dates, df[col][significant], color="red",
                    label="Outliers", zorder=5)
        plt.title(f"Outliers in {col}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir / f"{col}_outliers.png")
        plt.close()

        if not remove:
            continue

        # Log removed points (at detection resolution).
        for d in outlier_dates:
            removed_records.append({"ts_id": col, "date": d, "value": df.at[d, col]})

        # Rewrite the well's file with flagged GWL set to NaN. We match on the
        # date so this works whether detection ran daily or on a weekly resample
        # (a flagged weekly bin removes every original row in that week).
        src = well_paths[col]
        well = pd.read_csv(src, parse_dates=["date"])
        if RESAMPLE is None:
            mask = well["date"].isin(set(outlier_dates))
        else:
            rule = "W-MON" if str(RESAMPLE).upper() == "W" else RESAMPLE
            flagged_bins = set(outlier_dates)
            mask = well["date"].dt.to_period(rule[0]).dt.start_time.isin(
                {pd.Timestamp(d) for d in flagged_bins}
            )
        well.loc[mask, target] = np.nan
        well.to_csv(out_dir / src.name, index=False)
        n_wells_cleaned += 1

    # Copy through the untouched well files so out_dir is a complete dataset,
    # not just the modified subset (comment out if you only want the diffs).
    for ts_id, src in well_paths.items():
        dest = out_dir / src.name
        if not dest.exists():
            shutil.copy2(src, dest)

    # === SAVE AUDIT LOG ===================================================
    if removed_records:
        log_df = pd.DataFrame(removed_records).sort_values(["ts_id", "date"])
        log_df.to_csv(removed_log, index=False)

    if review_records:
        review_log = out_dir / "review_answers.csv"
        review_df = pd.DataFrame(review_records)
        review_df.to_csv(review_log, index=False)
        n_more = (review_df["answer"] == "m").sum()
        print(f"Review log:    {review_log}  ({n_more} wells flagged as 'more outliers missed')")

    print(
        f"\nDone. {n_wells_with_outliers} wells had outliers; "
        f"{n_wells_cleaned} cleaned ({len(removed_records)} points removed)."
    )
    print(f"Cleaned files: {out_dir}")
    if removed_records:
        print(f"Removal log:   {removed_log}")


if __name__ == "__main__":
    main()
