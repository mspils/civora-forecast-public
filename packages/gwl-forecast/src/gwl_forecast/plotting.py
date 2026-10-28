"""Visualise per-well ensemble forecast results.

Typical workflow::

    from gwl_forecast.evaluation import build_forecast_set, predict_well, ensemble_to_series
    from gwl_forecast.plotting import plot_well_forecasts, plot_issuance_detail

    dataset = build_forecast_set(run_dir, full_series=True)
    raw     = predict_well(model, "DK_42", dataset=dataset)
    series  = ensemble_to_series(raw)

    # All issuances on a shared timeline
    plot_well_forecasts(series, "DK_42", freq="W")

    # Zoom into one issuance
    plot_issuance_detail(series, "DK_42", "2022-01-03", freq="W")
    plt.show()
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import cm

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_well(series_df: pd.DataFrame, ts_id: str | None) -> pd.DataFrame:
    """Slice *series_df* to *ts_id* when a ``ts_id`` index level is present."""
    names = list(series_df.index.names)
    if "ts_id" not in names:
        return series_df
    if ts_id is None:
        ids = series_df.index.get_level_values("ts_id").unique()
        if len(ids) != 1:
            raise ValueError(
                f"series_df contains {len(ids)} wells — pass ts_id= to select one."
            )
        ts_id = ids[0]
    return series_df.xs(ts_id, level="ts_id")


def _steps_to_dates(origin: pd.Timestamp, steps: pd.Series, freq: str) -> pd.Series:
    """Convert integer forecast steps to actual dates given an issuance origin."""
    if freq.upper() in ("W", "W-MON"):
        return origin + pd.to_timedelta(steps * 7, unit="D")
    if freq.upper() == "D":
        return origin + pd.to_timedelta(steps, unit="D")
    # Generic pandas offset (e.g. "2D", "MS")
    offset = pd.tseries.frequencies.to_offset(freq)
    return steps.apply(lambda s: origin + offset * s)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_well_forecasts(
    series_df: pd.DataFrame,
    ts_id: str | None = None,
    *,
    freq: str = "D",
    show_q_band: bool = True,
    show_envelope: bool = False,
    max_issuances: int | None = None,
    alpha_fan: float = 0.25,
    palette: str = "plasma",
    ax: plt.Axes | None = None,
    figsize: tuple[int, int] = (16, 5),
    title: str | None = None,
) -> plt.Axes:
    """Overview of all forecast issuances for one well on a shared timeline.

    Each issuance is drawn as a coloured median line plus an optional shaded
    quantile band, all overlaid on the observed GWL.  Colour encodes issuance
    age: oldest → newest along the chosen *palette*.

    Parameters
    ----------
    series_df :
        Output of :func:`~transfer_eval.ensemble_to_series`, indexed by
        ``(ts_id, forecast_origin, forecast_step)`` with columns
        ``pred_median``, ``pred_q10``, ``pred_q90``, ``pred_min``,
        ``pred_max``, ``true``.  May also be pre-sliced to one well (no
        ``ts_id`` level).
    ts_id :
        Well identifier.  Required when *series_df* still has a ``ts_id``
        index level; omit (or pass ``None``) when the frame is pre-sliced.
    freq :
        Time unit of ``forecast_step``: ``"D"`` (daily) or ``"W"``
        (weekly, 7-day steps).
    show_q_band :
        Shade the 10–90 % quantile band (needs ``pred_q10`` / ``pred_q90``
        columns; silently skipped if absent).
    show_envelope :
        Shade the full min–max envelope (needs ``pred_min`` / ``pred_max``).
    max_issuances :
        Plot only the most recent *N* issuances.  Useful for dense datasets
        where overlapping fans become unreadable.
    alpha_fan :
        Opacity of the shaded bands.
    palette :
        Matplotlib colormap name for issuance colours.
    ax :
        Axes to draw into; a new figure is created when ``None``.
    figsize :
        Figure size passed to :func:`plt.subplots` when *ax* is ``None``.
    title :
        Axes title; defaults to *ts_id*.

    Returns
    -------
    matplotlib.axes.Axes
    """
    sub = series_df.loc[ts_id]#_resolve_well(series_df, ts_id)
    flat = sub.reset_index()

    issuances = sorted(flat["forecast_origin"].unique())
    if max_issuances is not None:
        issuances = issuances[-int(max_issuances):]
        flat = flat[flat["forecast_origin"].isin(set(issuances))]

    # Actual calendar dates — vectorised across rows with mixed origins
    origins_ns = pd.to_datetime(flat["forecast_origin"])
    if freq.upper() in ("W", "W-MON"):
        flat["actual_date"] = origins_ns + pd.to_timedelta(flat["forecast_step"] * 7, unit="D")
    elif freq.upper() == "D":
        flat["actual_date"] = origins_ns + pd.to_timedelta(flat["forecast_step"], unit="D")
    else:
        offset = pd.tseries.frequencies.to_offset(freq)
        flat["actual_date"] = origins_ns + flat["forecast_step"].apply(lambda s: offset * s)

    cmap = cm.get_cmap(palette)
    n_colors = max(len(issuances) - 1, 1)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # Observed GWL: deduplicate by actual date (all issuances share the same
    # observations but may report them at overlapping windows)
    obs = flat.drop_duplicates("actual_date").sort_values("actual_date")
    ax.plot(obs["actual_date"], obs["true"],
            color="black", lw=1.0, zorder=5, label="Observed")

    for i, origin in enumerate(issuances):
        iss = flat[flat["forecast_origin"] == origin].sort_values("actual_date")
        color = cmap(i / n_colors)
        # Only label first and last issuance to keep the legend readable
        label = str(pd.Timestamp(origin).date()) if i in (0, len(issuances) - 1) else None

        if show_envelope and "pred_min" in iss.columns:
            ax.fill_between(
                iss["actual_date"], iss["pred_min"], iss["pred_max"],
                color=color, alpha=alpha_fan * 0.5, zorder=1,
            )
        if show_q_band and "pred_q10" in iss.columns:
            ax.fill_between(
                iss["actual_date"], iss["pred_q10"], iss["pred_q90"],
                color=color, alpha=alpha_fan, zorder=2,
            )
        ax.plot(iss["actual_date"], iss["pred_median"],
                color=color, lw=0.7, alpha=0.85, zorder=3, label=label)

    ax.set_xlabel("Date")
    ax.set_ylabel("GWL (m)")
    ax.set_title(title or (ts_id or ""))
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="upper right", fontsize=8,
                  title="Issuance (first / last)")
    return ax


def plot_issuance_detail(
    series_df: pd.DataFrame,
    ts_id: str | None = None,
    forecast_origin=None,
    *,
    freq: str = "D",
    show_q_band: bool = True,
    show_envelope: bool = True,
    ax: plt.Axes | None = None,
    figsize: tuple[int, int] = (12, 4),
    title: str | None = None,
) -> plt.Axes:
    """Detailed plot for a single forecast issuance.

    Draws the ensemble median + 10–90 % quantile band + min–max envelope
    against the observed GWL, with a dashed vertical line at the issuance
    date marking the forecast origin.

    Parameters
    ----------
    series_df :
        Output of :func:`~transfer_eval.ensemble_to_series`.  Must include
        columns ``pred_median``, ``pred_q10``, ``pred_q90``, ``pred_min``,
        ``pred_max``, ``true``.
    ts_id :
        Well identifier (required when *series_df* has a ``ts_id`` level).
    forecast_origin :
        Issuance timestamp to zoom into — any form accepted by
        ``pd.Timestamp``.  When ``None`` the most recent issuance is used.
    freq :
        Time unit of ``forecast_step``: ``"D"`` or ``"W"``.
    show_q_band :
        Shade the 10–90 % quantile band.
    show_envelope :
        Shade the full min–max envelope.
    ax, figsize, title :
        Standard matplotlib overrides.

    Returns
    -------
    matplotlib.axes.Axes
    """
    sub = _resolve_well(series_df, ts_id)

    origins = sub.index.get_level_values("forecast_origin").unique()
    if forecast_origin is None:
        origin = pd.Timestamp(sorted(origins)[-1])
    else:
        origin = pd.Timestamp(forecast_origin)
        if origin not in origins:
            available = sorted(origins)
            raise KeyError(
                f"forecast_origin {origin.date()} not found. "
                f"Available (first 5): {[str(pd.Timestamp(d).date()) for d in available[:5]]}"
            )

    iss = sub.xs(origin, level="forecast_origin").reset_index()
    steps = iss["forecast_step"]
    iss["actual_date"] = _steps_to_dates(origin, steps, freq)
    iss = iss.sort_values("actual_date")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    if show_envelope and "pred_min" in iss.columns:
        ax.fill_between(
            iss["actual_date"], iss["pred_min"], iss["pred_max"],
            color="steelblue", alpha=0.15, label="Min–Max",
        )
    if show_q_band and "pred_q10" in iss.columns:
        ax.fill_between(
            iss["actual_date"], iss["pred_q10"], iss["pred_q90"],
            color="steelblue", alpha=0.35, label="Q10–Q90",
        )
    ax.plot(iss["actual_date"], iss["pred_median"],
            color="steelblue", lw=1.5, label="Median")
    ax.scatter(iss["actual_date"], iss["true"],
               color="black", s=18, zorder=5, label="Observed")
    ax.axvline(origin, color="gray", ls="--", lw=0.9, alpha=0.7, label="Issuance")

    ax.set_xlabel("Date")
    ax.set_ylabel("GWL (m)")
    ax.set_title(title or f"{ts_id or ''}  issuance {origin.date()}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax
