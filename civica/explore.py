"""Interactive per-well inspection of what every model predicted.

The scoreboard says which model is better on average. This says *how* they
differ, one well at a time — which is where the averages stop being useful and
you want to look at the thing.

**No refitting.** ``predictions_<tag>.parquet`` already stores each model's full
predicted quantile curve (19 ``knot_q*`` columns per case), so every figure here
is a read plus a coordinate change. A hundred wells cost the same as one.

**Three views of the same object:**

``exceedance``  P(water table within d of terrain) against d — the decision view,
                and the one the earlier `thresholds/` figure used.
``density``     the predicted pdf against a histogram/KDE of what the well
                actually did — the distributional view.
``quantile``    predicted against actual quantiles — the calibration view, where
                a model that is wrong in the tail is obvious.

**Densities come from differentiating the quantile curve**, not from each
family's pdf. That is deliberate: it is the only construction that works for
every model in the registry — including the quantile head, which has no density
at all, and the empirical baselines. It keeps this module honest to the same
"everything follows from the icdf" rule the rest of the package obeys.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from civica import batching, config, paths, pool
from civica import cases as cases_mod

#: Documented categorical order, matching civica.plots so a model keeps its
#: colour between the static figures and these.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
           "#008300", "#4a3aa7", "#e34948"]
ACTUAL = "#0b0b0b"
MUTED = "#8a8985"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"


# ---------------------------------------------------------------------------
# Assembling the pieces
# ---------------------------------------------------------------------------
def overview() -> pd.DataFrame:
    """Everything that has been fitted, on any case set. Start here.

    ``python -c "from civica import explore; print(explore.overview())"`` or, in a
    notebook, just ``explore.overview()``.
    """
    from civica.models import registry

    return registry.inventory()


def runs(include_orphans: bool = True) -> pd.DataFrame:
    """Lightning run directories tied to the results they produced."""
    from civica.models import registry

    return registry.runs(include_orphans=include_orphans)


def gap(case_tag: str, source: str | None = None) -> pd.DataFrame:
    """Train vs held-out CRPS per model -- how much each one overfits."""
    from civica.models import registry

    return registry.generalisation_gap(case_tag, source=source)


def knot_levels(preds: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Column names and the quantile levels they stand for."""
    cols = sorted((c for c in preds.columns if c.startswith("knot_q")),
                  key=lambda c: int(c[6:]))
    return cols, np.array([int(c[6:]) / 1000.0 for c in cols])


def load(case_tag: str, cfg=None) -> dict:
    """Everything the figures need, loaded once.

    Returns predictions, the case table, and a resolver for a case's actual
    target values. Pass the result to every plotting function so a notebook
    session reads the parquets once rather than per figure.
    """
    cfg = cfg or config.load()
    preds = pd.read_parquet(paths.predictions(case_tag))
    cases, folds, _ = cases_mod.load(case_tag)
    ragged = batching.RaggedPool(
        pool.load_variant(paths.pool_variant(case_tag),
                          wells=cases["well"].unique().tolist()))
    cols, levels = knot_levels(preds)
    return {"tag": case_tag, "cfg": cfg, "preds": preds, "cases": cases,
            "folds": folds, "ragged": ragged, "knot_cols": cols,
            "knot_levels": levels,
            "models": sorted(preds["model"].unique())}


def actual_values(ctx: dict, case_id: int, *, as_depth: bool = True) -> np.ndarray:
    """The well's real observations for one case, in metres or depth below terrain."""
    row = ctx["cases"].set_index("case_id").loc[case_id]
    v = ctx["ragged"].target(row["well"], int(row["target_lo"]), int(row["target_hi"]),
                             ctx["cfg"].window.exclude_stub)
    return row["terrain_m"] - v if as_depth else v


def stub_values(ctx: dict, case_id: int, *, as_depth: bool = True) -> np.ndarray:
    """What the sensor actually saw — the seven months it was given."""
    row = ctx["cases"].set_index("case_id").loc[case_id]
    v = ctx["ragged"].stub(row["well"], int(row["target_lo"]), int(row["target_hi"]))
    return row["terrain_m"] - v if as_depth else v


def predicted_curve(ctx: dict, case_id: int, model: str,
                    *, as_depth: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(levels, values)`` of one model's predicted quantile curve.

    Values are converted out of the stub-anchored space the model works in:
    ``gwl = med_stub + iqr_stub * y``, then optionally to depth below terrain.
    Note the sense flips for depth — the highest water level is the smallest
    depth — so the curve is returned re-sorted to stay increasing in level.
    """
    row = ctx["cases"].set_index("case_id").loc[case_id]
    p = ctx["preds"]
    hit = p[(p["case_id"] == case_id) & (p["model"] == model)]
    if hit.empty:
        return np.array([]), np.array([])
    y = hit.iloc[0][ctx["knot_cols"]].to_numpy(dtype=float)
    gwl = row["med_stub_m"] + row["iqr_stub_m"] * y
    return ctx["knot_levels"], (row["terrain_m"] - gwl if as_depth else gwl)


def density_from_quantiles(levels: np.ndarray, values: np.ndarray,
                           grid: np.ndarray) -> np.ndarray:
    """pdf implied by a quantile curve, evaluated on ``grid``.

    ``f(x) = dq/dx`` at the knot midpoints, then interpolated. Crude next to a
    closed-form pdf, but it is the only estimator that applies to *every* model
    here — the quantile head has no density and the empirical baselines have no
    parameters — so all the curves in one panel are constructed identically and
    remain comparable.
    """
    order = np.argsort(values)
    v, q = np.asarray(values)[order], np.asarray(levels)[order]
    keep = np.r_[True, np.diff(v) > 1e-9]
    v, q = v[keep], q[keep]
    if len(v) < 3:
        return np.zeros_like(grid)
    mid = 0.5 * (v[1:] + v[:-1])
    dens = np.diff(q) / np.diff(v)
    return np.interp(grid, mid, dens, left=0.0, right=0.0)


def exceedance(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical P(depth <= d) for each d in ``grid``. The actual curve."""
    v = np.sort(np.asarray(values))
    return np.searchsorted(v, grid, side="right") / max(len(v), 1)


def pick_cases(ctx: dict, n: int = 12, *, source: str | None = None,
               order: str = "spread", model: str | None = None,
               seed: int = 0) -> list[int]:
    """Choose which cases to show, and be explicit about the selection rule.

    ``spread``  evenly across the CRPS range — the default, because a panel of
                only good cases or only bad ones misleads in opposite directions
    ``worst`` / ``best``   the tails, for diagnosis
    ``random``  an unbiased look
    """
    p = ctx["preds"]
    model = model or ("nn:johnsonsu" if "nn:johnsonsu" in ctx["models"]
                      else ctx["models"][0])
    d = p[p["model"] == model]
    if source:
        d = d[d["source"] == source]
    d = d.dropna(subset=["crps_m"]).sort_values("crps_m")
    if d.empty:
        return []
    if order == "random":
        return d.sample(min(n, len(d)), random_state=seed)["case_id"].tolist()
    if order == "worst":
        return d.tail(n)["case_id"].tolist()
    if order == "best":
        return d.head(n)["case_id"].tolist()
    idx = np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int)
    return d.iloc[idx]["case_id"].tolist()


def _title(ctx: dict, case_id: int) -> str:
    row = ctx["cases"].set_index("case_id").loc[case_id]
    n_years = row["n_target"] * row.get("f_cadence_weekly", 0) * 7 / 365.25 or None
    span = f"{row['n_stub']:.0f}-obs stub vs {row['n_target']:.0f}-obs record"
    return f"{row['well']} — {span}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def exceedance_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                    depth_max: float = 3.0, n_wells: int = 6, **pick):
    """The `expected_vs_actual` figure, at any scale and interactive.

    One panel per case: the actual exceedance curve from the full record in
    black, each model's prediction in colour, and the stub's own curve dashed —
    so "what the sensor saw", "what the model inferred" and "what was true" are
    on one axis.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    case_ids = case_ids or pick_cases(ctx, n=n_wells, **pick)
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    grid = np.linspace(0, depth_max, 241)

    fig = make_subplots(rows=n_rows, cols=n_cols, shared_yaxes=True,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.05)

    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        first = k == 0

        fig.add_trace(go.Scatter(
            x=grid, y=exceedance(actual_values(ctx, cid), grid) * 100,
            name="actual (full record)", legendgroup="actual", showlegend=first,
            line=dict(color=ACTUAL, width=3.5)), row=r, col=c)
        fig.add_trace(go.Scatter(
            x=grid, y=exceedance(stub_values(ctx, cid), grid) * 100,
            name="what the sensor saw", legendgroup="stub", showlegend=first,
            line=dict(color=MUTED, width=1.6, dash="dot")), row=r, col=c)

        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m)
            if len(lv) == 0:
                continue
            # Predicted curve is already a quantile function: P(level<=q)=q, and
            # depth reverses the sense, so 1-q against depth.
            o = np.argsort(dv)
            fig.add_trace(go.Scatter(
                x=dv[o], y=(1 - lv[o]) * 100, name=m, legendgroup=m,
                showlegend=first, line=dict(color=PALETTE[j % len(PALETTE)], width=2)),
                row=r, col=c)

    fig.update_xaxes(title_text="depth below terrain (m)", range=[depth_max, 0],
                     gridcolor=GRID)
    fig.update_yaxes(title_text="% of time above this level", range=[-2, 102],
                     gridcolor=GRID)
    fig.update_layout(
        height=300 * n_rows + 120, template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Expected vs actual distribution — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


def density_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                 n_wells: int = 6, bins: int = 40, kde: bool = True, **pick):
    """Predicted densities against what the well actually did.

    The actual record is shown as a histogram and (optionally) a KDE; each
    model's density is the derivative of its quantile curve. The stub's own
    values are drawn as a rug, so how little the model was given is visible.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    case_ids = case_ids or pick_cases(ctx, n=n_wells, **pick)
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.05)

    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        first = k == 0
        act = actual_values(ctx, cid)
        stub = stub_values(ctx, cid)
        lo, hi = np.percentile(act, [0.2, 99.8])
        pad = 0.15 * (hi - lo + 1e-6)
        grid = np.linspace(lo - pad, hi + pad, 300)

        fig.add_trace(go.Histogram(
            x=act, nbinsx=bins, histnorm="probability density",
            name="actual (full record)", legendgroup="actual", showlegend=first,
            marker=dict(color=ACTUAL, opacity=0.16),
            hovertemplate="depth %{x:.2f} m<extra></extra>"), row=r, col=c)

        if kde:
            try:
                from scipy.stats import gaussian_kde
                fig.add_trace(go.Scatter(
                    x=grid, y=gaussian_kde(act)(grid), name="actual KDE",
                    legendgroup="kde", showlegend=first,
                    line=dict(color=ACTUAL, width=3)), row=r, col=c)
            except Exception:                       # singular / degenerate record
                pass

        fig.add_trace(go.Scatter(
            x=stub, y=np.zeros_like(stub), mode="markers",
            name="what the sensor saw", legendgroup="stub", showlegend=first,
            marker=dict(color=MUTED, symbol="line-ns-open", size=8)), row=r, col=c)

        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m)
            if len(lv) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=grid, y=density_from_quantiles(lv, dv, grid), name=m,
                legendgroup=m, showlegend=first,
                line=dict(color=PALETTE[j % len(PALETTE)], width=2)), row=r, col=c)

    fig.update_xaxes(title_text="depth below terrain (m)", gridcolor=GRID)
    fig.update_yaxes(title_text="density", gridcolor=GRID)
    fig.update_layout(
        height=300 * n_rows + 120, template="plotly_white", barmode="overlay",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Predicted density vs actual record — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


def quantile_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                  n_wells: int = 6, **pick):
    """Predicted against actual quantiles. Off the diagonal is the error."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    case_ids = case_ids or pick_cases(ctx, n=n_wells, **pick)
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.06)

    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        first = k == 0
        act = actual_values(ctx, cid)
        truth = np.quantile(act, ctx["knot_levels"])
        lim = [min(truth), max(truth)]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="perfect",
                                 legendgroup="ref", showlegend=first,
                                 line=dict(color=MUTED, width=1.4, dash="dash")),
                      row=r, col=c)
        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m)
            if len(lv) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=truth, y=dv, mode="lines+markers", name=m, legendgroup=m,
                showlegend=first, line=dict(color=PALETTE[j % len(PALETTE)], width=2),
                marker=dict(size=5),
                customdata=lv,
                hovertemplate="q%{customdata:.3f}<br>actual %{x:.2f} m"
                              "<br>predicted %{y:.2f} m<extra></extra>"), row=r, col=c)

    fig.update_xaxes(title_text="actual depth (m)", gridcolor=GRID)
    fig.update_yaxes(title_text="predicted depth (m)", gridcolor=GRID)
    fig.update_layout(
        height=300 * n_rows + 120, template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Predicted vs actual quantiles — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


def browser(ctx: dict, case_ids=None, models=None, *, n_wells: int = 60, **pick):
    """A dropdown over wells, three views side by side. For browsing many wells.

    Uses ipywidgets so each well is drawn on demand — a pre-built plotly figure
    with every well's traces stacked and toggled would carry
    ``n_wells x n_models x 3`` traces and get slow past a few dozen.
    """
    import ipywidgets as widgets
    from IPython.display import display

    case_ids = case_ids or pick_cases(ctx, n=n_wells, **pick)
    models = models or ctx["models"]
    labels = {cid: _title(ctx, cid) for cid in case_ids}

    picker = widgets.Dropdown(options=[(labels[c], c) for c in case_ids],
                              description="well:", layout=widgets.Layout(width="520px"))
    view = widgets.ToggleButtons(options=["exceedance", "density", "quantile"],
                                 value="exceedance")
    chooser = widgets.SelectMultiple(options=models, value=tuple(models),
                                     description="models:", rows=min(len(models), 8),
                                     layout=widgets.Layout(width="360px"))
    out = widgets.Output()

    def redraw(*_):
        with out:
            out.clear_output(wait=True)
            fn = {"exceedance": exceedance_grid, "density": density_grid,
                  "quantile": quantile_grid}[view.value]
            fig = fn(ctx, case_ids=[picker.value], models=list(chooser.value), n_cols=1)
            fig.update_layout(height=520)
            fig.show()

    for w in (picker, view, chooser):
        w.observe(redraw, names="value")
    redraw()
    display(widgets.VBox([widgets.HBox([picker, view]), chooser, out]))
    return picker


def error_heatmap(ctx: dict, source: str | None = None, models=None):
    """Every model x every reported quantile, signed error in metres.

    The one figure that shows all wells at once. Diverging, because the sign is
    the message: red means the model puts the water table too high.
    """
    import plotly.graph_objects as go

    p = ctx["preds"] if source is None else ctx["preds"][ctx["preds"]["source"] == source]
    cols = [c for c in p.columns if c.startswith("err_q") and c.endswith("_m")]
    models = models or ctx["models"]
    z = p[p["model"].isin(models)].groupby("model")[cols].mean().reindex(models)
    lim = float(np.nanmax(np.abs(z.to_numpy()))) or 1.0

    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=[f"q{c[5:7]}" for c in cols], y=list(z.index),
        colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim,
        colorbar=dict(title="pred − actual (m)"),
        hovertemplate="%{y}<br>%{x}: %{z:+.3f} m<extra></extra>"))
    fig.update_layout(
        height=60 * len(z) + 220, template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Signed error by quantile — {ctx['tag']}"
                        f"{f' ({source.upper()})' if source else ''}", x=0.01),
        margin=dict(t=80, l=160))
    return fig
