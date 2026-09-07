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


def target_context(cfg=None, case_tag: str = "dkger_weekly__matched",
                   models=("nn:mdn3",), *, targets=None,
                   exclude_odense: bool = False, refit: bool = False) -> dict:
    """A :func:`load`-shaped context for the six Odense wells.

    The targets are not in any ``predictions_*.parquet`` and never will be: they
    are the deliverable, not a fold. Their cases are built on demand, truncated
    to the deployment footprint, and scored with the *production* model -- the
    one fitted on the whole training set -- rather than with a fold model that
    happened to hold out somewhere unrelated.

    Five of the six have no record outside their stub, so their panels show only
    what the sensor saw and what the model infers from it. ``DK_28399`` is the
    exception and the reason the figure is worth drawing: it has 113 weekly
    values the model never saw, so its panel carries a real answer to compare
    against.
    """
    from civica import predict as predict_mod
    from civica.models import base

    cfg = cfg or config.load()
    targets = tuple(targets) if targets is not None else predict_mod.TARGETS
    variant = paths.pool_variant(case_tag)

    tcases = predict_mod.build_target_cases(cfg, variant, targets)
    if tcases.empty:
        raise RuntimeError("no target well had a usable record")

    ragged = batching.RaggedPool(pool.load_variant(variant, wells=list(targets)))
    batch = batching.build_batch(tcases, cfg, case_tag, ragged=ragged)

    rows = []
    for name in models:
        model = predict_mod.production_model(cfg, case_tag, name,
                                             exclude_odense=exclude_odense,
                                             refit=refit)
        scored = base.score(model, batch, cfg)
        # A well with no out-of-stub record has nothing to be scored against;
        # the knots are real, every metric is not. Blanking them here keeps a
        # NaN from being read as a number later.
        blank = scored["case_id"].map(
            tcases.set_index("case_id")["n_target"].to_dict()).fillna(0) == 0
        for col in ("crps_y", "crps_m", "nll_y", "nll_m", "pinball_q10",
                    "pinball_q50", "pinball_q90", "cover80", "cover90"):
            if col in scored:
                scored.loc[blank, col] = np.nan
        rows.append(scored)

    preds = pd.concat(rows, ignore_index=True)
    preds["split"] = "target"
    preds["variant"] = case_tag
    cols, levels = knot_levels(preds)
    return {"tag": f"{case_tag} — targets", "cfg": cfg, "preds": preds,
            "cases": tcases, "folds": None, "ragged": ragged,
            "knot_cols": cols, "knot_levels": levels,
            "default_cases": tcases["case_id"].tolist(),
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

    ``f(x) = |dq/dx|`` at the knot midpoints, then interpolated. Crude next to a
    closed-form pdf, but it is the only estimator that applies to *every* model
    here — the quantile head has no density and the empirical baselines have no
    parameters — so all the curves in one panel are constructed identically and
    remain comparable.

    The absolute value is load-bearing, not defensive. These panels are drawn in
    *depth below terrain*, which reverses the quantile sense: the highest water
    level is the smallest depth, so the quantile curve decreases and ``dq/dx``
    comes out negative. Without the modulus every model density is plotted
    upside down — which is exactly what happened until a mirrored histogram made
    the sign visible.
    """
    order = np.argsort(values)
    v, q = np.asarray(values)[order], np.asarray(levels)[order]
    keep = np.r_[True, np.diff(v) > 1e-9]
    v, q = v[keep], q[keep]
    if len(v) < 3:
        return np.zeros_like(grid)
    mid = 0.5 * (v[1:] + v[:-1])
    dens = np.abs(np.diff(q)) / np.diff(v)
    return np.interp(grid, mid, dens, left=0.0, right=0.0)


def _once(seen: set, key: str) -> bool:
    """True the first time a legend group is drawn, False after.

    Not ``k == 0``. A panel can legitimately omit a trace -- a well whose whole
    record lies inside its stub has no "actual" layer, and the KDE is skipped
    for a degenerate record -- and keying the legend to the first panel then
    drops that entry from the figure entirely, even though later panels draw it.
    """
    if key in seen:
        return False
    seen.add(key)
    return True


def _terrain(ctx: dict, case_id: int) -> float:
    return float(ctx["cases"].set_index("case_id").loc[case_id, "terrain_m"])


def _axis(as_depth: bool) -> str:
    """What the shared x axis of every panel is measuring."""
    return "depth below terrain (m)" if as_depth else "groundwater level (m)"


def exceedance(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Empirical P(depth <= d) for each d in ``grid``. The actual curve."""
    v = np.sort(np.asarray(values))
    return np.searchsorted(v, grid, side="right") / max(len(v), 1)


def pick_cases(ctx: dict, n: int = 12, *, source: str | None = None,
               order: str = "spread", model: str | None = None,
               metric: str = "skill", reference: str = "stub_empirical",
               dedupe_wells: bool = True, seed: int = 0) -> list[int]:
    """Choose which cases to show, and be explicit about the selection rule.

    ``order``
        ``spread`` walks the range evenly -- the default, because a panel of only
        good cases or only bad ones misleads in opposite directions.
        ``worst`` / ``best`` take the tails for diagnosis; ``random`` is unbiased.

    ``metric`` -- **this choice matters more than it looks.**
        ``skill``   (default) the case's CRPS relative to ``reference`` on that
                    same case. Scale-free *and* difficulty-adjusted, so "best"
                    means "where the model most beat doing nothing" rather than
                    "where the well barely moved".
        ``crps_y``  scale-free but not difficulty-adjusted.
        ``crps_m``  metres. Ranks almost independently of ``crps_y`` -- measured
                    rank correlation 0.11 -- because it is
                    ``crps_y * iqr_stub`` and ``iqr_stub`` spans 0.02 to 11.6 m
                    across the pool. Sorting by it finds flat wells, not
                    well-predicted ones. Available, but rarely what you want for
                    a panel.

    ``dedupe_wells``
        One case per well. A well contributes up to six windows and they score
        similarly, so the tails of any ranking are otherwise the same two or
        three wells repeated -- six panels showing four wells.
    """
    p = ctx["preds"]
    if "split" in p.columns:
        p = p[p["split"] == "val"]
    model = model or ("nn:mdn3" if "nn:mdn3" in ctx["models"] else
                      "nn:johnsonsu" if "nn:johnsonsu" in ctx["models"]
                      else ctx["models"][0])
    d = p[p["model"] == model].copy()
    if source:
        d = d[d["source"] == source]
    if d.empty:
        return []

    if metric == "skill":
        ref = p[p["model"] == reference].set_index("case_id")["crps_y"]
        base = ref.reindex(d["case_id"]).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            # Positive = the model beat the reference on this case.
            d["_key"] = -(1.0 - d["crps_y"].to_numpy() / base)
    else:
        d["_key"] = d[metric]
    d = d.dropna(subset=["_key"]).sort_values("_key")

    if dedupe_wells:
        d = d.drop_duplicates("well", keep="first")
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
    span = (f"{row['n_stub']:.0f}-obs stub vs {row['n_target']:.0f}-obs record"
            if row["n_target"] > 0
            else f"{row['n_stub']:.0f}-obs stub · no record outside it")
    start = pd.to_datetime(row["stub_start"])
    return f"{row['well']} · {start:%Y-%m} — {span}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def exceedance_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                    depth_max: float = 3.0, n_wells: int = 6,
                    as_depth: bool = True, **pick):
    """The `expected_vs_actual` figure, at any scale and interactive.

    One panel per case: the actual exceedance curve from the full record in
    black, each model's prediction in colour, and the stub's own curve dashed —
    so "what the sensor saw", "what the model inferred" and "what was true" are
    on one axis.

    ``as_depth=False`` plots metres of groundwater level instead. The curve
    still reads "% of time the water table is above this line", but the axis is
    each well's own datum, so panels no longer share a scale: a Danish well
    sitting at 11 m and one at 40 m have nothing in common on an absolute axis.
    Depth below terrain is the comparable view and stays the default.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # A target context has no CRPS to rank by -- five of the six wells have no
    # record outside their stub -- so it names its own panels.
    case_ids = (case_ids or ctx.get("default_cases")
                or pick_cases(ctx, n=n_wells, **pick))
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    grid = np.linspace(0, depth_max, 241) if as_depth else None

    fig = make_subplots(rows=n_rows, cols=n_cols, shared_yaxes=True,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.05)

    seen: set = set()
    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        act = actual_values(ctx, cid, as_depth=as_depth)
        stub = stub_values(ctx, cid, as_depth=as_depth)

        # In metres there is no common axis: the grid has to be the well's own
        # range, widened to whatever the models predict.
        g = grid
        if g is None:
            lo, hi = stub.min(), stub.max()
            if len(act):
                lo, hi = min(lo, act.min()), max(hi, act.max())
            for m in models:
                _, dv = predicted_curve(ctx, cid, m, as_depth=False)
                if len(dv):
                    lo, hi = min(lo, np.percentile(dv, 1)), max(hi, np.percentile(dv, 99))
            pad = 0.08 * (hi - lo + 1e-6)
            g = np.linspace(lo - pad, hi + pad, 241)

        # "Above this line" is P(depth <= d) but P(level >= x): one sense flip.
        if len(act):
            y_act = exceedance(act, g) if as_depth else 1 - exceedance(act, g)
            fig.add_trace(go.Scatter(
                x=g, y=y_act * 100,
                name="actual (full record)", legendgroup="actual", showlegend=_once(seen, "actual"),
                line=dict(color=ACTUAL, width=3.5)), row=r, col=c)
        y_stub = exceedance(stub, g) if as_depth else 1 - exceedance(stub, g)
        fig.add_trace(go.Scatter(
            x=g, y=y_stub * 100,
            name="what the sensor saw", legendgroup="stub", showlegend=_once(seen, "stub"),
            line=dict(color=MUTED, width=1.6, dash="dot")), row=r, col=c)

        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m, as_depth=as_depth)
            if len(lv) == 0:
                continue
            # Predicted curve is already a quantile function: P(level<=q)=q. In
            # depth the sense reverses; in metres it does not -- but "above this
            # line" is 1-q either way, so the expression is the same and only
            # the x values differ.
            o = np.argsort(dv)
            fig.add_trace(go.Scatter(
                x=dv[o], y=(1 - lv[o]) * 100, name=m, legendgroup=m,
                showlegend=_once(seen, m), line=dict(color=PALETTE[j % len(PALETTE)], width=2)),
                row=r, col=c)

        if not as_depth:
            fig.add_vline(x=_terrain(ctx, cid), line=dict(color=MUTED, width=1,
                                                          dash="dot"), row=r, col=c)

    fig.update_xaxes(title_text=_axis(as_depth), gridcolor=GRID,
                     **({"range": [depth_max, 0]} if as_depth else {}),
                     **({"matches": None} if not as_depth else {}))
    fig.update_yaxes(title_text="% of time above this level", range=[-2, 102],
                     gridcolor=GRID)
    fig.update_layout(
        height=300 * n_rows + 120, template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Expected vs actual distribution — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


#: Models drawn below the axis with the stub. These predict the stub's own
#: distribution rather than inferring a climatology from it, so they belong
#: with "what the sensor saw" -- and overlaying them on the inferred curves
#: invites reading a naive answer as a modelled one.
DOWNWARD_MODELS = ("stub_empirical", "stub_gaussian")


def density_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                 n_wells: int = 6, bins: int = 40, kde: bool = True,
                 mirror_stub: bool = True, down_models=DOWNWARD_MODELS,
                 as_depth: bool = True, **pick):
    """Predicted densities against what the well actually did.

    The record is a histogram (and optionally a KDE) **upwards**; the seven
    months the sensor actually saw are the same histogram **downwards**, on
    shared bins. Both are probability densities, so each integrates to one and
    the two shapes are comparable regardless of how many observations went into
    them -- 30 weekly values against 1600.

    Mirroring rather than overlaying is the point of the figure: the stub is
    typically a narrow spike inside a much wider record, and drawn on the same
    side it either disappears under the model curves or, rescaled to be visible,
    misleads about its width. Below the axis it reads directly as "this is all
    the sensor saw; everything above is inference".

    The ``stub_*`` baselines are drawn downwards too. They report the stub's own
    distribution rather than inferring anything from it, so the axis divides the
    figure by *what kind of claim is being made*: below it, what the sensor
    observed and the models that only repeat it; above it, what has actually
    been inferred. ``down_models=()`` puts them back on top.

    Model densities are the derivative of the predicted quantile curve, which is
    the only construction that works for every model here -- the quantile head
    has no density and the empirical baselines have no parameters -- so every
    curve in a panel is built the same way.

    ``as_depth=False`` switches the axis to metres of groundwater level, with
    terrain marked as a dotted line so "how close to the surface" is still
    readable. Every panel then sits on its own datum and the shapes are no
    longer comparable across wells -- which is why depth remains the default --
    but it is the right view for reading one well against its own gauge.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # A target context has no CRPS to rank by -- five of the six wells have no
    # record outside their stub -- so it names its own panels.
    case_ids = (case_ids or ctx.get("default_cases")
                or pick_cases(ctx, n=n_wells, **pick))
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.05)

    seen: set = set()
    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        act = actual_values(ctx, cid, as_depth=as_depth)
        stub = stub_values(ctx, cid, as_depth=as_depth)

        # A target well's whole record can be its stub, leaving nothing to
        # compare against. The panel is still worth drawing -- it is the
        # prediction -- so the range comes from the stub and the model curves
        # instead, and the "actual" layers are simply omitted.
        has_act = len(act) > 0
        lo, hi = (np.percentile(act, [0.2, 99.8]) if has_act
                  else (stub.min(), stub.max()))
        lo, hi = min(lo, stub.min()), max(hi, stub.max())
        for m in models:
            _, dv = predicted_curve(ctx, cid, m, as_depth=as_depth)
            if len(dv):
                lo, hi = min(lo, np.percentile(dv, 2)), max(hi, np.percentile(dv, 98))
        pad = 0.15 * (hi - lo + 1e-6)
        edges = np.linspace(lo - pad, hi + pad, bins + 1)
        centres = 0.5 * (edges[1:] + edges[:-1])
        width = float(edges[1] - edges[0])
        grid = np.linspace(edges[0], edges[-1], 300)

        if has_act:
            dens_act, _ = np.histogram(act, bins=edges, density=True)
            fig.add_trace(go.Bar(
                x=centres, y=dens_act, width=width, name="actual (full record)",
                legendgroup="actual", showlegend=_once(seen, "actual"),
                marker=dict(color=ACTUAL, opacity=0.18),
                hovertemplate="%{x:.2f} m<br>density %{y:.2f}<extra></extra>"),
                row=r, col=c)

        if mirror_stub:
            dens_stub, _ = np.histogram(stub, bins=edges, density=True)
            fig.add_trace(go.Bar(
                x=centres, y=-dens_stub, width=width,
                name="what the sensor saw", legendgroup="stub", showlegend=_once(seen, "stub"),
                marker=dict(color=MUTED, opacity=0.55),
                hovertemplate="%{x:.2f} m<br>density %{customdata:.2f}"
                              "<extra></extra>",
                customdata=dens_stub), row=r, col=c)
            fig.add_hline(y=0, line=dict(color=MUTED, width=1), row=r, col=c)
        else:
            fig.add_trace(go.Scatter(
                x=stub, y=np.zeros_like(stub), mode="markers",
                name="what the sensor saw", legendgroup="stub", showlegend=_once(seen, "stub"),
                marker=dict(color=MUTED, symbol="line-ns-open", size=8)),
                row=r, col=c)

        if kde:
            try:
                from scipy.stats import gaussian_kde
                if has_act:
                    fig.add_trace(go.Scatter(
                        x=grid, y=gaussian_kde(act)(grid), name="actual KDE",
                        legendgroup="kde", showlegend=_once(seen, "kde"),
                        line=dict(color=ACTUAL, width=3)), row=r, col=c)
                if mirror_stub and len(np.unique(stub)) > 2:
                    fig.add_trace(go.Scatter(
                        x=grid, y=-gaussian_kde(stub)(grid), name="stub KDE",
                        legendgroup="stubkde", showlegend=_once(seen, "stubkde"),
                        line=dict(color=MUTED, width=2, dash="dot")), row=r, col=c)
            except Exception:                       # singular / degenerate record
                pass

        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m, as_depth=as_depth)
            if len(lv) == 0:
                continue
            d = density_from_quantiles(lv, dv, grid)
            down = m in down_models
            fig.add_trace(go.Scatter(
                x=grid, y=-d if down else d, name=m,
                legendgroup=m, showlegend=_once(seen, m),
                line=dict(color=PALETTE[j % len(PALETTE)], width=2,
                          dash="dash" if down else "solid"),
                customdata=d,
                hovertemplate="%{x:.2f} m<br>density %{customdata:.2f}"
                              "<extra>" + m + "</extra>"), row=r, col=c)

        if not as_depth:
            fig.add_vline(x=_terrain(ctx, cid), line=dict(color=MUTED, width=1,
                                                          dash="dot"), row=r, col=c)

    fig.update_xaxes(title_text=_axis(as_depth), gridcolor=GRID)
    fig.update_yaxes(title_text="density   (observed ↓ / inferred ↑)", gridcolor=GRID,
                     zeroline=True, zerolinecolor=MUTED)
    fig.update_layout(
        height=320 * n_rows + 120, template="plotly_white", barmode="overlay",
        bargap=0, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Predicted density vs actual record — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


def quantile_grid(ctx: dict, case_ids=None, models=None, *, n_cols: int = 3,
                  n_wells: int = 6, as_depth: bool = True, **pick):
    """Predicted against actual quantiles. Off the diagonal is the error.

    ``as_depth=False`` plots metres of groundwater level. The scatter is
    unchanged in substance -- both axes shift by the same terrain constant and
    flip sign -- so the diagonal still means "right" and the sign of a departure
    is what reverses.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    # A target context has no CRPS to rank by -- five of the six wells have no
    # record outside their stub -- so it names its own panels.
    case_ids = (case_ids or ctx.get("default_cases")
                or pick_cases(ctx, n=n_wells, **pick))
    models = models or ctx["models"]
    n_rows = int(np.ceil(len(case_ids) / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols,
                        subplot_titles=[_title(ctx, c) for c in case_ids],
                        vertical_spacing=0.13 / max(n_rows - 1, 1) * 2,
                        horizontal_spacing=0.06)

    seen: set = set()
    for k, cid in enumerate(case_ids):
        r, c = divmod(k, n_cols)
        r += 1; c += 1
        act = actual_values(ctx, cid, as_depth=as_depth)
        if len(act) == 0:
            continue                    # nothing outside the stub to compare to
        truth = np.quantile(act, ctx["knot_levels"])
        lim = [min(truth), max(truth)]
        fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="perfect",
                                 legendgroup="ref", showlegend=_once(seen, "ref"),
                                 line=dict(color=MUTED, width=1.4, dash="dash")),
                      row=r, col=c)
        for j, m in enumerate(models):
            lv, dv = predicted_curve(ctx, cid, m, as_depth=as_depth)
            if len(lv) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=truth, y=dv, mode="lines+markers", name=m, legendgroup=m,
                showlegend=_once(seen, m), line=dict(color=PALETTE[j % len(PALETTE)], width=2),
                marker=dict(size=5),
                customdata=lv,
                hovertemplate="q%{customdata:.3f}<br>actual %{x:.2f} m"
                              "<br>predicted %{y:.2f} m<extra></extra>"), row=r, col=c)

    kind = "depth" if as_depth else "level"
    fig.update_xaxes(title_text=f"actual {kind} (m)", gridcolor=GRID)
    fig.update_yaxes(title_text=f"predicted {kind} (m)", gridcolor=GRID)
    fig.update_layout(
        height=300 * n_rows + 120, template="plotly_white",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Predicted vs actual quantiles — {ctx['tag']}", x=0.01),
        legend=dict(orientation="h", y=-0.12 / max(n_rows, 1), x=0),
        margin=dict(t=90, b=80))
    return fig


def browser(ctx: dict, case_ids=None, models=None, *, n_wells: int = 60,
            as_depth: bool = True, **pick):
    """A dropdown over wells, three views side by side. For browsing many wells.

    Uses ipywidgets so each well is drawn on demand — a pre-built plotly figure
    with every well's traces stacked and toggled would carry
    ``n_wells x n_models x 3`` traces and get slow past a few dozen.
    """
    import ipywidgets as widgets
    from IPython.display import display

    # A target context has no CRPS to rank by -- five of the six wells have no
    # record outside their stub -- so it names its own panels.
    case_ids = (case_ids or ctx.get("default_cases")
                or pick_cases(ctx, n=n_wells, **pick))
    models = models or ctx["models"]
    labels = {cid: _title(ctx, cid) for cid in case_ids}

    picker = widgets.Dropdown(options=[(labels[c], c) for c in case_ids],
                              description="well:", layout=widgets.Layout(width="520px"))
    view = widgets.ToggleButtons(options=["exceedance", "density", "quantile"],
                                 value="exceedance")
    units = widgets.ToggleButtons(options=[("depth below terrain", True),
                                           ("groundwater level", False)],
                                  value=as_depth)
    chooser = widgets.SelectMultiple(options=models, value=tuple(models),
                                     description="models:", rows=min(len(models), 8),
                                     layout=widgets.Layout(width="360px"))
    out = widgets.Output()

    def redraw(*_):
        with out:
            out.clear_output(wait=True)
            fn = {"exceedance": exceedance_grid, "density": density_grid,
                  "quantile": quantile_grid}[view.value]
            fig = fn(ctx, case_ids=[picker.value], models=list(chooser.value),
                     n_cols=1, as_depth=units.value)
            fig.update_layout(height=520)
            fig.show()

    for w in (picker, view, units, chooser):
        w.observe(redraw, names="value")
    redraw()
    display(widgets.VBox([widgets.HBox([picker, view]), units, chooser, out]))
    return picker


def feature_scatter(cfg=None, case_tag: str = "dkger_weekly__matched", wells=None, *,
                    normalise: str = "robust", varying_only: bool = True,
                    show_pool: bool = True):
    """Where the target wells sit in feature space, against the training pool.

    One column per feature, one colour per well. Raw values cannot share an axis
    -- ``f_duration_days`` is ~210 and ``f_aspect_sin`` is in [-1, 1] -- so the
    default normalises each feature by the *training pool's* median and IQR.
    That is deliberately not a min-max over the six wells, which would stretch a
    millimetre of disagreement to the full height of the plot and say nothing
    about whether the value is unusual.

    Normalised this way the y axis has a meaning worth reading: 0 is a typical
    training well, +-1 is one interquartile range away, and a point outside the
    shaded band is a well the model has little support for. That is the question
    a target-well feature plot should answer -- is this prediction interpolation
    or extrapolation?

    ``normalise`` is ``"robust"`` (median/IQR), ``"z"`` (mean/sd), ``"minmax"``
    (across the shown wells only -- relative ordering, no support information),
    or ``"none"``.
    """
    import plotly.graph_objects as go

    from civica import predict as predict_mod

    cfg = cfg or config.load()
    variant = paths.pool_variant(case_tag)
    wells = tuple(wells) if wells is not None else predict_mod.TARGETS

    tcases = predict_mod.build_target_cases(cfg, variant, wells)
    xt = cases_mod.design_matrix(tcases, cfg=cfg)[0].set_index(tcases["well"].to_numpy())
    pool_cases = cases_mod.load(case_tag)[0]
    xp = cases_mod.design_matrix(pool_cases, cfg=cfg)[0]

    cols = list(xt.columns)
    if varying_only:
        cols = [c for c in cols if xt[c].nunique() > 1]
    xt, xp = xt[cols], xp[cols]

    if normalise == "robust":
        centre = xp.median()
        scale = (xp.quantile(0.75) - xp.quantile(0.25)).replace(0, np.nan)
        unit, band = "training-pool IQR from the pool median", (0.75, 0.25)
    elif normalise == "z":
        centre, scale = xp.mean(), xp.std().replace(0, np.nan)
        unit, band = "training-pool SD from the pool mean", None
    elif normalise == "minmax":
        centre = xt.min()
        scale = (xt.max() - xt.min()).replace(0, np.nan)
        unit, band, show_pool = "min-max across the shown wells only", None, False
    elif normalise == "none":
        centre, scale = 0.0, 1.0
        unit, band, show_pool = "raw feature units (axes are not comparable)", None, False
    else:
        raise ValueError(f"unknown normalise={normalise!r}")

    zt = (xt - centre) / scale
    fig = go.Figure()

    if show_pool:
        # What the model has support for. Drawn first, so the wells sit on top.
        zp = (xp - centre) / scale
        for lo, hi, shade, label in ((0.25, 0.75, 0.10, "pool 25-75%"),
                                     (0.05, 0.95, 0.05, "pool 5-95%")):
            fig.add_trace(go.Scatter(
                x=list(cols) + list(cols)[::-1],
                y=list(zp.quantile(hi)) + list(zp.quantile(lo))[::-1],
                fill="toself", mode="lines", name=label,
                line=dict(width=0), fillcolor=f"rgba(138,137,133,{shade})",
                hoverinfo="skip"), )

    # The install month, in the legend. Several features -- the antecedent
    # anomalies above all -- are functions of *when* the sensor went in, not
    # where, so two wells 300 m apart installed six years apart belong to
    # different climatic eras and the plot is unreadable without the date.
    starts = dict(zip(tcases["well"], pd.to_datetime(tcases["stub_start"])))
    for j, well in enumerate(zt.index):
        label = f"{well} · {starts[well]:%Y-%m}" if well in starts else str(well)
        fig.add_trace(go.Scatter(
            x=cols, y=zt.loc[well], mode="markers", name=label,
            marker=dict(color=PALETTE[j % len(PALETTE)], size=10, opacity=0.85,
                        line=dict(width=1, color=SURFACE)),
            customdata=xt.loc[well],
            hovertemplate="%{x}<br>raw %{customdata:.3f}"
                          "<br>normalised %{y:+.2f}<extra>" + label + "</extra>"))

    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_xaxes(tickangle=-40, gridcolor=GRID)
    fig.update_yaxes(title_text=unit, gridcolor=GRID, zeroline=False)
    fig.update_layout(
        height=560, template="plotly_white", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        title=dict(text=f"Target wells in feature space — {len(cols)} varying features, "
                        f"{case_tag}", x=0.01),
        legend=dict(orientation="h", y=-0.32, x=0), margin=dict(t=70, b=150))
    return fig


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
