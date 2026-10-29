"""Expected long-run distributions from gwl-dist, for wells with short records.

gwl-dist (``packages/gwl-dist``, import ``civica``) estimates the long-run
distribution of a well's level from a short record plus site and climate
features. ``python -m civica report`` writes it to two files, which are all
this module reads -- the dashboard does not depend on gwl-dist or its
training stack, and a well missing from them simply has no estimate:

* ``odense_estimates.parquet``: per well the level quantiles q05..q98 (m DVR90,
  ``gwl_qNN_m``), the record ("stub") they were estimated from, the model;
* ``odense_curves.parquet``: P(water table within d of the surface) for
  d = 0..3 m in 5 cm steps -- the share of the time a threshold is crossed.

They are imported into the store (table ``longrun``), keyed by when gwl-dist
wrote them: every refresh imports files that changed, and every estimate is
kept, so a later ``report`` does not overwrite the one the past was judged
against. The dashboard shows the newest per well and reads only the store.

    python -m civica_forecasting.longrun                 # import now (also each refresh)
    python -m civica_forecasting.longrun --list          # what the store holds

Why the dashboard wants it: a record shorter than a few years has no "usual"
range for the time of year, and its own percentiles mislead. Seven months see
the seasonal but none of the interannual variation, so the record's spread is
about half the long run's and its median sits high (gwl-dist README). The
estimate is the better reference for such wells until their own record is
long enough.

Paths: ``longrun.estimates`` / ``longrun.curves`` in the service config,
default ``logs/civica_dist/``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gwl_data import paths

DEFAULT_ESTIMATES = paths.LOGS_ROOT / "civica_dist" / "odense_estimates.parquet"
DEFAULT_CURVES = paths.LOGS_ROOT / "civica_dist" / "odense_curves.parquet"


@dataclass(frozen=True)
class Estimate:
    well: str
    model: str
    stub_start: pd.Timestamp
    stub_end: pd.Timestamp
    terrain: float                  # gwl-dist's terrain level, the curve's reference
    quantiles: pd.Series            # probability (0..1) -> level (m DVR90), increasing
    curve: pd.Series | None         # depth below terrain (m) -> P(water within it)

    def level(self, q: float) -> float:
        """The level at probability *q*, interpolated between the stored quantiles."""
        return float(np.interp(q, self.quantiles.index, self.quantiles.to_numpy()))

    def percentile(self, level: float) -> tuple[float, str]:
        """(percentile 0..100, '<' / '>' / '') of *level* in the distribution;
        outside the stored quantiles it is clipped to them and flagged."""
        q, v = self.quantiles.index.to_numpy(), self.quantiles.to_numpy()
        if level < v[0]:
            return 100 * q[0], "<"
        if level > v[-1]:
            return 100 * q[-1], ">"
        return 100 * float(np.interp(level, v, q)), ""

    def cdf(self) -> pd.Series:
        """P(level <= x), index level (m DVR90) increasing: the stored
        quantiles, plus the near-surface curve where there is one
        (P(level < terrain - d) = 1 - P(within d)), which resolves the top
        of the distribution more finely than q95 / q98."""
        pts = pd.Series(self.quantiles.index.to_numpy(), index=self.quantiles.to_numpy())
        if self.curve is not None:
            near = pd.Series(1 - self.curve.to_numpy(), index=self.terrain - self.curve.index)
            pts = pd.concat([pts, near[near.index > pts.index.min()]])
        pts = pts.groupby(level=0).mean().sort_index()
        return pts.cummax()                   # one monotone curve from both sources

    def p_within(self, depth: float, terrain: float | None = None) -> float | None:
        """Long-run share of the time the water is closer than *depth* (m)
        to the surface. *terrain*: the level the depth is measured from, if
        not gwl-dist's (the store's survey can differ). None outside the
        curve (deeper than 3 m)."""
        if self.curve is None:
            return None
        d = depth - ((terrain - self.terrain) if terrain is not None else 0.0)
        grid = self.curve.index.to_numpy()
        if not grid[0] <= d <= grid[-1]:
            return None
        return float(np.interp(d, grid, self.curve.to_numpy()))



def _paths(cfg: dict | None) -> tuple[Path, Path]:
    lr = (cfg or {}).get("longrun") or {}
    return (Path(lr.get("estimates") or DEFAULT_ESTIMATES),
            Path(lr.get("curves") or DEFAULT_CURVES))


def read_files(estimates: Path, curves: Path) -> list[dict]:
    """The estimates in gwl-dist's two files as store rows (``Store.put_longrun``);
    [] if the estimates file is missing. ``written`` is the file's mtime."""
    if not estimates.exists():
        return []
    written = pd.Timestamp(estimates.stat().st_mtime, unit="s", tz="UTC")
    est = pd.read_parquet(estimates)
    if "odense_excluded" in est:            # the production model uses every well
        est = est.sort_values("odense_excluded", kind="stable")
    est = est.drop_duplicates("well")
    cur = pd.read_parquet(curves) if curves.exists() else None
    qcols = sorted((c for c in est.columns if c.startswith("gwl_q") and c.endswith("_m")),
                   key=lambda c: int(c[5:-2]))
    rows = []
    for r in est.itertuples(index=False):
        q = {str(int(c[5:-2]) / 100): float(getattr(r, c)) for c in qcols
             if pd.notna(getattr(r, c))}
        curve = None
        if cur is not None:
            c = cur[(cur.well == r.well) & (cur.model == r.model) & (cur.variant == r.variant)]
            if len(c):
                curve = json.dumps({str(float(d)): float(p)
                                    for d, p in zip(c.depth_m, c.p_within, strict=True)})
        rows.append({"ts_id": r.well, "written": written.isoformat(timespec="seconds"),
                     "model": r.model, "variant": getattr(r, "variant", None),
                     "stub_start": str(pd.Timestamp(r.stub_start).date()),
                     "stub_end": str(pd.Timestamp(r.stub_end).date()),
                     "terrain": float(r.terrain_m), "quantiles": json.dumps(q),
                     "curve": curve})
    return rows


def import_files(store, cfg: dict | None = None) -> str:
    """Import gwl-dist's files into the store if they hold estimates not
    stored yet. Returns what was done, for the refresh log."""
    est, curves = _paths(cfg)
    rows = read_files(est, curves)
    if not rows:
        return f"no estimates at {est}"
    n = store.put_longrun(rows)
    return (f"{n} new estimate(s) from {est.name} (written {rows[0]['written']})" if n
            else f"up to date ({len(rows)} well(s), written {rows[0]['written']})")


def _estimate(r) -> Estimate:
    q = json.loads(r.quantiles)
    quantiles = pd.Series(list(q.values()), index=[float(k) for k in q], dtype=float)
    quantiles = quantiles.sort_index().cummax()   # quantiles cannot cross; guard rounding
    curve = None
    if r.curve:
        c = json.loads(r.curve)
        curve = pd.Series(list(c.values()), index=[float(k) for k in c], dtype=float).sort_index()
    return Estimate(r.ts_id, r.model, pd.Timestamp(r.stub_start), pd.Timestamp(r.stub_end),
                    float(r.terrain), quantiles, curve)


def from_store(store) -> dict[str, Estimate]:
    """{well: its newest Estimate} from the store."""
    return {r.ts_id: _estimate(r) for r in store.longrun().itertuples(index=False)}


def main(argv=None) -> None:
    from civica_forecasting.service import DEFAULT_CONFIG, load_config
    from civica_forecasting.store import Store

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--list", action="store_true", help="list the stored estimates, import nothing")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg["db"])
    if a.list:
        df = store.longrun(latest_only=False)
        print(df[["ts_id", "written", "model", "stub_start", "stub_end", "imported"]]
              .to_string(index=False) if len(df) else "no estimates stored")
        return
    print(import_files(store, cfg))


if __name__ == "__main__":
    main()
