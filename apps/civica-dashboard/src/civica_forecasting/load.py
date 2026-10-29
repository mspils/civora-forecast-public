"""Load a trained run plus a dataset covering only the requested wells.

    fc = load_forecaster("logs/poster/combined_weekly/mse_fused/combined/"
                         "lightning_logs/version_0", ["DK_1088", "DK_35163"],
                         data_path="dynamic_groundwater", data_end="2026-06-30")
    df = fc.predict()          # every origin, long format, metres
    fc.latest(df)              # the forecast from each well's last observation

Per-well scalers follow the training semantics, which is what the model
learned on:

* a well the run **trained on** gets the scaler fit on its train slice, read
  from the run's own data directory and cutoff -- the identical scaler;
* any other well (the run's holdouts, wells from other directories, other
  sources) is treated like a newly instrumented sensor: scaler on its whole
  available record.

Each is a pass over a handful of CSVs, so the whole load takes seconds rather
than the minutes a CustomDataModule rebuild over thousands of wells takes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from forecastlib.utils.tools import load_model_settings

from civica_forecasting.data import LocalDataset, LocalForecastDataset, resample_rule
from gwl_data import paths
from gwl_forecast.data import (
    _DK_KW,
    _GER_KW,
    _HUS_KW,
    DATASET_MODES,
    Dataset_GEMS,
    _build_combined_sources,
    _build_dk_ger_hus_sources,
    _build_dk_hus_sources,
    _build_ger_hus_sources,
    static_scaler_from_args,
)
from gwl_forecast.module import LightningModule_GEMS, predict_per_member
from gwl_forecast.evaluation import predict_dense, resolve_device

# id prefix -> (source bundle, default root) for wells from a source the run
# did not train on.
_PREFIX_SOURCES = {
    "DK_": (_DK_KW, str(paths.DK_ROOT)),
    "MW_": (_GER_KW, str(paths.GER_ROOT)),
    "HUS_": (_HUS_KW, str(paths.HUS_ROOT)),
}
_MODE_BY_CLASS = {cls.__name__: mode.removesuffix("_forecast")
                  for mode, cls in DATASET_MODES.items()}


def run_sources(args) -> list[dict]:
    """The source dicts the run trained on, rebuilt from its saved args."""
    mode = _MODE_BY_CLASS.get(str(args.data))
    if mode is None:
        raise ValueError(f"Unknown dataset class in the run's args: {args.data!r}")
    single = {"dk": (_DK_KW, "dynamic_cols_dk"),
              "ger": (_GER_KW, "dynamic_cols_ger"),
              "hus": (_HUS_KW, "dynamic_cols_hus")}
    if mode in single:
        kw, cols_attr = single[mode]
        cols = getattr(args, cols_attr, None) or getattr(args, "dynamic_cols", None)
        return [dict(kw, root_path=args.root_path, data_path=args.data_path,
                     dynamic_cols=cols)]
    builders = {"combined": _build_combined_sources,
                "dk_hus": _build_dk_hus_sources,
                "ger_hus": _build_ger_hus_sources,
                "combined_hus": _build_dk_ger_hus_sources}
    return builders[mode](args)


def _source_for(ts_id: str, sources: list[dict]) -> dict | None:
    return next((s for s in sources if ts_id.startswith(s["id_prefix"])), None)


def _csv(src: dict, ts_id: str) -> Path:
    return Path(src["root_path"]) / src["data_path"] / f"{ts_id}.csv"


def _check_columns(ts_id: str, src: dict, columns=None) -> None:
    """Fail on a missing dynamic column now: the dataset would only warn and
    build a narrower input than the model expects. *columns*: of an
    in-memory frame instead of the CSV header."""
    header = (columns if columns is not None
              else pd.read_csv(_csv(src, ts_id), index_col=0, nrows=0).columns)
    header = [(src.get("rename") or {}).get(c, c) for c in header
              if c not in (src.get("drop_cols") or ())]
    missing = [c for c in (src.get("dynamic_cols") or []) if c not in header]
    if missing:
        where = f"frame for {ts_id}" if columns is not None else str(_csv(src, ts_id))
        raise ValueError(f"{where} lacks the run's dynamic columns {missing}.")


def _check_categories(targets: list[str], foreign: dict, trained: list[dict]) -> None:
    """A foreign source's categorical statics must use only classes the run
    saw, or the joint LabelEncoder remaps the run's own classes."""
    def by_ts_id(src):
        sdf = pd.read_csv(Path(src["root_path"]) / src["static_filename"], index_col=0)
        ids = sdf[src["static_id_col"]].astype(str)
        if not ids.str.startswith(src["id_prefix"]).all():
            ids = src["id_prefix"] + sdf[src["static_id_col"]].astype(int).astype(str)
        return sdf.set_axis(pd.Index(ids.to_numpy(dtype=object)), axis=0)

    seen = pd.concat([by_ts_id(s) for s in trained])
    mine = by_ts_id(foreign)
    mine = mine[mine.index.isin(targets)]
    for col in Dataset_GEMS.CATEGORICAL_COLS:
        if col not in mine.columns or col not in seen.columns:
            continue
        new = set(mine[col].astype(str)) - set(seen[col].astype(str))
        if new:
            bad = sorted(mine.index[mine[col].astype(str).isin(new)])
            raise ValueError(
                f"{bad} carry {col} classes the run never saw: {sorted(new)}. "
                "Their static inputs cannot be encoded consistently.")


@dataclass
class Forecaster:
    """A trained model plus the dataset for its target wells."""

    model: LightningModule_GEMS
    dataset: LocalDataset | LocalForecastDataset
    run_dir: Path
    wells: list[str]
    trained_wells: list[str] = field(default_factory=list)
    new_wells: list[str] = field(default_factory=list)

    @property
    def ensemble(self) -> bool:
        return isinstance(self.dataset, LocalForecastDataset)

    def predict(self, wells=None, **kw) -> pd.DataFrame:
        """Long-format predictions in metres, indexed ``(ts_id,
        forecast_origin, member, forecast_step)``, plus the ``target_date``
        each step forecasts. ``true`` is NaN past the end of the record."""
        if self.ensemble:
            df = predict_per_member(self.model, self.dataset, wells=wells, **kw)
        else:
            df = predict_dense(self.model, self.dataset, wells=wells, **kw)
        # Issuances are snapped onto the last row on or before them, and the
        # target of step k is k rows later.
        rule = resample_rule(self.dataset.resample)
        origin = pd.to_datetime(df.index.get_level_values("forecast_origin")).normalize()
        step = df.index.get_level_values("forecast_step").to_numpy()
        if rule.startswith("W"):
            origin = origin - pd.to_timedelta(origin.dayofweek, unit="D")
            df["target_date"] = origin + pd.to_timedelta(7 * step, unit="D")
        else:
            df["target_date"] = origin + pd.to_timedelta(step, unit="D")
        return df

    def latest(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Rows of each well's most recent forecast origin."""
        df = self.predict() if df is None else df
        origin = df.index.get_level_values("forecast_origin")
        last = pd.Series(origin, index=df.index.get_level_values("ts_id")).groupby(level=0).max()
        keep = origin == last.reindex(df.index.get_level_values("ts_id")).to_numpy()
        return df[keep]


def fit_trained_scalers(run_dir, wells) -> dict:
    """The scalers a run fits for *wells* it trained on -- the scaler pass of
    ``load_forecaster`` on its own, for ``bundle.export``. Wells the run
    dropped (shorter than its min_length) are left out."""
    run_dir = Path(run_dir)
    args = load_model_settings(run_dir, "cpu")
    args.timeenc = 0 if getattr(args, "embed", "timeF") != "timeF" else 1   # as from_disk
    sources = run_sources(args)
    args.restrict_statics_to_wells = []
    args.static_scaler = static_scaler_from_args(args)
    args.dynamic_scalers = None
    args.holdout_history_days = None
    args.holdout_wells, args.data_end = [], None
    try:
        LocalDataset(args, sources=sources, flag="train", wells=list(wells),
                     size=(args.seq_len, args.label_len, args.pred_len),
                     features=args.features, target=args.target, timeenc=args.timeenc,
                     freq=args.freq, resample=getattr(args, "resample", None),
                     min_length=getattr(args, "min_length", None))
    except ValueError as e:
        if "No wells survived" not in str(e):
            raise
        return {}
    keep = set(wells)
    return {w: sc for w, sc in (args.dynamic_scalers or {}).items() if w in keep}


def load_forecaster(run_dir, wells, *, ensemble: bool = False, data_path=None,
                    data_end=None, open_horizon: bool = True, device=None,
                    forecast_dir=None, frames: dict[str, pd.DataFrame] | None = None
                    ) -> Forecaster:
    """Restore ``run_dir``'s model and build a dataset over ``wells`` only.

    Args:
        run_dir: a run folder holding ``hparams.yaml`` and ``checkpoints/``, or
            its bundle (``bundle.py``, a .zip): then the static tables and the
            trained wells' scalers come from the bundle instead of the run's
            training data, and the wells' data must come as *frames*.
        wells: ts_ids (``DK_*``, ``MW_*``, ``HUS_*``); a source the run never
            trained on is added for wells from it, after checking their
            statics and columns are compatible.
        ensemble: False gives a window at every row, with the measured weather
            as the known future (perfect foresight; climatology on the open
            horizon). True gives windows at ECMWF issuances only, one sample
            per ensemble member.
        data_path: directory (under each source root) to read the target
            wells from, e.g. ``"dynamic_groundwater"``; a dict maps id prefix
            to directory. Defaults to the run's own directories.
        data_end: last date read for inference. Defaults to the run's cutoff.
            Scalers of wells the run trained on always use the run's cutoff.
        open_horizon: append ``pred_len`` future rows so the last origin is
            the last observation.
        device: e.g. ``"cpu"``; defaults to cuda:0 when available.
        forecast_dir: ECMWF directory override (``ensemble=True`` only).
        frames: ``{ts_id: daily DataFrame}`` with the content a per-well CSV
            would have (``update.join`` builds them), used instead of any
            file for the wells being forecast -- the service passes them
            straight from the store and the Zarr weather. Wells the run
            trained on still get their scalers from the run's own files.
    """
    from civica_forecasting.bundle import is_bundle, open_bundle

    device = resolve_device(device)
    bundle = open_bundle(run_dir) if is_bundle(run_dir) else None
    run_dir = bundle.run_dir if bundle is not None else Path(run_dir)
    wells = list(dict.fromkeys(wells))
    model = LightningModule_GEMS.from_disk(run_dir, device=device)

    args = load_model_settings(run_dir, device)
    args.timeenc = model.args.timeenc
    trained_sources = run_sources(args)
    if bundle is not None:                     # the static tables travel in the bundle
        for s in trained_sources:
            s["root_path"] = bundle.roots[s["id_prefix"]]
        if frames is None:
            raise ValueError("a bundle carries no well data: pass frames=")

    # Split the targets into wells the run trained on and new ones, using the
    # run's own data directories.
    held = set(getattr(args, "holdout_wells", None) or [])
    run_wells = getattr(args, "wells", None)
    trained, new, foreign = [], [], {}
    for w in wells:
        src = _source_for(w, trained_sources)
        if src is None:
            prefix = next((p for p in _PREFIX_SOURCES if w.startswith(p)), None)
            if prefix is None:
                raise ValueError(f"{w}: unknown id prefix (expected {list(_PREFIX_SOURCES)}).")
            foreign.setdefault(prefix, []).append(w)
            new.append(w)
        elif (w in bundle.scalers if bundle is not None else
              (_csv(src, w).exists() and w not in held
               and (run_wells is None or w in run_wells))):
            trained.append(w)
        else:
            new.append(w)

    ref_cols = trained_sources[0].get("dynamic_cols")
    infer_sources = [dict(s) for s in trained_sources]
    for prefix, ids in foreign.items():
        kw, root = _PREFIX_SOURCES[prefix]
        src = dict(kw, root_path=root, data_path="dynamic", dynamic_cols=ref_cols)
        _check_categories(ids, src, trained_sources)
        infer_sources.append(src)
    # A foreign source contributes only the requested wells' static rows, so
    # the encoders stay exactly as trained (see Dataset_GEMS.__read_data__).
    args.restrict_statics_to_wells = list(foreign)
    args.static_scaler = static_scaler_from_args(args)
    if data_path is not None:
        for s in infer_sources:
            override = (data_path.get(s["id_prefix"]) if isinstance(data_path, dict)
                        else data_path)
            if override is not None:
                s["data_path"] = override
    if frames is not None:
        missing = [w for w in wells if w not in frames]
        if missing:
            raise ValueError(f"frames given, but none for {missing}")
        # A path no file lives under: keeps the per-well cache keys apart from
        # any CSV-backed dataset built on the same args.
        for s in infer_sources:
            s["data_path"] = "<frames>"

    for w in wells:
        src = _source_for(w, infer_sources)
        if frames is not None:
            _check_columns(w, src, frames[w].columns)
            continue
        if not _csv(src, w).exists():
            root = Path(src["root_path"])
            found = sorted(p.parent.name for p in root.glob(f"*/{w}.csv"))
            raise FileNotFoundError(
                f"{_csv(src, w)} not found"
                + (f"; it exists under {found} (pass data_path=)" if found else ""))
        _check_columns(w, src)

    common = dict(
        size=(args.seq_len, args.label_len, args.pred_len),
        features=args.features, target=args.target, timeenc=args.timeenc,
        freq=args.freq, resample=getattr(args, "resample", None), min_length=0,
    )
    args.dynamic_scalers = None
    args.holdout_history_days = None

    # Scaler passes, sharing args.dynamic_scalers. Train-flag instances only
    # fit scalers for holdout wells and emit no windows for them.
    if trained and bundle is not None:          # fitted at export, by the pass below
        args.dynamic_scalers = {w: bundle.scalers[w] for w in trained}
    elif trained:
        # The run's own min_length: a well it dropped as too short was never
        # trained on, so it belongs with the new wells.
        args.holdout_wells, args.data_end = [], None
        try:
            LocalDataset(args, sources=trained_sources, flag="train", wells=trained,
                         **{**common, "min_length": getattr(args, "min_length", None)})
        except ValueError as e:
            if "No wells survived" not in str(e):
                raise
            args.dynamic_scalers = None
        fitted = set(args.dynamic_scalers or {})
        new += [w for w in trained if w not in fitted]
        trained = [w for w in trained if w in fitted]
    if new:
        args.holdout_wells, args.data_end = new, data_end
        LocalDataset(args, sources=infer_sources, flag="train", wells=new, frames=frames,
                     **common)

    scaled = [w for w in wells if w in (args.dynamic_scalers or {})]
    if len(scaled) < len(wells):
        warnings.warn(f"No scaler could be fit for {sorted(set(wells) - set(scaled))} "
                      "(empty train slice or NaNs in the CSV); dropping them.",
                      stacklevel=2)
    if not scaled:
        raise ValueError("None of the requested wells could be loaded.")

    args.holdout_wells, args.data_end = new, data_end
    args.eval_full_series = True
    if ensemble:
        fc_dir = forecast_dir or getattr(args, "forecast_dir", None) or \
            str(paths.ECMWF_FORECAST_DIR)
        ds = LocalForecastDataset(args, sources=infer_sources, flag="test", wells=scaled,
                                  forecast_dir=fc_dir, open_horizon=open_horizon,
                                  frames=frames, **common)
    else:
        ds = LocalDataset(args, sources=infer_sources, flag="test", wells=scaled,
                          open_horizon=open_horizon, frames=frames, **common)

    no_windows = sorted(set(scaled) - set(ds.mw_list))
    if no_windows:
        warnings.warn(
            f"{no_windows} yield no forecast window: they need at least "
            f"seq_len={args.seq_len} rows"
            + ("" if open_horizon else f" + pred_len={args.pred_len}")
            + (" ending on an ECMWF issuance" if ensemble else "")
            + " before data_end.", stacklevel=2)
    return Forecaster(model=model, dataset=ds, run_dir=run_dir, wells=list(ds.mw_list),
                      trained_wells=[w for w in trained if w in ds.mw_list],
                      new_wells=[w for w in new if w in ds.mw_list])
