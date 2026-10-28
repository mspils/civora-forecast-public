import glob
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from forecastlib.utils.timefeatures import (
    get_data_stamp,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset
from tqdm import tqdm

# PROJ must open its database before eccodes or the netCDF/HDF5 libraries are
# loaded into the process: afterwards the next coordinate transform fails ("no
# database context") or the process crashes (checked: eccodes-then-PROJ and
# netCDF-read-then-PROJ crash, PROJ-first works, Zarr reads are unaffected).
# The German source's EPSG:3035 coordinates are transformed in every dataset
# build, so open it here, once, before anything else can load those libraries.
from pyproj import Transformer as _Transformer

_Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

#in both sets, and look reasonable
COLS_REAL = ["DTM20_SL", "DTM20_AS", "DTM20_TRI","DTM20_CI",
 'EU_MOHP_SD_1',
 'EU_MOHP_SD_2',
 'EU_MOHP_SD_3',
  'Elevation',
 'GWN1000_GR',

]

COLS_CAT = [
    'CLC_00','CLC_06','CLC_12','CLC_18','CLC_90',
  'HUEK250_CT',
 'HUEK250_DC',
 'HUEK250_GC',
 'HUEK250_RT',
   #'PreState',
  'HYRAUM_MHD',
 'HYSOG_SG',
]

#in both sets, but obviously wrong
INCORRECT_COLS = ["DTM20_GC", "DTM20_PLC", "DTM20_PRC","DTM20_FA","DTM20_MRI"]





# Could not calculate or did not try
UNAVAILABLE_COLS = [
                "BUEK1000_RSA", #Soil map germany
                'EU_MOHP_DSD_1', #the following are some kind of distance metric, could not replicate in Python
                'EU_MOHP_DSD_2',
                'EU_MOHP_DSD_3',
                'EU_MOHP_LP_1',
                'EU_MOHP_LP_2',
                'EU_MOHP_LP_3',
                "HYRAUM_HD",#hydogeological unit, unavailable
                "AquiferMed", #aquifer media, unavailable, probably all Porous or PorousAndFractured
                "HUEK250_HU", #hydrological unit, unavailable, basically the same as HYRAUM_HD
                "HUEK250_K", # hydraulic conductivity #TODO see if i can find this
                "SWR_PR", # mean anual rate of percolation from soil #TODO see if i can find this
                "MUNDIALIS_LU", "HUMUS1000_OC", "GMK1000_GU", "DTM20_FD", "DTM20_TPI",
                ]


#not used in original
DROPPED_COLS =[
                "MW_ID",
                "Proj_ID",
                "Operator",
                "Depth",
                "UpFilter",
                "LoFilter",
                "ScrLength",
                "PreState",  #'Pumping',
                "Easting (EPSG:3035)",
                "Northing (EPSG:3035)",
            ]


def random_holdout_wells(
    static_filename,
    *,
    n=None,
    fraction=None,
    static_id_col="ts_id",
    id_prefix="DK_",
    root_path=None,
    data_path="dynamic",
    seed=42,
):
    """Return a random subset of canonical ts_ids from a static-features CSV.

    Convenience for populating yaml's ``holdout_wells:`` without listing
    ids by hand. ``static_id_col`` / ``id_prefix`` follow the same
    convention :class:`Dataset_GEMS` uses, so the returned ts_ids match
    the file names in the dynamic directory.

    Exactly one of ``n`` (absolute count) or ``fraction`` (0 < f <= 1) must
    be passed. The split is deterministic for a given ``seed``.

    Example - reserve 5% of DK wells and 5% of GER wells for test::

        from dataset import random_holdout_wells
        dk_holdout = random_holdout_wells(
            "static/static_features_dk.csv",
            fraction=0.05,
            root_path="dataset/denmark_data",
        )
        ger_holdout = random_holdout_wells(
            "static/static_features_MW_1toMW_3207.csv",
            fraction=0.05,
            static_id_col="MW_ID", id_prefix="MW_",
            root_path="dataset/GEMS-GER_data",
        )
        args.holdout_wells = dk_holdout + ger_holdout
    """
    if (n is None) == (fraction is None):
        raise ValueError("specify exactly one of `n` or `fraction`")
    path = Path(root_path) / static_filename if root_path else Path(static_filename)
    sdf = pd.read_csv(path, index_col=0)
    ids = sdf[static_id_col].astype(str)
    if not ids.str.startswith(id_prefix).all():
        ids = id_prefix + sdf[static_id_col].astype(int).astype(str)
    ids = ids.tolist()
    # The static CSV also lists wells whose dynamic series was discarded
    # during download (too short), so no per-well CSV exists. Sample only
    # from wells with an actual data file - otherwise a 10% fraction
    # nominally holds out N wells but most of them can never be evaluated.
    dyn_dir = Path(root_path) / data_path if root_path else Path(data_path)
    have_file = {p.stem for p in dyn_dir.glob(f"{id_prefix}*.csv")}
    n_listed = len(ids)
    ids = [t for t in ids if t in have_file]
    if len(ids) < n_listed:
        print(f"[random_holdout_wells] sampling from {len(ids)}/{n_listed} wells "
              f"in {path.name} that have a file in {dyn_dir}/")
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        n = max(1, int(round(fraction * len(ids))))
    n = min(int(n), len(ids))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.asarray(ids), size=n, replace=False)
    return sorted(chosen.tolist())


# Weather variables that can be forecast: key -> (data column, ECMWF file
# stem). The order is the column order in the data -- evaporation first, as in
# every run trained before forecast_vars existed.
FORECAST_VARS = {
    "evap":   ("evaporation_pred", "evaporation"),
    "precip": ("precipitation_pred", "total_precipitation"),
}


def static_scaler_from_args(args) -> StandardScaler:
    """The static scaler a trained run used, recovered from its saved args.

    ``args.scaler`` (pickled into hparams.yaml) is the combined scaler whose
    dynamic block is an identity (see lightning_module's docstring); its
    ``static_pos`` entries are exactly the fitted static scaler. Assign the
    result to ``args.static_scaler`` to make a rebuilt dataset reuse it.
    """
    pos = list(args.static_pos)
    sc = StandardScaler()
    sc.mean_ = np.asarray(args.scaler.mean_, dtype=float)[pos]
    sc.scale_ = np.asarray(args.scaler.scale_, dtype=float)[pos]
    sc.var_ = sc.scale_ ** 2
    sc.n_features_in_ = len(pos)
    return sc


class Dataset_GEMS(Dataset):
    """Single-source dataset for gems-dk (DK_*.csv) or gems-ger (MW_*.csv).

    - ``STATIC_COLS`` lists the static columns to keep; any extras present
      in only one source (Easting/Northing, BUEK1000_RSA, ...) are
      silently dropped. ``INCORRECT_COLS`` are excluded.
    - Adds ``evaporation_pred`` and ``precipitation_pred`` columns filled
      with the corresponding measured values shifted by
      ``ext_forecast_length`` steps (perfect-foresight baseline).

    For real ECMWF forecasts use :class:`Dataset_GEMS_Forecast`. For joint
    training across DK and GER use :class:`Dataset_GEMS_Combined`, which
    fits the categorical encoders and the static scaler on the union of
    both sources so encoded integers stay consistent across mixed batches.
    """

    # Real-valued + categorical static columns present (and trustworthy)
    # in either source, minus the INCORRECT_COLS entries flagged at the
    # top of the file. Subclasses inherit unchanged.
    STATIC_COLS = [c for c in (COLS_REAL + COLS_CAT) if c not in INCORRECT_COLS]
    CATEGORICAL_COLS = [c for c in COLS_CAT if c not in INCORRECT_COLS]

    # Per-source kwargs that end up packaged into each entry of
    # ``self._sources``. The list lives at the class level so subclasses
    # (Dataset_GEMS_Combined) can introspect/extend it.
    _SOURCE_KEYS = (
        "root_path", "data_path",
        "static_filename", "static_id_col", "id_prefix",
        "file_pattern",
        "evap_col", "precip_col",
        "coord_cols", "coord_crs",
        "accumulated_cols", "dynamic_cols", "drop_cols",
    )

    def __init__(
        self,
        args,
        root_path=None,
        data_path=None,
        flag="train",
        size=(144, 48, 48),
        features="MS",
        target="GWL",
        timeenc=0,
        freq="D",
        static_filename="static/static_features_dk.csv",
        static_id_col="ts_id",
        id_prefix="DK_",
        file_pattern="DK_*.csv",
        evap_col="evaporation_sum",
        precip_col="total_precipitation_sum",
        ext_forecast_length=None,
        coord_cols=("lon", "lat"),
        coord_crs="EPSG:4326",
        dynamic_cols=None,
        drop_cols=None,
        resample=None,
        accumulated_cols=None,
        rename=None,
        unit_scale=None,
        wells=None,
        min_length=None,
        sources=None,
    ) -> None:
        self.args = args
        if size is None:
            self.seq_len, self.label_len, self.pred_len = 144, 48, 48
        else:
            self.seq_len, self.label_len, self.pred_len = size

        assert flag in ["train", "val", "test"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]
        self._flag = flag
        self.train_ratio = getattr(args, "train_ratio", 0.7)
        self.val_ratio = getattr(args, "val_ratio", 0.2)
        # Optional absolute date boundaries (yaml: train_end / test_start).
        # When ``train_end`` is set, everything with date <= train_end goes
        # to train. When ``test_start`` is set, everything with date >=
        # test_start goes to test. Either can be combined with the ratio
        # knobs (which fill in the missing boundary).
        self.train_end = getattr(args, "train_end", None)
        if self.train_end is not None:
            self.train_end = pd.to_datetime(self.train_end)
        self.test_start = getattr(args, "test_start", None)
        if self.test_start is not None:
            self.test_start = pd.to_datetime(self.test_start)
        # Wells reserved for the test split: their full time series ends up
        # in test; they contribute their per-well scaler (fit during the
        # train pass) but produce no train/val windows. Useful when test
        # should evaluate generalisation to held-out locations.
        holdout = getattr(args, "holdout_wells", None)
        self.holdout_wells = set(holdout) if holdout else set()
        # Honest "newly-installed sensor" simulation for held-out wells.
        # When set, a held-out well's per-well scaler is fit on only its
        # first ``holdout_history_days`` rows and its test forecast origins
        # are restricted so the encoder window ends within those rows -
        # i.e. a sensor installed N days ago, predicting into the well's
        # later (still-observed) GWL. ``None`` keeps the original behaviour
        # (scaler + windows over the full series), so this is a no-op unless
        # the yaml/args set it.
        self.holdout_history_days = getattr(args, "holdout_history_days", None)
        if self.holdout_history_days is not None:
            self.holdout_history_days = int(self.holdout_history_days)
        # Evaluation over the WHOLE record: when set, the test split keeps
        # every well's full series (like holdout wells already do) instead of
        # the last chronological slice. Forecast origins then span all years -
        # the substrate for a continuous multi-year expected-GWL estimate.
        # Deliberately leaky (test windows overlap the training period and the
        # train-slice scalers), so use it for inference/exploration, not for
        # reporting test skill. Holdout wells keep their holdout semantics
        # (incl. the optional holdout_history_days cap).
        self.eval_full_series = bool(getattr(args, "eval_full_series", False))
        # Static-feature ablation (yaml: exclude_static_cols). Drops the named
        # columns from this INSTANCE's STATIC_COLS / CATEGORICAL_COLS (the
        # class attributes stay untouched, so parallel datasets with different
        # exclusions don't interfere; the static cache key includes
        # STATIC_COLS, so cached frames can't leak across variants either).
        # The model input shrinks accordingly via infer_args.
        exclude_static = getattr(args, "exclude_static_cols", None)
        if exclude_static:
            exclude_static = set(exclude_static)
            unknown = exclude_static - set(self.STATIC_COLS)
            if unknown:
                warnings.warn(
                    f"exclude_static_cols entries not in STATIC_COLS: {sorted(unknown)}"
                )
            self.STATIC_COLS = [c for c in self.STATIC_COLS if c not in exclude_static]
            self.CATEGORICAL_COLS = [c for c in self.CATEGORICAL_COLS if c not in exclude_static]
        # Static-feature EXTENSION (yaml: extra_static_cols /
        # extra_static_cat_cols). The mirror of the exclusion above, and the
        # only way to ask the opposite question. STATIC_COLS is deliberately
        # the INTERSECTION that GER, DK and Husum all carry -- it is exactly
        # Husum's 20 usable columns -- so "train on everything GER actually
        # has" cannot be expressed by removing anything. Two lists rather than
        # one because the code cannot tell a categorical from a numeric column
        # by dtype alone: HYRAUM_HD and HUEK250_K read as integers but are map
        # unit codes, while Depth is genuinely continuous.
        extra = list(getattr(args, "extra_static_cols", None) or [])
        extra_cat = list(getattr(args, "extra_static_cat_cols", None) or [])
        if extra or extra_cat:
            known = set(self.STATIC_COLS)
            self.STATIC_COLS = self.STATIC_COLS + [
                c for c in [*extra, *extra_cat] if c not in known
            ]
            seen_cat = set(self.CATEGORICAL_COLS)
            self.CATEGORICAL_COLS = self.CATEGORICAL_COLS + [
                c for c in extra_cat if c not in seen_cat
            ]
        # When True, the two forecast columns (evaporation_pred /
        # precipitation_pred) are split out of seq_x and concatenated
        # onto seq_x_mark / seq_y_mark instead -- i.e. treated as
        # known-in-advance covariates rather than observed past values.
        # The per-well scaler still fits them; they just live in a
        # separate ``data_forecast`` tensor that __getitem__ folds into
        # x_mark. ``args.known_len_extra`` is set to 2 in this mode so
        # downstream models can size their known-feature embeddings.
        self.forecast_in_mark = bool(getattr(args, "forecast_in_mark", False))
        # When False, the ``evaporation_pred`` / ``precipitation_pred``
        # columns are not added at all and the dataset returns purely
        # measured dynamic features. Use this to train baselines that
        # don't condition on any forecast (synthetic or real). Implies
        # forecast_in_mark is also a no-op.
        self.use_forecasts = bool(getattr(args, "use_forecasts", True))
        # WHICH weather variables are forecast (yaml: forecast_vars), a subset
        # of FORECAST_VARS, always laid out in that order. The default, both,
        # is the layout every existing run trained with. ["precip"] makes a
        # model whose only known-future weather is precipitation -- the one a
        # forecast source without evaporation (ECMWF's open-data ensemble)
        # can drive.
        requested = list(getattr(args, "forecast_vars", None) or FORECAST_VARS)
        unknown = set(requested) - set(FORECAST_VARS)
        if unknown or not requested:
            raise ValueError(f"forecast_vars must be a non-empty subset of "
                             f"{list(FORECAST_VARS)}; got {requested}")
        self.forecast_vars = [v for v in FORECAST_VARS if v in requested]
        # The forecast columns in the data; none without use_forecasts.
        self._fc_cols = ([FORECAST_VARS[v][0] for v in self.forecast_vars]
                         if self.use_forecasts else [])
        self._n_fc = len(self._fc_cols)
        # Convenience: the only places that split forecast cols out of
        # seq_x are gated on this. With use_forecasts=False there are no
        # forecast cols at all, so forecast_in_mark is silently ignored.
        self._mark_forecast_cols = self.forecast_in_mark and self.use_forecasts

        # With shift-mode forecasts living in seq_x (forecast_in_mark=False),
        # the encoder rows carry the horizon's weather via the shift-by-
        # ext_forecast_length columns. When seq_len < pred_len the window is
        # too short to hold measured values for the whole horizon: the tail
        # degrades to the same-day fillna values, and in Dataset_GEMS_Forecast
        # every ensemble member overwrites the same truncated rows, collapsing
        # the ensemble to ZERO spread. forecast_in_mark=True is unaffected -
        # the forecast columns then ride on x_mark, which always spans the
        # full horizon.
        if (self.use_forecasts and not self.forecast_in_mark
                and self.seq_len < self.pred_len):
            warnings.warn(
                "seq_len < pred_len with shift-mode forecasts in seq_x: the "
                "encoder window cannot contain measured future weather for the "
                "whole horizon, and real-forecast ensembles collapse to zero "
                "spread. Use forecast_in_mark: true for short encoders.",
                stacklevel=2,
            )

        if self.set_type == 0:
            # In combined mode (Dataset_GEMS_Combined), the DK sub-dataset
            # has already populated args.dynamic_scalers with DK_* keys.
            # Share that dict so the GER sub-dataset's MW_* keys accumulate
            # into the same one and val/test can look up either source.
            existing = getattr(args, "dynamic_scalers", None)
            self.dynamic_scalers = existing if existing is not None else {}
        else:
            self.dynamic_scalers = args.dynamic_scalers

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq

        # Globally-shared params (apply to every source). ext_forecast_length
        # also flows via ``args`` to match the train_end / test_start /
        # holdout_wells / forecast_in_mark pattern - the kwarg wins when
        # explicitly passed, otherwise we fall back to the attribute.
        if ext_forecast_length is None:
            ext_forecast_length = getattr(args, "ext_forecast_length", 7)
        self.ext_forecast_length = int(ext_forecast_length)
        self.resample = resample
        self.wells = list(wells) if wells is not None else None
        # Minimum post-resample length for a well to be kept. Counted in
        # resample units (days for daily, weeks for weekly). If left as
        # None, default to "enough rows so every split (train / val / test)
        # produces at least one full seq+pred window": one window needs
        # seq_len + pred_len rows, so the smallest split must hold that
        # many - i.e. total >= (seq_len + pred_len) / smallest_ratio.
        if min_length is None:
            test_ratio = max(0.0, 1.0 - self.train_ratio - self.val_ratio)
            ratios = [self.train_ratio, self.val_ratio, test_ratio]
            smallest = min(r for r in ratios if r > 0)
            import math
            self.min_length = math.ceil((self.seq_len + self.pred_len) / smallest)
        else:
            self.min_length = int(min_length)

        # Build per-source configs. Two modes:
        # * ``sources=None`` (single-source) - pack the per-attr kwargs into
        #   one source dict;
        # * ``sources=[{...}, {...}]`` (multi-source) - use each dict verbatim
        #   (Dataset_GEMS_Combined takes this path).
        # Categorical encoders and the static scaler are fit on the union of
        # all sources in __read_data__, so encoded integers (e.g. HUEK250_RT
        # = "S" -> 3) stay consistent across mixed batches.
        if sources is None:
            sources = [{
                "root_path": root_path,
                "data_path": data_path,
                "static_filename": static_filename,
                "static_id_col": static_id_col,
                "id_prefix": id_prefix,
                "file_pattern": file_pattern,
                "evap_col": evap_col,
                "precip_col": precip_col,
                "coord_cols": coord_cols,
                "coord_crs": coord_crs,
                "accumulated_cols": accumulated_cols,
                "dynamic_cols": dynamic_cols,
                "drop_cols": drop_cols,
                "rename": rename,
                "unit_scale": unit_scale,
            }]
        self._sources = [self._normalize_source(s) for s in sources]

        self.diff = getattr(args, "diff", False)
        # Last date read from every dynamic CSV. The default is the cutoff all
        # trained runs saw (weather data ran out there); inference on newer
        # records overrides it via args.data_end.
        self.data_end = getattr(args, "data_end", None) or "2026-04-30"
        # Column order of data_x, recorded while the wells are read so the
        # scaling loop can address columns by NAME instead of by position.
        self._data_cols: list[str] | None = None
        self._init_extra()
        self.__read_data__()

        if self.set_type == 0:
            args.dynamic_scalers = self.dynamic_scalers

        if not self.dynamic_scalers:
            raise ValueError(
                f"No wells survived loading (flag={self._flag}). Likely the "
                f"min_length={self.min_length} filter dropped all of them; "
                f"lower it (or pass min_length=0) and inspect the dropped-wells "
                f"summary printed above."
            )
        self.scaler = StandardScaler()
        n_dynamic_total = next(iter(self.dynamic_scalers.values())).mean_.shape[0]
        # The forecast cols live in data_forecast / x_mark when
        # forecast_in_mark is set; with use_forecasts=False they don't
        # exist at all - either way they don't appear in seq_x.
        n_dynamic_seq_x = n_dynamic_total - (self._n_fc if self._mark_forecast_cols else 0)
        n_static = self.scaler_static.mean_.shape[0]
        self.scaler.mean_ = np.concat([np.zeros(n_dynamic_seq_x), self.scaler_static.mean_])
        self.scaler.scale_ = np.concat([np.ones(n_dynamic_seq_x), self.scaler_static.scale_])

        # Expose the feature-index layout for models that need it (e.g. the
        # TemporalFusionTransformer's TFTEmbedding). __getitem__ concats
        # [dynamic, static] along the last axis, so observed sits at the
        # front and static at the back.
        self.observed_pos = list(range(n_dynamic_seq_x))
        self.static_pos = list(range(n_dynamic_seq_x, n_dynamic_seq_x + n_static))
        args.observed_pos = self.observed_pos
        args.static_pos = self.static_pos
        # Hint for models that size their known-feature embeddings off
        # ``get_known_len(embed, freq) + known_len_extra``: in
        # forecast_in_mark mode there is one additional known feature per
        # forecast column (evap_pred / precip_pred) appended to x_mark.
        args.known_len_extra = self._n_fc if self._mark_forecast_cols else 0

    # Subclass hook: set up extra state before __read_data__ runs.
    def _init_extra(self) -> None:
        return

    @classmethod
    def _normalize_source(cls, src: dict) -> dict:
        """Fill in defaults and coerce types for one source-config dict.

        ``rename`` (optional) is a {source_col: canonical_col} dict applied
        to the dynamic CSV right after it's read. Use it in multi-source
        training so DK's ``2m_temperature_max`` and GER's ``HYRAS_tasmax``
        end up at the same position with the same column name. After the
        rename, ``accumulated_cols`` / ``evap_col`` / ``precip_col`` /
        ``dynamic_cols`` should all refer to the CANONICAL names.
        """
        if src.get("root_path") is None or src.get("data_path") is None:
            raise ValueError(f"source missing root_path / data_path: {src}")
        out = dict(src)
        out.setdefault("static_filename", "static/static_features_dk.csv")
        out.setdefault("static_id_col", "ts_id")
        out.setdefault("id_prefix", "DK_")
        out.setdefault("file_pattern", "DK_*.csv")
        out.setdefault("evap_col", "evaporation_sum")
        out.setdefault("precip_col", "total_precipitation_sum")
        out.setdefault("coord_cols", ("lon", "lat"))
        out.setdefault("coord_crs", "EPSG:4326")
        out["coord_cols"] = tuple(out["coord_cols"])
        if out.get("accumulated_cols") is None:
            out["accumulated_cols"] = [out["evap_col"], out["precip_col"]]
        else:
            out["accumulated_cols"] = list(out["accumulated_cols"])
        if out.get("dynamic_cols") is not None:
            out["dynamic_cols"] = list(out["dynamic_cols"])
        # Raw (pre-rename) columns to remove from the dynamic CSV entirely,
        # e.g. GER's DWD_evapo_fao (collinear with DWD_evapo_p, GER-only).
        out["drop_cols"] = tuple(out.get("drop_cols") or ())
        if out.get("rename") is not None:
            out["rename"] = dict(out["rename"])
        # {canonical_col: factor} applied to the dynamic data right after the
        # rename, to harmonise units/sign across sources (e.g. GER HYRAS mm and
        # DWD positive-mm evapotranspiration -> ERA5/ECMWF negative meters).
        out["unit_scale"] = dict(out.get("unit_scale") or {})
        return out

    # ------------------------------------------------------------------
    # Overridable hooks
    # ------------------------------------------------------------------
    def _fill_forecast_cols(self, df_raw: pd.DataFrame, lon, lat,
                            *, evap_col: str, precip_col: str) -> pd.DataFrame:
        """Populate the ``*_pred`` columns.

        Two flavours, controlled by ``self.forecast_in_mark``:

        - Default (``forecast_in_mark=False``): shift-mode synthetic
          forecast. ``pred[t] = measured[t + ext_forecast_length]``; the
          last ``ext`` rows fall back to the current-day value. These cols
          end up at indices ``-2`` / ``-1`` of ``seq_x`` so each past row
          carries an ext-step look-ahead.

        - ``forecast_in_mark=True``: no shift; ``pred[t] = measured[t]``.
          These cols are split out of ``seq_x`` and folded onto
          ``seq_x_mark`` / ``seq_y_mark`` so the model sees future-aligned
          values via the future rows of ``seq_y_mark``, not by peeking
          ahead inside each past row.
        """
        if not self.use_forecasts:
            return df_raw
        source = {"evap": evap_col, "precip": precip_col}
        for v in self.forecast_vars:
            col = source[v]
            if col not in df_raw.columns:
                raise ValueError(
                    f"Missing forecast source column '{col}' in {list(df_raw.columns)}"
                )
            pred_col = FORECAST_VARS[v][0]
            if self.forecast_in_mark:
                df_raw[pred_col] = df_raw[col]
            else:
                ext = self.ext_forecast_length
                df_raw[pred_col] = df_raw[col].shift(-ext).fillna(df_raw[col])
        return df_raw

    def _window_starts(self, df_raw: pd.DataFrame, max_s_end=None) -> list[int]:
        """Return the valid ``s_begin`` indices for one (already-split) well.
        Base class allows every position that yields a full window.

        ``max_s_end`` (honest held-out-well simulation): when given, the
        encoder is additionally constrained to *end* within the first
        ``max_s_end`` rows, i.e. ``s_begin + seq_len <= max_s_end``. Only
        origins whose look-back fits the available history are emitted; the
        forecast horizon still extends into the well's later observed rows
        so it can be scored."""
        n = len(df_raw)
        last = n - self.seq_len - self.pred_len + 1
        upper = max(0, last)
        if max_s_end is not None:
            upper = min(upper, max(0, int(max_s_end) - self.seq_len + 1))
        return list(range(upper))

    def _fit_static_scaler(self, static_train: pd.DataFrame) -> StandardScaler:
        """Fit the static scaler on the encoded statics of every loaded well --
        unless ``args.static_scaler`` is set (see
        :func:`static_scaler_from_args`). Evaluation sets that pool in wells a
        run never trained on, or load only a few wells, must reuse the run's
        own scaler: refitting on a different well set moves every static
        input the model sees."""
        saved = getattr(self.args, "static_scaler", None)
        if saved is None:
            return StandardScaler().fit(static_train.values)
        if saved.mean_.shape[0] != static_train.shape[1]:
            raise ValueError(
                f"args.static_scaler has {saved.mean_.shape[0]} columns but the "
                f"dataset built {static_train.shape[1]} "
                f"({list(static_train.columns)}). The static column config "
                "(exclude_static_cols / extra_static_cols) no longer matches "
                "the run."
            )
        return saved

    def _read_well(self, src: dict, ts_id: str) -> pd.DataFrame:
        """Hook: one well's raw daily frame (date index, one column per CSV
        column). The base class reads the per-well CSV; subclasses can hand
        in frames built elsewhere, e.g. in memory from a database."""
        return pd.read_csv(os.path.join(src["root_path"], src["data_path"], f"{ts_id}.csv"),
                           index_col=0)

    def _extend_horizon(self, df_raw: pd.DataFrame, src: dict) -> pd.DataFrame:
        """Hook: called on each well's split slice before the forecast cols are
        filled. Subclasses append future rows here to forecast past the
        record's end; the base class leaves the slice as is."""
        return df_raw

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Per-source static loading (used by __read_data__).
    # ------------------------------------------------------------------
    def _gems_cache(self) -> dict:
        """Args-scoped cache shared across the train/val/test instances of
        a single training run (the data_module reuses the same ``args``
        object for all three). Buckets:

        - ``static``    : ``{source_key -> (sdf, lon_lat, ts_ids)}``
        - ``well``      : ``{(source_key, ts_id, resample) -> df_postresample}``
        - ``forecast``  : ``{(forecast_dir, resample) -> bundle dict}``

        A fresh ``args`` (e.g. per yaml combination) gets its own cache,
        so the previous combination's parsed data is released naturally.
        """
        cache = getattr(self.args, "_gems_cache", None)
        if cache is None:
            cache = {"static": {}, "well": {}, "forecast": {}, "daily_fc": {}}
            self.args._gems_cache = cache
        cache.setdefault("daily_fc", {})
        return cache

    @staticmethod
    def _source_cache_key(src: dict) -> tuple:
        """Stable key for the static-loading cache (per source)."""
        return (
            src["root_path"],
            src["data_path"],
            src["static_filename"],
            src["static_id_col"],
            src["id_prefix"],
            src["file_pattern"],
        )

    def _load_source_static(self, src: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Load one source's static file, convert coords to lon/lat, filter
        to STATIC_COLS, and enumerate its well file list (after the optional
        ``wells`` filter). Returns ``(static_df, lon_lat_df, ts_ids)``.

        The result is cached on ``args._gems_cache["static"]`` so the
        val/test instances built later by ``CustomDataModule.setup`` get a
        cached copy instead of re-reading + re-projecting the static CSV.
        """
        cache = self._gems_cache()["static"]
        key = self._source_cache_key(src) + (
            tuple(self.STATIC_COLS),
            frozenset(self.wells) if self.wells is not None else None,
        )
        hit = cache.get(key)
        if hit is not None:
            sdf_cached, lon_lat_cached, ts_ids_cached = hit
            # Return copies so the per-instance encoder fitting in
            # __read_data__ doesn't mutate the cached frame.
            return sdf_cached.copy(), lon_lat_cached.copy(), list(ts_ids_cached)

        files = glob.glob(os.path.join(src["root_path"], src["data_path"], src["file_pattern"]))
        ts_ids = sorted(os.path.basename(f).replace(".csv", "") for f in files)
        if self.wells is not None:
            keep = set(self.wells)
            ts_ids = [w for w in ts_ids if w in keep]

        sdf = pd.read_csv(os.path.join(src["root_path"], src["static_filename"]), index_col=0)
        id_series = sdf[src["static_id_col"]].astype(str)
        if not id_series.str.startswith(src["id_prefix"]).all():
            id_series = src["id_prefix"] + sdf[src["static_id_col"]].astype(int).astype(str)
        sdf = sdf.assign(_ts_id=id_series.values).set_index("_ts_id")
        sdf.index.name = "ts_id"

        lon_lat = pd.DataFrame(index=sdf.index, columns=["lon", "lat"], dtype=float)
        x_col, y_col = src["coord_cols"]
        if x_col in sdf.columns and y_col in sdf.columns:
            xs = sdf[x_col].astype(float).values
            ys = sdf[y_col].astype(float).values
            if str(src["coord_crs"]).upper() in {"EPSG:4326", "WGS84"}:
                lon, lat = xs, ys
            else:
                from pyproj import Transformer
                tr = Transformer.from_crs(src["coord_crs"], "EPSG:4326", always_xy=True)
                lon, lat = tr.transform(xs, ys)
            lon_lat["lon"] = lon
            lon_lat["lat"] = lat

        present = [c for c in self.STATIC_COLS if c in sdf.columns]
        missing = [c for c in self.STATIC_COLS if c not in sdf.columns]
        if missing:
            warnings.warn(
                f"Static cols missing from {src['static_filename']}: {missing}"
            )
        sdf = sdf[present]
        cache[key] = (sdf.copy(), lon_lat.copy(), list(ts_ids))
        return sdf, lon_lat, ts_ids

    def __read_data__(self):
        # Stage 1: per-source static loading. Categorical encoders and the
        # static scaler are fit on the UNION of all sources so encoded
        # values (e.g. HUEK250_RT="S" -> 3) are consistent across mixed
        # batches in multi-source / combined training.
        static_pieces: list[pd.DataFrame] = []
        lon_lat_pieces: list[pd.DataFrame] = []
        ts_lists: list[list[str]] = []
        self._ts_id_to_src: dict[str, dict] = {}
        # ts_id -> its per-well cache key (also the key of its daily
        # forecast-source series in the "daily_fc" cache bucket).
        self._well_keys: dict[str, tuple] = {}
        # Sources whose static rows are cut down to the listed wells (yaml/args:
        # restrict_statics_to_wells, a list of id prefixes). The encoders are
        # fit on EVERY static row, so pooling a whole foreign table into an
        # evaluation set mints classes the run never saw and shifts the codes
        # of those it did -- dropping the offending wells from `wells` alone
        # leaves their rows in the fit.
        restrict = set(getattr(self.args, "restrict_statics_to_wells", None) or ())
        for src in self._sources:
            sdf, ll, tids = self._load_source_static(src)
            if src["id_prefix"] in restrict and self.wells is not None:
                sdf = sdf[sdf.index.isin(self.wells)]
                ll = ll[ll.index.isin(self.wells)]
            static_pieces.append(sdf)
            lon_lat_pieces.append(ll)
            ts_lists.append(tids)
            for tid in tids:
                self._ts_id_to_src[tid] = src

        static_df = pd.concat(static_pieces, sort=False)
        # Keep STATIC_COLS in canonical order; cols missing from one source
        # become NaN (encoders and scaler tolerate it via fillna below).
        canonical = [c for c in self.STATIC_COLS if c in static_df.columns]
        static_df = static_df[canonical]
        self._lon_lat = pd.concat(lon_lat_pieces) if lon_lat_pieces else pd.DataFrame()

        # Stage 2: joint label encoders + static scaler.
        self.encoders = {}
        for col in self.CATEGORICAL_COLS:
            if col not in static_df.columns:
                continue
            le = LabelEncoder()
            static_df[col] = le.fit_transform(static_df[col].astype(str))
            self.encoders[col] = le

        all_ts_ids = [tid for tids in ts_lists for tid in tids]
        valid_train_mws = [m for m in all_ts_ids if m in static_df.index]
        static_train = static_df.loc[valid_train_mws]
        self.scaler_static = self._fit_static_scaler(static_train)
        static_df = pd.DataFrame(
            self.scaler_static.transform(static_df),
            columns=static_df.columns,
            index=static_df.index,
        )
        # Mean-impute what is still missing -- the fillna the comment above
        # promises but nothing performed. StandardScaler PRESERVES NaN rather
        # than filling them, and static_features goes straight into the model
        # tensor, so one unfilled cell makes the loss NaN. Zero is the training
        # mean in standardized space. A no-op for the 20-column default (every
        # source carries all of them); it only starts mattering once sparsely
        # populated columns like Depth (71% filled in GER) are added through
        # extra_static_cols.
        static_df = static_df.fillna(0.0)

        # Convenience attrs (kept for callers / callbacks that read them).
        self.ts_ids = all_ts_ids
        self.train_ids = all_ts_ids
        self.val_ids = all_ts_ids
        self.test_ids = all_ts_ids
        relevant_mws = all_ts_ids  # currently the same for all splits

        self.well_data = {}
        self.mw_list = []
        self.cutoffs = [0]
        skipped_no_static = 0
        skipped_short = 0
        skipped_empty_train = 0
        skipped_no_windows = 0

        # Stage 3: per-well dynamic processing. Each well's source dict
        # supplies its own evap_col / precip_col / dynamic_cols /
        # accumulated_cols, so DK and GER rows keep correct units.
        for ts_id in tqdm(relevant_mws, desc="Loading data"):
            src = self._ts_id_to_src[ts_id]
            if ts_id not in static_df.index:
                skipped_no_static += 1
                continue

            # Per-well CSV read + rename + resample is split-independent;
            # cache the post-resample DataFrame so val/test reuse the
            # work from train. A ``None`` entry encodes "skipped on
            # NaN" - the warning fires once on first miss.
            well_cache = self._gems_cache()["well"]
            well_key = (
                src["root_path"], src["data_path"], ts_id,
                self.resample,
                tuple(src.get("accumulated_cols") or ()),
                tuple(sorted((src.get("rename") or {}).items())),
                tuple(sorted((src.get("unit_scale") or {}).items())),
                tuple(src.get("drop_cols") or ()),
                self.data_end,
            )
            self._well_keys[ts_id] = well_key
            if well_key in well_cache:
                cached = well_cache[well_key]
                if cached is None:
                    continue
                df_raw = cached.copy()
            else:
                df_raw = self._read_well(src, ts_id)
                # Sliced on the raw string index, before parsing, exactly as
                # the trained runs were (for "...+00:00" stamps the end day
                # itself is excluded).
                df_raw = df_raw[:self.data_end]

                df_raw.index = pd.to_datetime(df_raw.index, utc=True).tz_localize(None).normalize()
                df_raw.index.name = "date"
                df_raw = df_raw.reset_index()

                # Per-source hard drop (RAW column names, pre-rename): columns
                # excluded from the vocabulary entirely rather than left to the
                # yaml dynamic_cols filter (e.g. GER's DWD_evapo_fao - see
                # _GER_KW). Done before the NaN check so a NaN in a dropped
                # column can't disqualify the well.
                drop = [c for c in (src.get("drop_cols") or ()) if c in df_raw.columns]
                if drop:
                    df_raw = df_raw.drop(columns=drop)

                if df_raw.isna().any().any():
                    warnings.warn(f"NaNs found in {ts_id}, skipping")
                    well_cache[well_key] = None
                    continue

                # Per-source rename: maps source-specific columns to
                # canonical ones so DK and GER share a uniform column
                # vocabulary in combined training (downstream config
                # uses the canonical names).
                if src.get("rename"):
                    df_raw = df_raw.rename(columns=src["rename"])

                # Per-source unit/sign harmonisation, on canonical (post-rename)
                # names. Keeps each source's measured pr/evap on the SAME scale
                # and sign as the ERA5/ECMWF netcdf, so the per-well scalers and
                # the real-forecast injection in Dataset_GEMS_Forecast line up
                # (e.g. GER: pr mm->m x1e-3; DWD evap +mm -> ERA5 -m x-1e-3).
                for col, factor in (src.get("unit_scale") or {}).items():
                    if col in df_raw.columns:
                        df_raw[col] = df_raw[col] * factor

                # The DAILY observed forecast-source columns, kept before the
                # resample: Dataset_GEMS_Forecast fills the days of the first
                # horizon bin that precede a forecast's issuance with them.
                # Compact on purpose (start date + contiguous float32 array
                # per variable, ~150 MB for all of GEMS-GER).
                if self.use_forecasts:
                    source = {"evap": src["evap_col"], "precip": src["precip_col"]}
                    daily = df_raw.set_index("date")
                    daily = daily[~daily.index.duplicated()]
                    days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
                    self._gems_cache()["daily_fc"][well_key] = (days[0], {
                        v: daily[col].reindex(days).to_numpy(np.float32)
                        for v, col in source.items() if col in daily.columns})

                # Optional resampling (this source's accumulated_cols
                # decide which columns sum vs. mean).
                if self.resample is not None:
                    rule = "W-MON" if str(self.resample).upper() == "W" else self.resample
                    acc = set(src["accumulated_cols"])
                    df_raw = df_raw.set_index("date")
                    agg = {c: ("sum" if c in acc else "mean") for c in df_raw.columns}
                    df_raw = df_raw.resample(rule).agg(agg)
                    df_raw = df_raw.dropna(subset=[self.target]).reset_index()

                well_cache[well_key] = df_raw.copy()

            # Length filter: drop wells that won't yield enough data after
            # the (chronological) train/val/test split. Counted in
            # resample-units (days for daily, weeks for weekly).
            if self.min_length is not None and len(df_raw) < self.min_length:
                skipped_short += 1
                continue

            # Split first, then fill forecast cols (avoids cross-split
            # shift leakage). Holdout wells skip the chronological split
            # entirely: their full series is the test set, they contribute
            # nothing to val, and during the train pass they only exist to
            # have their per-well scaler fit (no train windows).
            is_holdout = ts_id in self.holdout_wells
            if is_holdout and self.set_type == 1:
                continue
            # eval_full_series: the test split keeps every well's whole record
            # (holdout wells already do). Train/val splits stay chronological
            # so scaler fitting is unchanged.
            use_full = is_holdout or (self.eval_full_series and self.set_type == 2)
            if not use_full:
                n = len(df_raw)
                if self.train_end is not None:
                    train_cut = int((df_raw["date"] <= self.train_end).sum())
                else:
                    train_cut = int(n * self.train_ratio)
                if self.test_start is not None:
                    val_cut = int((df_raw["date"] < self.test_start).sum())
                else:
                    val_cut = train_cut + int(n * self.val_ratio)
                if self.set_type == 0:
                    df_raw = df_raw.iloc[:train_cut]
                elif self.set_type == 1:
                    df_raw = df_raw.iloc[train_cut:val_cut]
                else:
                    df_raw = df_raw.iloc[val_cut:]
            df_raw = df_raw.reset_index(drop=True)
            df_raw = self._extend_horizon(df_raw, src)

            lon = self._lon_lat.loc[ts_id, "lon"] if ts_id in self._lon_lat.index else None
            lat = self._lon_lat.loc[ts_id, "lat"] if ts_id in self._lon_lat.index else None
            df_raw = self._fill_forecast_cols(
                df_raw, lon, lat,
                evap_col=src["evap_col"], precip_col=src["precip_col"],
            )

            # Per-source dynamic_cols filter; the forecast cols stay at the
            # end so Dataset_GEMS_Forecast can address them from the back.
            # When use_forecasts=False they're absent and we don't append
            # them either.
            dyn = src.get("dynamic_cols")
            if dyn is not None:
                forecast_cols = list(self._fc_cols)
                dyn_keep = [c for c in dyn
                            if c in df_raw.columns and c != "date" and c not in forecast_cols]
                keep_cols = ["date"] + dyn_keep + forecast_cols
                missing_dyn = [c for c in dyn if c not in df_raw.columns]
                if missing_dyn:
                    warnings.warn(f"dynamic_cols missing for {ts_id}: {missing_dyn}")
                df_raw = df_raw[keep_cols]

            static_features = static_df.loc[ts_id].values

            if self.diff:
                cols = [self.target] if self.features in ["S", "MS"] else list(df_raw.columns[1:])
                df_diff = df_raw[cols].diff()
                df_diff.iloc[0] = 0
                df_diff.columns = df_diff.columns + "_d1"
                df_raw = pd.concat([df_raw, df_diff], axis=1)

            cols = list(df_raw.columns)
            cols.remove("date")
            # The forecast columns MUST stay last: the scaling loop peels
            # them off positionally (`scaled[:, -n_fc:]`). Differencing appends
            # `<col>_d1` after them, which silently handed the decoder the
            # FUTURE FIRST DIFFERENCE OF THE TARGET as a known-future covariate
            # -- i.e. the answer. Reorder so the invariant the split relies on
            # actually holds, and record the order for the name-based split
            # below.
            fc_cols = [c for c in self._fc_cols if c in cols]
            cols = [c for c in cols if c not in fc_cols] + fc_cols
            df_raw = df_raw[["date", *cols]]

            if self.features in {"M", "MS"}:
                cols_data = df_raw.columns[1:]
                df_data = df_raw[cols_data]
            elif self.features == "S" and self.diff:
                df_data = df_raw[[self.target, f"{self.target}_d1"]]
            else:
                df_data = df_raw[[self.target]]

            if self.set_type == 0:
                # For holdouts in train mode we still want to fit the
                # per-well scaler so the test pass can read it back, but
                # we won't emit train windows below. For an honest
                # newly-installed-sensor simulation, fit the scaler on only
                # the first ``holdout_history_days`` rows - the data such a
                # well would actually have.
                if is_holdout and self.holdout_history_days is not None:
                    fit_values = df_data.values[: self.holdout_history_days]
                else:
                    fit_values = df_data.values
                if len(fit_values) == 0:
                    # A date-based split (train_end/test_start) can leave a well
                    # with an EMPTY train slice when its record starts after
                    # train_end - StandardScaler then raises "Found array with 0
                    # sample(s)" and takes the whole run down. Such a well can
                    # never contribute training windows and has no scaler the
                    # test pass could read back, so skip it and say so loudly
                    # rather than dying on well 5 of 3200.
                    warnings.warn(
                        f"{ts_id}: no rows in the train split "
                        f"(train_end={getattr(self.args, 'train_end', None)!r}, "
                        "skipping the well entirely - it cannot be scaled or "
                        "trained on: its record starts after train_end.",
                        stacklevel=2,
                    )
                    skipped_empty_train += 1
                    continue
                self.dynamic_scalers[ts_id] = StandardScaler().fit(fit_values)
                if is_holdout:
                    continue

            df_stamp = df_raw[["date"]]
            df_stamp["date"] = pd.to_datetime(df_stamp.date)
            data_stamp = get_data_stamp(df_stamp, self.timeenc, self.freq)
            data_stamp = torch.tensor(data_stamp, dtype=torch.float32)

            max_s_end = (
                self.holdout_history_days
                if (is_holdout and self.holdout_history_days is not None)
                else None
            )
            window_starts = self._window_starts(df_raw, max_s_end=max_s_end)
            if window_starts:
                # When forecast_in_mark is on, the forecast cols (always the
                # last n_fc after the dynamic_cols reorder) will be peeled off
                # after scaling and stored in ``data_forecast``;
                # width_dynamic reflects what ends up in seq_x.
                width_full = df_data.values.shape[1]
                width_dyn = width_full - (self._n_fc if self._mark_forecast_cols else 0)
                self._data_cols = list(df_data.columns)
                self.well_data[ts_id] = {
                    "data_x": df_data.values, #TODO hier direkt normalisierte werte reinschreiben
                    "data_stamp": data_stamp,
                    "width_dynamic": width_dyn,
                    "static": static_features,
                    "data_x_raw": df_raw.set_index("date"),
                    "window_starts": window_starts,
                }
                self.mw_list.append(ts_id)
                self.cutoffs.append(self.cutoffs[-1] + len(window_starts))
            else:
                skipped_no_windows += 1

        for ts_id in self.mw_list:
            scaled = self.dynamic_scalers[ts_id].transform(self.well_data[ts_id]["data_x"])
            if self.diff and self._data_cols is not None:
                # Force every `_d1` column onto its BASE column's scale, with
                # zero mean. The undifferencing the model has to perform is
                # `level = base + cumsum(diffs)`, which only holds under a
                # linear transform if both sides share one scale:
                #   (L - m)/s = (base - m)/s + sum(d)/s
                # A separately fitted scaler gives the diff its own mean and
                # std, and the sum would then be in the wrong units -- silently,
                # because the numbers still look reasonable. forecastlib avoids
                # this by undifferencing AFTER inverse_transform; GEMS keeps
                # everything per-well scaled, so the coupling has to happen here.
                for j, c in enumerate(self._data_cols):
                    if not c.endswith("_d1"):
                        continue
                    base = self._data_cols.index(c[:-3])
                    sc = self.dynamic_scalers[ts_id]
                    scaled[:, j] = (self.well_data[ts_id]["data_x"][:, j]
                                    / sc.scale_[base])
            if self._mark_forecast_cols:
                # Split: the forecast cols (the last n_fc) go into
                # data_forecast and get folded onto seq_x_mark / seq_y_mark
                # in __getitem__; the rest stay in seq_x.
                n = self._n_fc
                self.well_data[ts_id]["data_x"] = torch.tensor(scaled[:, :-n], dtype=torch.float32)
                self.well_data[ts_id]["data_forecast"] = torch.tensor(scaled[:, -n:], dtype=torch.float32)
            else:
                self.well_data[ts_id]["data_x"] = torch.tensor(scaled, dtype=torch.float32)

        # Summary of dropped wells so silent skips become visible.
        dropped = (skipped_no_static + skipped_short + skipped_no_windows
                   + skipped_empty_train)
        if dropped:
            parts = []
            if skipped_no_static:
                parts.append(f"{skipped_no_static} missing static")
            if skipped_short:
                parts.append(f"{skipped_short} shorter than min_length={self.min_length}")
            if skipped_no_windows:
                parts.append(
                    f"{skipped_no_windows} too short for one window "
                    f"(seq_len={self.seq_len}+pred_len={self.pred_len})"
                )
            if skipped_empty_train:
                parts.append(
                    f"{skipped_empty_train} with an EMPTY train split "
                    f"(record starts after train_end)"
                )
            print(f"[{type(self).__name__} {self._flag}] dropped {dropped}/{len(relevant_mws)} wells: "
                  + ", ".join(parts))

    @property
    def data_x_raw(self):
        first_well = next(iter(self.well_data.keys()))
        return self.well_data[first_well]["data_x_raw"]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            msg = f"Index {index} out of range for dataset of length {len(self)}"
            raise IndexError(msg)

        for j in range(len(self.cutoffs) - 1):
            if index < self.cutoffs[j + 1]:
                ts_id = self.mw_list[j]
                local = index - self.cutoffs[j]
                break
        data = self.well_data[ts_id]
        s_begin = data["window_starts"][local]

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = data["data_x"][s_begin:s_end]
        seq_y = data["data_x"][r_begin:r_end]
        if "data_forecast" in data:
            # forecast_in_mark: append the (scaled) forecast cols to the
            # time-feature mark tensors so they appear as known covariates.
            seq_x_mark = torch.cat(
                [data["data_stamp"][s_begin:s_end], data["data_forecast"][s_begin:s_end]], dim=-1
            )
            seq_y_mark = torch.cat(
                [data["data_stamp"][r_begin:r_end], data["data_forecast"][r_begin:r_end]], dim=-1
            )
        else:
            seq_x_mark = data["data_stamp"][s_begin:s_end]
            seq_y_mark = data["data_stamp"][r_begin:r_end]

        if self.diff:
            if self.features == "M":
                seq_x[0, data["width_dynamic"] // 2:] = 0
            elif self.features in {"MS", "S"}:
                seq_x[0, -1] = 0

        static_repeated = np.tile(data["static"], (self.seq_len, 1))
        seq_x = torch.cat([seq_x, torch.tensor(static_repeated, dtype=torch.float32)], dim=1)

        static_repeated_y = np.tile(data["static"], (self.label_len + self.pred_len, 1))
        seq_y = torch.cat([seq_y, torch.tensor(static_repeated_y, dtype=torch.float32)], dim=1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self) -> int:
        return self.cutoffs[-1]

    def inverse_transform(self, data):
        return data

    def get_pred_index(self):
        return []


class Dataset_GEMS_Forecast(Dataset_GEMS):
    """Real-ECMWF-forecast variant of :class:`Dataset_GEMS`.

    Each sample is identified by a triple ``(s_begin, R_idx, m_idx)``:

    - ``R = forecast_reference_time[R_idx]`` lands on the **last input row**
      of the window (``df_raw.date[s_end - 1] == R``);
    - ``m_idx`` is the ensemble member index.

    On ``__getitem__`` the shift-mode baseline from :class:`Dataset_GEMS` is
    sliced as usual and then the **last ``pred_len`` rows of ``seq_x``** at
    the ``evaporation_pred`` / ``precipitation_pred`` columns (indices
    ``-2`` / ``-1`` of the dynamic block) are overwritten with the daily-
    increment forecast ``forecast(R, m, lead=1..pred_len)``. ECMWF ``tp``/``e``
    are accumulated from ``R``; ``np.diff(..., prepend=0)`` converts them
    to per-day values so they sit on the same scale as the measured daily
    columns the per-well scalers were fitted on.

    Best used with ``seq_len == pred_len == ext_forecast_length`` so the
    row-position semantics of shift mode and real-forecast mode match.

    ``perfect_view()`` returns a light-weight companion set: the SAME
    issuance-anchored windows, but with the injection skipped so the forecast
    columns keep their shift-mode (perfect-foresight, "100% accurate") values,
    and the member dimension collapsed (without injection all members are
    identical). Scoring both isolates the cost of ECMWF forecast error from
    the choice of forecast origins.
    """

    # When False, __getitem__ skips the per-(R, m) forecast injection and the
    # sample is the pure shift-mode window at the issuance-anchored position.
    # Flipped on instances created by perfect_view(); leave the class attr True.
    INJECT_FORECASTS = True

    def __init__(self, *args, forecast_dir, **kwargs):
        # ECMWF forecasts only cover 2013+ and are issued monthly. The
        # per-(R, m) sample restriction yields very few train windows
        # (often zero on gems-ger, where train ends well before 2013),
        # so training on this class is almost always a mistake. The
        # gemsdk_main dispatchers use shift-mode (Dataset_GEMS) for the
        # train pass and only switch to this class for val/test. Warn
        # before super().__init__ so the message lands even if the
        # subsequent load fails (e.g. empty train slice).
        if kwargs.get("flag") == "train":
            warnings.warn(
                "Dataset_GEMS_Forecast is intended for evaluation, not "
                "training: the issuance-anchored windowing is very sparse "
                "on the train split and pre-2013 wells contribute nothing. "
                "Use Dataset_GEMS for the train flag and Dataset_GEMS_Forecast "
                "only for val/test.",
                stacklevel=2,
            )
        self.forecast_dir = Path(forecast_dir)
        # Per forecast variable (keys of FORECAST_VARS, in self.forecast_vars
        # order): the lazily opened netcdf array and its daily increments.
        self._fc_da: dict[str, xr.DataArray] = {}
        self._fc_daily: dict[str, torch.Tensor] = {}
        self._issuance_dates: pd.DatetimeIndex | None = None
        super().__init__(*args, **kwargs)
        # Without forecast columns there is nothing to inject, so the class
        # degrades to a WINDOWS-ONLY set: the same issuance-anchored windows
        # (same wells, same origins, same target rows) carrying plain
        # shift-mode samples. That is what makes a `use_forecasts: false` run
        # scorable per lead time at all -- otherwise it has no curve to compare
        # against R1's, only a whole-horizon test aggregate. Injection is
        # forced off on the INSTANCE; the class attribute stays True.
        if not self.use_forecasts:
            self.INJECT_FORECASTS = False
            warnings.warn(
                "use_forecasts=False: Dataset_GEMS_Forecast is running in "
                "windows-only mode. The issuance-anchored windows are built as "
                "usual, but no (R, m) forecast is injected and the member "
                "dimension collapses to one sample per (s_begin, R) -- without "
                "injection every member would be an identical copy.",
                stacklevel=2,
            )

    # ------------------------------------------------------------------
    # Forecast file loading: keep the ensemble dim. ECMWF released 25
    # members pre-2017 and 51 from 2017 on, so files with fewer members
    # are NaN-padded to the max before concatenation.
    # ------------------------------------------------------------------
    def _load_forecast_da(self, var_suffix: str) -> xr.DataArray:
        paths = sorted(self.forecast_dir.glob(f"forecast_*_{var_suffix}.netcdf"))
        if not paths:
            raise FileNotFoundError(
                f"No forecast files matching forecast_*_{var_suffix}.netcdf in {self.forecast_dir}"
            )

        ds = xr.open_mfdataset(sorted(paths), combine="by_coords")
        out = ds.data_vars[list(ds.data_vars)[0]]
        # loaded: list[xr.DataArray] = []
        # max_n = 1
        # for p in paths:
        #     ds = xr.open_dataset(p, engine="netcdf4")
        #     da = ds[list(ds.data_vars)[0]]
        #     if "number" not in da.dims:
        #         da = da.expand_dims(number=[0])
        #     max_n = max(max_n, da.sizes["number"])
        #     loaded.append(da)

        # padded: list[xr.DataArray] = []
        # for da in loaded:
        #     cur_n = da.sizes["number"]
        #     if cur_n < max_n:
        #         da = da.pad(number=(0, max_n - cur_n), constant_values=np.nan)
        #         da = da.assign_coords(number=np.arange(max_n))
        #     padded.append(da.load())
        # out = xr.concat(padded, dim="forecast_reference_time")
        return out.sortby("forecast_reference_time")

    def _init_extra(self) -> None:
        # The whole netcdf bundle (raw DataArrays, daily-increment
        # tensors, issuance dates, lat/lon coords) is split-independent
        # and identical across the train/val/test instances built by
        # ``CustomDataModule.setup``. Cache it on the shared args object
        # so the val/test instances skip the netcdf load + diff +
        # Monday-snap step.
        fc_cache = self._gems_cache()["forecast"]
        cache_key = self._forecast_cache_key()
        hit = fc_cache.get(cache_key)
        if hit is not None:
            self._fc_da = hit["fc_da"]
            self._issuance_dates = hit["issuance_dates"]
            self._fc_daily = hit["fc_daily"]
            self._fc_lats = hit["fc_lats"]
            self._fc_lons = hit["fc_lons"]
            return

        if self.resample is not None:
            rule = "W-MON" if str(self.resample).upper() == "W" else self.resample
            if rule != "W-MON":
                raise ValueError(
                    f"Dataset_GEMS_Forecast only supports Monday-anchored weekly "
                    f"resampling (W or W-MON); got {self.resample!r}."
                )
        # Only the lead days a window can reach are read: pred_len bins, plus
        # one day because a window whose origin row IS the issuance day starts
        # its horizon at daily value 1 (see _horizon_offset). Slicing from lead
        # 0 keeps the cumulative-to-daily diff below exact. An 8-week model
        # reads 57 of the 215 days; a 30-week one 211.
        n_days = self._bin_days * self.pred_len + 1
        lead = {"forecast_period": slice(0, n_days)}
        # Only the forecast variables the model uses are read (a
        # windows-only set, use_forecasts=False, still needs one for the
        # issuance dates and the NaN mask).
        self._fc_da = {v: self._forecast_subset(
                           self._load_forecast_da(FORECAST_VARS[v][1])).isel(lead)
                       for v in self.forecast_vars}
        first = self._fc_da[self.forecast_vars[0]]
        ref = pd.to_datetime(first.forecast_reference_time.values).normalize()

        # Dim order from the netcdf: (number, ref, period, lat, lon).
        # Cumulative-since-R -> daily increments along the period axis. The
        # prepended zeros carry the array's own dtype: a bare 0.0 promotes the
        # float32 data to float64, which doubled the peak (1.7 GB per variable
        # for the full horizon) only to be cast back below. The difference of
        # two float32 values is exact in float64, so float32 arithmetic gives
        # the identical correctly-rounded result.
        self._fc_daily = {v: torch.from_numpy(self._daily_increments(da.values))
                          for v, da in self._fc_da.items()}

        self._issuance_dates = pd.DatetimeIndex(ref)
        self._fc_lats = first.latitude.values
        self._fc_lons = first.longitude.values

        fc_cache[cache_key] = {
            "fc_da":             self._fc_da,
            "issuance_dates":    self._issuance_dates,
            "fc_daily":          self._fc_daily,
            "fc_lats":           self._fc_lats,
            "fc_lons":           self._fc_lons,
        }

    @property
    def _bin_days(self) -> int:
        """Days per row: 7 for the W-MON resample, 1 for daily data."""
        return 7 if self.resample is not None else 1

    def _horizon_offset(self, origin: pd.Timestamp, R: pd.Timestamp) -> int:
        """Index into an issuance's daily forecast values of the first horizon
        day (the day after the window's origin row).

        Daily value 0 is day R ITSELF: the first period is lead 24 h, i.e. the
        accumulation from R 00z to R+1 00z (checked against ERA5: r = 0.85 on
        day R, 0.24 / 0.15 on the neighbours). A row labelled with R (a Monday
        issuance, W-MON bins) already contains day R, so its horizon starts at
        value 1; a midweek issuance gives a negative offset -- the first bin
        starts before R, and those days are taken from observations.
        """
        return int((origin + pd.Timedelta(days=1) - R).days)

    @staticmethod
    def _daily_increments(cum: np.ndarray) -> np.ndarray:
        """Accumulated-since-issuance -> per-day values along the lead axis,
        in float32."""
        cum = np.asarray(cum, dtype=np.float32)
        return np.diff(cum, axis=2, prepend=np.zeros_like(cum[:, :, :1]))

    def _forecast_cache_key(self) -> tuple:
        # pred_len sets how many lead days are read (see _init_extra).
        return (str(self.forecast_dir), self.resample, self.pred_len,
                tuple(self.forecast_vars))

    def _forecast_subset(self, da: xr.DataArray) -> xr.DataArray:
        """Hook: restrict the (still lazy) forecast array before it is read.
        The base class keeps the whole grid; subclasses serving a few wells
        select only their cells."""
        return da

    def _nearest_grid(self, lon: float, lat: float) -> tuple[int, int]:
        lat_idx = int(np.argmin(np.abs(self._fc_lats - lat)))
        lon_idx = int(np.argmin(np.abs(self._fc_lons - lon)))
        return lat_idx, lon_idx

    def _get_forecast_tensors(
        self, m_idx: int, R_idx: int, lat_idx: int, lon_idx: int,
        offset: int, pre_obs: list[float] | None,
    ) -> list[torch.Tensor]:
        """Return one raw series of length ``pred_len`` per forecast variable
        (``self.forecast_vars`` order) for one ``(member, issuance,
        grid-cell)`` triple: the forecast summed over each horizon row's days.

        *offset* (``_horizon_offset``) places the first horizon day in the
        issuance's daily values. Horizon days before the issuance (negative
        offset, first bin only) are the observed sums *pre_obs*; without
        them the first bin is scaled up from its forecast days instead.
        """
        b, P = self._bin_days, self.pred_len
        out = []
        for i, v in enumerate(self.forecast_vars):
            day = self._fc_daily[v][m_idx, R_idx, :, lat_idx, lon_idx]
            if offset >= 0:
                seg = day[offset:offset + b * P]
            else:
                seg = torch.cat([torch.zeros(-offset, dtype=day.dtype), day[:b * P + offset]])
            raw = seg.reshape(P, b).sum(1)
            if offset < 0:
                if pre_obs is not None:
                    raw[0] = raw[0] + pre_obs[i]
                else:
                    raw[0] = raw[0] * b / (b + offset)
            out.append(raw)
        return out

    # ------------------------------------------------------------------
    # Overrides: build per-sample (s_begin, R_idx, m_idx) triples after the
    # base class has laid down the shift-mode baseline data_x.
    # ------------------------------------------------------------------
    def __read_data__(self):
        super().__read_data__()
        # _fc_daily is always at daily resolution; the alignment to the
        # horizon rows is done per window (_horizon_offset).
        n_period = int(next(iter(self._fc_daily.values())).shape[2])
        # Worst case (origin row on the issuance day): one extra day.
        n_check = self._bin_days * self.pred_len + 1
        if n_check > n_period:
            raise ValueError(
                f"pred_len={self.pred_len} rows of {self._bin_days} day(s) need "
                f"{n_check} daily forecast periods; only {n_period} available."
            )

        issuance_np = self._issuance_dates.values.astype("datetime64[ns]")
        daily_obs = self._gems_cache()["daily_fc"]
        n_no_obs = 0
        # NaN validity mask over every daily value a window can reach.
        # Shape: (n_ens, n_ref, n_lat, n_lon).
        nan_mask = None
        for daily in self._fc_daily.values():
            m = torch.isnan(daily[:, :, :n_check]).any(dim=2)
            nan_mask = m if nan_mask is None else nan_mask | m

        new_mw_list: list[str] = []
        new_cutoffs = [0]

        for ts_id in tqdm(self.mw_list, desc="Forecast samples"):
            data = self.well_data[ts_id]
            df = data["data_x_raw"]
            n = len(df)
            # Honest held-out simulation: restrict issuance rows so the
            # encoder (which ends on the issuance row R) falls within the
            # well's first ``holdout_history_days`` rows.
            max_s_end = (
                self.holdout_history_days
                if (ts_id in self.holdout_wells and self.holdout_history_days is not None)
                else None
            )

            if ts_id not in self._lon_lat.index or "lon" not in self._lon_lat.columns:
                del self.well_data[ts_id]
                continue
            lon = float(self._lon_lat.loc[ts_id, "lon"])
            lat = float(self._lon_lat.loc[ts_id, "lat"])
            lat_idx, lon_idx = self._nearest_grid(lon, lat)

            # Find all (s_begin, R_idx, m_idx) triples yielding valid windows
            # with non-NaN forecasts at this grid cell. We snap issuance R to
            # the most recent row date <= R (the last W-MON anchor on or before
            # the issuance). That row becomes s_end - 1 (the last encoder step);
            # _horizon_offset then aligns the daily ECMWF values to the rows
            # after it.
            dates = df.index.values.astype("datetime64[ns]")
            valid_cell = ~nan_mask[:, :, lat_idx, lon_idx].numpy()  # (ens, ref)
            windows: list[tuple[int, int, int]] = []
            offsets: dict[int, int] = {}
            pre_obs: dict[int, list[float] | None] = {}
            b = self._bin_days
            step = np.timedelta64(b, "D")
            obs = daily_obs.get(self._well_keys.get(ts_id))
            for R_idx, R in enumerate(issuance_np):
                rows = np.where(dates <= R)[0]
                if len(rows) == 0:
                    continue
                row_idx = int(rows[-1])
                s_begin = row_idx - self.seq_len + 1
                if s_begin < 0 or row_idx + 1 + self.pred_len > n:
                    continue
                # Honest held-out simulation: the encoder ends at the
                # issuance row, so require s_end = row_idx + 1 <= max_s_end.
                if max_s_end is not None and (row_idx + 1) > max_s_end:
                    continue
                # The forecast is binned onto consecutive rows; a well with a
                # missing row in the horizon (weeks dropped for a GWL gap)
                # cannot be aligned, and used to be silently misaligned.
                horizon = dates[row_idx:row_idx + self.pred_len + 1]
                if not (np.diff(horizon) == step).all():
                    continue
                origin, R_ts = pd.Timestamp(dates[row_idx]), pd.Timestamp(R)
                offset = self._horizon_offset(origin, R_ts)
                if offset <= -b:        # the origin row is a full row or more before R
                    continue
                offsets[R_idx] = offset
                pre_obs[R_idx] = None
                if offset < 0 and obs is not None:
                    # Observed sums of the horizon days before the issuance:
                    # (origin, R), i.e. the first -offset days after origin.
                    start, series = obs
                    i0 = (origin + pd.Timedelta(days=1) - start).days
                    vals = [series[v][i0:i0 - offset] if v in series else np.array([])
                            for v in self.forecast_vars]
                    if all(len(x) == -offset and np.isfinite(x).all() for x in vals):
                        pre_obs[R_idx] = [float(x.sum()) for x in vals]
                if offset < 0 and pre_obs[R_idx] is None:
                    n_no_obs += 1
                # Members without padded NaN at this grid cell. In windows-only
                # mode (use_forecasts=False) nothing is injected, so all members
                # would produce byte-identical samples -- keep one. The member
                # index is still recorded so the sample triple keeps its shape.
                members = np.where(valid_cell[:, R_idx])[0]
                if not self.INJECT_FORECASTS and len(members):
                    members = members[:1]
                for m in members:
                    windows.append((s_begin, R_idx, int(m)))

            if windows:
                # Store only the grid index + per-well scaler params; the
                # actual forecast tensors are global (see _init_extra).
                sc = self.dynamic_scalers[ts_id]
                data["window_starts"] = windows
                data["lat_idx"] = lat_idx
                data["lon_idx"] = lon_idx
                data["fc_offset"] = offsets
                data["fc_pre_obs"] = pre_obs
                if self.use_forecasts:
                    # The last n_fc dynamic columns ARE the forecast columns
                    # only while use_forecasts is on; without them the back
                    # of the scaler would silently pick unrelated weather
                    # columns and hand them out as forecast scalers.
                    n = self._n_fc
                    data["scaler_fc"] = [(float(sc.mean_[j]), float(sc.scale_[j]))
                                         for j in range(-n, 0)]
                new_mw_list.append(ts_id)

                new_cutoffs.append(new_cutoffs[-1] + len(windows))

            else:
                del self.well_data[ts_id]

        self.mw_list = new_mw_list
        self.cutoffs = new_cutoffs
        if n_no_obs and self.INJECT_FORECASTS:
            warnings.warn(
                f"{n_no_obs} (well, issuance) windows start midweek without observed "
                "daily weather for the days before the issuance; their first bin is "
                "scaled up from the forecast days instead.", stacklevel=2)

    def perfect_view(self):
        """A no-injection, member-collapsed view of this forecast set.

        Same wells and issuance-anchored (s_begin, R) windows, but
        ``INJECT_FORECASTS`` is off, so the forecast columns keep their
        shift-mode perfect-foresight values - i.e. the skill ceiling at
        exactly the timestamps the real-forecast eval scores. Members are
        deduplicated to one window per (s_begin, R) since without injection
        they'd be identical samples. All heavy state (data tensors, scalers,
        forecast arrays) is shared with ``self``; only the window bookkeeping
        is copied.
        """
        import copy

        view = copy.copy(self)
        view.INJECT_FORECASTS = False
        view.mw_list = list(self.mw_list)
        view.well_data = {}
        view.cutoffs = [0]
        for ts_id in self.mw_list:
            d = dict(self.well_data[ts_id])  # shallow: tensors stay shared
            seen: set[tuple[int, int]] = set()
            windows = []
            for (s_begin, r_idx, m_idx) in d["window_starts"]:
                if (s_begin, r_idx) in seen:
                    continue
                seen.add((s_begin, r_idx))
                windows.append((s_begin, r_idx, m_idx))
            d["window_starts"] = windows
            view.well_data[ts_id] = d
            view.cutoffs.append(view.cutoffs[-1] + len(windows))
        return view

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            msg = f"Index {index} out of range for dataset of length {len(self)}"
            raise IndexError(msg)

        for j in range(len(self.cutoffs) - 1):
            if index < self.cutoffs[j + 1]:
                ts_id = self.mw_list[j]
                local = index - self.cutoffs[j]
                break
        data = self.well_data[ts_id]
        s_begin, R_idx, m_idx = data["window_starts"][local]

        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        # Per-(R, m) forecast injection. Two layouts:
        #
        # - default (forecast cols in seq_x at -2/-1): the LAST pred_len
        #   rows of seq_x get overridden so each past-row carries the
        #   "ext-steps-ahead" forecast value (shift-mode semantics).
        #
        # - forecast_in_mark: the forecast cols live in data_forecast and
        #   are concatenated onto seq_x_mark / seq_y_mark unshifted.
        #   seq_x_mark therefore only represents *past* timestamps and
        #   stays untouched; only the prediction-horizon rows of
        #   seq_y_mark get the real (R, m) forecast at lead 1..pred_len -
        #   that's the only place the model is allowed to look ahead.
        forecast_in_mark = "data_forecast" in data
        seq_x = data["data_x"][s_begin:s_end]
        seq_y = data["data_x"][r_begin:r_end]

        if forecast_in_mark:
            seq_x_mark = torch.cat(
                [data["data_stamp"][s_begin:s_end],
                 data["data_forecast"][s_begin:s_end]],
                dim=-1,
            )
            fc_y = data["data_forecast"][r_begin:r_end].clone()
            if self.INJECT_FORECASTS:
                lat_idx, lon_idx = data["lat_idx"], data["lon_idx"]
                raws = self._get_forecast_tensors(m_idx, R_idx, lat_idx, lon_idx,
                                                  data["fc_offset"][R_idx],
                                                  data["fc_pre_obs"][R_idx])
                for i, (raw, (mean, scale)) in enumerate(zip(raws, data["scaler_fc"], strict=True)):
                    fc_y[self.label_len:self.label_len + self.pred_len, i] = (raw - mean) / scale
            seq_y_mark = torch.cat([data["data_stamp"][r_begin:r_end], fc_y], dim=-1)
        else:
            seq_x = seq_x.clone()
            seq_x_mark = data["data_stamp"][s_begin:s_end]
            seq_y_mark = data["data_stamp"][r_begin:r_end]
            forecast_start_idx = self.seq_len - self.pred_len
            if forecast_start_idx >= 0 and self.INJECT_FORECASTS:
                lat_idx, lon_idx = data["lat_idx"], data["lon_idx"]
                raws = self._get_forecast_tensors(m_idx, R_idx, lat_idx, lon_idx,
                                                  data["fc_offset"][R_idx],
                                                  data["fc_pre_obs"][R_idx])
                n = len(raws)
                for i, (raw, (mean, scale)) in enumerate(zip(raws, data["scaler_fc"], strict=True)):
                    seq_x[forecast_start_idx:forecast_start_idx + self.pred_len, i - n] = \
                        (raw - mean) / scale

        if self.diff:
            if self.features == "M":
                seq_x[0, data["width_dynamic"] // 2:] = 0
            elif self.features in {"MS", "S"}:
                seq_x[0, -1] = 0

        static_repeated = np.tile(data["static"], (self.seq_len, 1))
        seq_x = torch.cat([seq_x, torch.tensor(static_repeated, dtype=torch.float32)], dim=1)

        static_repeated_y = np.tile(data["static"], (self.label_len + self.pred_len, 1))
        seq_y = torch.cat([seq_y, torch.tensor(static_repeated_y, dtype=torch.float32)], dim=1)

        return seq_x, seq_y, seq_x_mark, seq_y_mark



class Dataset_GEMS_Combined(Dataset_GEMS):
    """Joint dataset across two (or more) sources, typically gems-dk +
    gems-ger.

    Pass ``sources`` as a list of dicts, each describing one source's
    paths and column conventions:

        Dataset_GEMS_Combined(
            args,
            sources=[
                dict(root_path="dataset/denmark_data", data_path="dynamic",
                     static_filename="static/static_features_dk.csv",
                     static_id_col="ts_id", id_prefix="DK_",
                     file_pattern="DK_*.csv",
                     evap_col="evaporation_sum",
                     precip_col="total_precipitation_sum",
                     coord_cols=("lon","lat"), coord_crs="EPSG:4326",
                     accumulated_cols=[...], dynamic_cols=[...]),
                dict(root_path="dataset/GEMS-GER_data", data_path="dynamic",
                     static_filename="static/static_features_MW_1toMW_3207.csv",
                     static_id_col="MW_ID", id_prefix="MW_",
                     file_pattern="MW_*.csv",
                     evap_col="DWD_evapo_p", precip_col="HYRAS_pr",
                     coord_cols=("Easting (EPSG:3035)","Northing (EPSG:3035)"),
                     coord_crs="EPSG:3035",
                     accumulated_cols=[...], dynamic_cols=[...]),
            ],
            size=[..., ..., ...], features="MS", target="GWL", ...,
        )

    Categorical encoders and the static scaler are fit on the union of
    all sources (this is the whole reason to use the joint loader instead
    of two independent Dataset_GEMS instances). Per-source ``dynamic_cols``
    must give the same final feature count across sources so the model
    sees a uniform seq_x width.
    """

    def __init__(self, args, *, sources, **kwargs):
        if not sources:
            raise ValueError("Dataset_GEMS_Combined needs at least one source")
        super().__init__(args, sources=list(sources), **kwargs)


# ===========================================================================
# gems-dk / gems-ger source bundles, dataset-mode registry and run helpers.
#
# These were previously defined inline in gemsdk_main.py; they live here so
# every entrypoint (gemsdk_main.py, main_hyper.py, eval tooling) can build the
# same source-pinned datasets, sample the same holdout wells, and resolve the
# real-forecast counterpart of a shift-mode run from one place.
# ---------------------------------------------------------------------------
# Canonical dynamic-column names used internally after the per-source rename.
# DK and GER ship the same physical quantities under different header names;
# mapping both into a common vocabulary lets the same ``dynamic_cols`` list /
# model architecture work on either source. (Canonical names roughly follow
# CF / CMIP6 short names: tas/tasmax/tasmin for temperature, pr for precip,
# hurs for relative humidity, sf/sm/sdwe for snowfall/melt/depth, sro/ssro
# for runoff.)
_DK_RENAME = {
    "2m_temperature_max":               "tasmax",
    "2m_temperature_mean":              "tas",
    "2m_temperature_min":               "tasmin",
    "total_precipitation_sum":          "pr",
    "relative_humidity_mean":           "hurs",
    "evaporation_sum":                  "evap_act",   # ERA5 'e' = actual evap
    "potential_evaporation_sum":        "evap_pot",
    "volumetric_soil_water_layer_1_mean": "soil_moist",
    "soil_temperature_level_1_mean":    "soil_temp",
    "snowfall_sum":                     "sf",
    "snowmelt_sum":                     "sm",
    "snow_depth_mean":                  "sdwe",
    "runoff_sum":                       "sro",
    "sub_surface_runoff_sum":           "ssro",
    # DK-only: surface_runoff_sum (no GER counterpart, leave un-renamed).
}

_GER_RENAME = {
    "HYRAS_tasmax":      "tasmax",
    "HYRAS_tas":         "tas",
    "HYRAS_tasmin":      "tasmin",
    "HYRAS_pr":          "pr",
    "HYRAS_hurs":        "hurs",
    "DWD_evapo_r":       "evap_act",
    "DWD_evapo_p":       "evap_pot",
    # DWD_evapo_fao is DROPPED, not renamed - see _GER_KW["drop_cols"].
    "DWD_soil_moist":    "soil_moist",
    "DWD_soil_temp5cm":  "soil_temp",
    "ERA5_sm":           "sm",
    "ERA5_sf":           "sf",
    "ERA5_sdwe":         "sdwe",
    "ERA5_sro":          "sro",
    "ERA5_ssro":         "ssro",
}

# Accumulated (= sum when resampling) canonical columns.
_ACCUMULATED_CANONICAL = [
    "pr", "evap_act", "evap_pot",
    "sf", "sm", "sro", "ssro",
]

_DK_KW = dict(
    static_filename="static/static_features_dk.csv",
    static_id_col="ts_id", id_prefix="DK_",
    file_pattern="DK_*.csv",
    rename=_DK_RENAME,
    evap_col="evap_act",         # canonical names (post-rename)
    precip_col="pr",
    coord_cols=("lon", "lat"),
    coord_crs="EPSG:4326",
    accumulated_cols=_ACCUMULATED_CANONICAL,
)

# GER fluxes need harmonising to the ERA5/ECMWF convention (DK already matches):
# HYRAS precip is mm (ERA5/ECMWF is meters) -> x1e-3; DWD evapotranspiration is
# positive mm whereas ERA5/ECMWF 'e' is negative meters -> x-1e-3. The ERA5_*
# GER columns (runoff/snow) are already meters, so they're left alone. Applied
# post-rename on canonical names by Dataset_GEMS. (tas Kelvin-vs-Celsius is a
# pure offset that per-well z-scaling removes, so it needs no conversion.)
_GER_UNIT_SCALE = {
    "pr":       1e-3,    # mm -> m
    "evap_act": -1e-3,   # +mm -> -m (ERA5/ECMWF downward-flux sign)
    "evap_pot": -1e-3,
}

_GER_KW = dict(
    static_filename="static/static_features_MW_1toMW_3207.csv",
    static_id_col="MW_ID", id_prefix="MW_",
    file_pattern="MW_*.csv",
    rename=_GER_RENAME,
    unit_scale=_GER_UNIT_SCALE,
    # DWD_evapo_fao (FAO reference evap) is dropped at the source: it is
    # near-collinear with DWD_evapo_p (r >= 0.96, mean 0.988 across all 3207
    # wells) and GER-only, so it blocked cross-source transfer (DK / Husum
    # have no counterpart) while adding no signal. NOTE: checkpoints trained
    # WITH evap_ref (pre-drop) can no longer be re-evaluated against
    # freshly-built datasets - their input width expects the extra column.
    drop_cols=("DWD_evapo_fao",),
    evap_col="evap_act",         # canonical (= GER DWD_evapo_r)
    precip_col="pr",             # canonical (= GER HYRAS_pr)
    coord_cols=("Easting (EPSG:3035)", "Northing (EPSG:3035)"),
    coord_crs="EPSG:3035",
    accumulated_cols=_ACCUMULATED_CANONICAL,
)

# Husum wells (built by preprocessing_scripts/husum_harmonize.py). The dynamic
# CSVs carry the DK/ERA5 schema - same columns, units and sign conventions as
# the DK source - so the bundle is _DK_KW with Husum paths/ids. Statics were
# sampled from the same source rasters as GEMS-GER (except the DTM20_* terrain
# cols, which follow the DK CopDEM+SAGA convention - see the harmonize script).
_HUS_KW = dict(
    static_filename="static/husum_static.csv",
    static_id_col="ts_id", id_prefix="HUS_",
    file_pattern="HUS_*.csv",
    rename=_DK_RENAME,
    evap_col="evap_act",         # canonical names (post-rename)
    precip_col="pr",
    coord_cols=("lon", "lat"),
    coord_crs="EPSG:4326",
    accumulated_cols=_ACCUMULATED_CANONICAL,
)

# Canonical dynamic columns available in the Husum CSVs (everything DK has).
# Since DWD_evapo_fao/evap_ref is dropped at the GER source (_GER_KW
# drop_cols), the current GER vocabulary is a subset of this - but older
# checkpoints trained WITH evap_ref remain untransferable (and can no longer
# be re-evaluated against freshly-built GER datasets either).
HUS_DYNAMIC_CANONICAL = {"GWL", "surface_runoff_sum", *_DK_RENAME.values()}


def _shared_kwargs(args, source_dynamic_cols_attr=None):
    """Dataset_GEMS kwargs that come from yaml (with sane defaults)."""
    extra = dict(ext_forecast_length=getattr(args, "ext_forecast_length", 7))
    src_specific = getattr(args, source_dynamic_cols_attr, None) if source_dynamic_cols_attr else None
    dyn = src_specific if src_specific is not None else getattr(args, "dynamic_cols", None)
    if dyn is not None:
        extra["dynamic_cols"] = dyn
    # Optional resampling: yaml passes a pandas freq like "W" (auto-promoted to
    # Monday-anchored "W-MON" by Dataset_GEMS) or any explicit anchor.
    resample = getattr(args, "resample", None)
    if resample is not None:
        extra["resample"] = resample
    # Single- / few-well training: yaml gives a list of ts_ids like
    # ["DK_10"] or ["MW_1", "MW_42"]; all three splits use the same list.
    wells = getattr(args, "wells", None)
    if wells is not None:
        extra["wells"] = wells
    min_length = getattr(args, "min_length", None)
    if min_length is not None:
        extra["min_length"] = min_length
    return extra


class _Dataset_GEMS_DK(Dataset_GEMS):
    """Dataset_GEMS pinned to the gems-dk source."""
    def __init__(self, *a, args, **kw):
        kw_dk = {**_DK_KW, **_shared_kwargs(args, "dynamic_cols_dk"), **kw}
        super().__init__(*a, args=args, **kw_dk)


class _Dataset_GEMS_GER(Dataset_GEMS):
    """Dataset_GEMS pinned to the gems-ger source."""
    def __init__(self, *a, args, **kw):
        kw_ger = {**_GER_KW, **_shared_kwargs(args, "dynamic_cols_ger"), **kw}
        super().__init__(*a, args=args, **kw_ger)


class _Dataset_GEMS_DK_Forecast(Dataset_GEMS_Forecast):
    """Real-ECMWF-forecast variant pinned to the gems-dk source."""
    def __init__(self, *a, args, **kw):
        kw_dk = {**_DK_KW, **_shared_kwargs(args, "dynamic_cols_dk")}
        kw_dk["forecast_dir"] = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        super().__init__(*a, args=args, **{**kw_dk, **kw})


class _Dataset_GEMS_GER_Forecast_Pure(Dataset_GEMS_Forecast):
    """Real-ECMWF-forecast on gems-ger for **all** splits (train/val/test).

    Generally unusable on its own: gems-ger data starts in 1991 and the
    forecast files start in 2013, so the train split (~70%) ends before
    forecast coverage and yields zero issuance-aligned windows. Use the
    ``ger_forecast`` mode (a mixed variant) instead unless you have a
    specific reason.
    """
    def __init__(self, *a, args, **kw):
        kw_ger = {**_GER_KW, **_shared_kwargs(args, "dynamic_cols_ger")}
        kw_ger["forecast_dir"] = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        super().__init__(*a, args=args, **{**kw_ger, **kw})


class _Dataset_GEMS_GER_Forecast:
    """Practical real-forecast mode for gems-ger.

    The forecast files only cover 2013+; with train_ratio ~0.7 the GER
    train split ends around 2014, so a strict forecast-window filter
    leaves no train data. This dispatcher uses shift-mode on the train
    split (so per-well scalers are fit on the full pre-2013 range too)
    and real forecasts on val/test (where forecast coverage is dense).
    """

    def __new__(cls, *a, args, flag, **kw):
        if flag == "train":
            return _Dataset_GEMS_GER(*a, args=args, flag=flag, **kw)
        return _Dataset_GEMS_GER_Forecast_Pure(*a, args=args, flag=flag, **kw)


class _Dataset_GEMS_HUS(Dataset_GEMS):
    """Dataset_GEMS pinned to the Husum source (yaml: root_path
    dataset/groundwater/husum). Daily like DK; pass resample: W for weekly."""
    def __init__(self, *a, args, **kw):
        kw_hus = {**_HUS_KW, **_shared_kwargs(args, "dynamic_cols_hus"), **kw}
        super().__init__(*a, args=args, **kw_hus)


class _Dataset_GEMS_HUS_Forecast(Dataset_GEMS_Forecast):
    """Real-ECMWF-forecast variant pinned to the Husum source. The forecast
    grid (47.5-57.5N, 5.5-15.5E) covers the Husum wells."""
    def __init__(self, *a, args, **kw):
        kw_hus = {**_HUS_KW, **_shared_kwargs(args, "dynamic_cols_hus")}
        kw_hus["forecast_dir"] = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        super().__init__(*a, args=args, **{**kw_hus, **kw})


def _build_combined_sources(args):
    """Construct the (DK, GER) source-config dicts for Dataset_GEMS_Combined.

    Roots/data paths come from yaml (``gems_dk_root`` / ``gems_ger_root`` /
    ``gems_dk_data`` / ``gems_ger_data``). The fixed per-source schema
    (file pattern, evap/precip col names, coord CRS, accumulated cols)
    comes from the ``_DK_KW`` / ``_GER_KW`` bundles defined above. Per-
    source ``dynamic_cols`` come from ``dynamic_cols_dk`` / ``dynamic_cols_ger``
    on yaml; both must give the same final column count so seq_x has a
    uniform width across batches.
    """
    dk_root = getattr(args, "gems_dk_root", "dataset/denmark_data")
    ger_root = getattr(args, "gems_ger_root", "dataset/GEMS-GER_data")
    dk_data = getattr(args, "gems_dk_data", "dynamic")
    ger_data = getattr(args, "gems_ger_data", "dynamic")

    dk_src = dict(_DK_KW, root_path=dk_root, data_path=dk_data,
                  dynamic_cols=getattr(args, "dynamic_cols_dk", None))
    ger_src = dict(_GER_KW, root_path=ger_root, data_path=ger_data,
                   dynamic_cols=getattr(args, "dynamic_cols_ger", None))
    return [dk_src, ger_src]


def _shared_combined_kwargs(args):
    """Globally-shared kwargs (resample, ext_forecast_length, wells) routed
    via the args object to the joint dataset constructor."""
    extra = dict(ext_forecast_length=getattr(args, "ext_forecast_length", 7))
    resample = getattr(args, "resample", None)
    if resample is not None:
        extra["resample"] = resample
    wells = getattr(args, "wells", None)
    if wells is not None:
        extra["wells"] = wells
    min_length = getattr(args, "min_length", None)
    if min_length is not None:
        extra["min_length"] = min_length
    return extra


class _Dataset_GEMS_DK_GER:
    """Joint DK + GER training (no real forecasts). Categorical encoders
    and the static scaler are fit on the union of both sources."""

    def __new__(cls, *, args, **kw):
        sources = _build_combined_sources(args)
        return Dataset_GEMS_Combined(
            args, sources=sources, **{**_shared_combined_kwargs(args), **kw}
        )


class _Dataset_GEMS_DK_GER_Forecast:
    """Joint DK + GER with real ECMWF forecasts on val/test only.

    Train uses shift-mode (so GER's pre-2013 history still contributes to
    scaler fitting and to the trained model); val/test use real per-(R, m)
    forecasts. Categorical encoders / static scaler are fit jointly in
    both halves.
    """

    def __new__(cls, *, args, flag, **kw):
        sources = _build_combined_sources(args)
        shared = _shared_combined_kwargs(args)
        if flag == "train":
            return Dataset_GEMS_Combined(args, sources=sources, flag=flag, **{**shared, **kw})
        forecast_dir = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        return Dataset_GEMS_Forecast(
            args, sources=sources, forecast_dir=forecast_dir, flag=flag,
            **{**shared, **kw},
        )


def _build_ger_hus_sources(args):
    """GER + Husum source dicts for Dataset_GEMS_Combined - the transfer
    pairing for evaluating (or jointly training) German models on the Husum
    wells. Fitting the categorical encoders / static scaler on the union is
    what keeps Husum statics in the same encoded space as GER training
    (Husum's categorical values are a subset of GER's, so the encoder
    integer mapping is unchanged).

    Husum ``dynamic_cols`` default to ``dynamic_cols_ger`` so the per-source
    feature widths match automatically. With evap_ref dropped at the GER
    source (_GER_KW drop_cols) every current GER column has a Husum
    counterpart; the guard below still catches stale lists (e.g. saved args
    from older evap_ref checkpoints).
    """
    ger_root = getattr(args, "gems_ger_root", "dataset/GEMS-GER_data")
    hus_root = getattr(args, "gems_hus_root", "dataset/groundwater/husum")
    ger_cols = getattr(args, "dynamic_cols_ger", None)
    hus_cols = getattr(args, "dynamic_cols_hus", None) or ger_cols

    if hus_cols:
        missing = [c for c in hus_cols if c not in HUS_DYNAMIC_CANONICAL]
        if missing:
            raise ValueError(
                f"Husum source cannot supply dynamic_cols {missing} "
                f"(available: {sorted(HUS_DYNAMIC_CANONICAL)}). Likely a "
                "checkpoint from before evap_ref was dropped from the GER "
                "source - retrain with the current column vocabulary."
            )

    ger_src = dict(_GER_KW, root_path=ger_root,
                   data_path=getattr(args, "gems_ger_data", "dynamic"),
                   dynamic_cols=ger_cols)
    hus_src = dict(_HUS_KW, root_path=hus_root,
                   data_path=getattr(args, "gems_hus_data", "dynamic"),
                   dynamic_cols=hus_cols)
    return [ger_src, hus_src]


def _build_dk_hus_sources(args):
    """DK + Husum source dicts -- the pairing that was missing.

    Husum was harmonized ONTO the DK/ERA5 schema by husum_harmonize.py, so this
    is the closest of the three combinations, not the exotic one: every column a
    DK run trains on has a Husum counterpart, and Husum's categorical statics
    are a subset of Denmark's (checked: no value occurs in Husum that DK does
    not have), so fitting the encoders on the union leaves the DK training
    encoding unchanged.

    It did not exist because the transfer story ran GER -> Husum; a DK-trained
    model scored on Husum simply had no class to be built from, and
    build_husum_eval_set fell through to its GER branch.
    """
    dk_root = getattr(args, "gems_dk_root", None) or getattr(
        args, "root_path", "dataset/denmark_data")
    hus_root = getattr(args, "gems_hus_root", "dataset/groundwater/husum")
    dk_cols = (getattr(args, "dynamic_cols_dk", None)
               or getattr(args, "dynamic_cols", None))
    hus_cols = getattr(args, "dynamic_cols_hus", None) or dk_cols

    if hus_cols:
        missing = [c for c in hus_cols if c not in HUS_DYNAMIC_CANONICAL]
        if missing:
            raise ValueError(
                f"Husum source cannot supply dynamic_cols {missing} "
                f"(available: {sorted(HUS_DYNAMIC_CANONICAL)})."
            )

    dk_src = dict(_DK_KW, root_path=dk_root,
                  data_path=getattr(args, "gems_dk_data", None)
                  or getattr(args, "data_path", "dynamic"),
                  dynamic_cols=dk_cols)
    hus_src = dict(_HUS_KW, root_path=hus_root,
                   data_path=getattr(args, "gems_hus_data", "dynamic"),
                   dynamic_cols=hus_cols)
    return [dk_src, hus_src]


class _Dataset_GEMS_DK_HUS:
    """Joint DK + Husum (no real forecasts)."""

    def __new__(cls, *, args, **kw):
        sources = _build_dk_hus_sources(args)
        return Dataset_GEMS_Combined(
            args, sources=sources, **{**_shared_combined_kwargs(args), **kw}
        )


class _Dataset_GEMS_DK_HUS_Forecast:
    """Joint DK + Husum with real ECMWF forecasts on val/test only.

    Mirrors _Dataset_GEMS_GER_HUS_Forecast: with every HUS_* well in
    ``args.holdout_wells`` the train pass only fits their per-well scalers and
    the test split carries their full series, i.e. zero-shot DK -> Husum.
    """

    def __new__(cls, *, args, flag, **kw):
        sources = _build_dk_hus_sources(args)
        shared = _shared_combined_kwargs(args)
        if flag == "train":
            return Dataset_GEMS_Combined(args, sources=sources, flag=flag,
                                         **{**shared, **kw})
        forecast_dir = getattr(args, "forecast_dir",
                               "dataset/denmark_data/ecmwf_forecast")
        return Dataset_GEMS_Forecast(
            args, sources=sources, forecast_dir=forecast_dir, flag=flag,
            **{**shared, **kw},
        )


class _Dataset_GEMS_GER_HUS:
    """Joint GER + Husum (no real forecasts). Encoders / static scaler fit
    on the union of both sources."""

    def __new__(cls, *, args, **kw):
        sources = _build_ger_hus_sources(args)
        return Dataset_GEMS_Combined(
            args, sources=sources, **{**_shared_combined_kwargs(args), **kw}
        )


class _Dataset_GEMS_GER_HUS_Forecast:
    """Joint GER + Husum with real ECMWF forecasts on val/test only (train
    uses shift-mode, mirroring _Dataset_GEMS_DK_GER_Forecast). This is the
    dataset transfer_eval.py builds for zero-shot GER -> Husum evaluation:
    with every HUS_* well in ``args.holdout_wells``, the train pass only fits
    their per-well scalers and the test split carries their full series."""

    def __new__(cls, *, args, flag, **kw):
        sources = _build_ger_hus_sources(args)
        shared = _shared_combined_kwargs(args)
        if flag == "train":
            return Dataset_GEMS_Combined(args, sources=sources, flag=flag, **{**shared, **kw})
        forecast_dir = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        return Dataset_GEMS_Forecast(
            args, sources=sources, forecast_dir=forecast_dir, flag=flag,
            **{**shared, **kw},
        )


def _build_dk_ger_hus_sources(args):
    """DK + GER + Husum source dicts - the eval pairing for scoring a
    combined-trained model on the Husum wells (encoders / static scaler are
    fit on the three-source union; Husum's categorical values are a subset
    of GER's, so the DK∪GER training encoding is preserved)."""
    sources = _build_combined_sources(args)
    hus_cols = (getattr(args, "dynamic_cols_hus", None)
                or getattr(args, "dynamic_cols_ger", None)
                or getattr(args, "dynamic_cols_dk", None))
    if hus_cols:
        missing = [c for c in hus_cols if c not in HUS_DYNAMIC_CANONICAL]
        if missing:
            raise ValueError(
                f"Husum source cannot supply dynamic_cols {missing} "
                f"(available: {sorted(HUS_DYNAMIC_CANONICAL)})."
            )
    sources.append(dict(
        _HUS_KW,
        root_path=getattr(args, "gems_hus_root", "dataset/groundwater/husum"),
        data_path=getattr(args, "gems_hus_data", "dynamic"),
        dynamic_cols=hus_cols,
    ))
    return sources


class _Dataset_GEMS_DK_GER_HUS:
    """Joint DK + GER + Husum (no real forecasts)."""

    def __new__(cls, *, args, **kw):
        sources = _build_dk_ger_hus_sources(args)
        return Dataset_GEMS_Combined(
            args, sources=sources, **{**_shared_combined_kwargs(args), **kw}
        )


class _Dataset_GEMS_DK_GER_HUS_Forecast:
    """DK + GER + Husum with real ECMWF forecasts on val/test only. Built by
    transfer_eval for zero-shot evaluation of combined-trained models on the
    Husum wells (all HUS_* ids in ``args.holdout_wells``)."""

    def __new__(cls, *, args, flag, **kw):
        sources = _build_dk_ger_hus_sources(args)
        shared = _shared_combined_kwargs(args)
        if flag == "train":
            return Dataset_GEMS_Combined(args, sources=sources, flag=flag, **{**shared, **kw})
        forecast_dir = getattr(args, "forecast_dir", "dataset/denmark_data/ecmwf_forecast")
        return Dataset_GEMS_Forecast(
            args, sources=sources, forecast_dir=forecast_dir, flag=flag,
            **{**shared, **kw},
        )


# dataset_mode (yaml) -> dataset class / dispatcher.
DATASET_MODES = {
    "dk": _Dataset_GEMS_DK,
    "ger": _Dataset_GEMS_GER,
    "hus": _Dataset_GEMS_HUS,
    "dk_forecast": _Dataset_GEMS_DK_Forecast,
    "ger_forecast": _Dataset_GEMS_GER_Forecast,
    "hus_forecast": _Dataset_GEMS_HUS_Forecast,
    "combined": _Dataset_GEMS_DK_GER,
    "combined_forecast": _Dataset_GEMS_DK_GER_Forecast,
    "dk_hus": _Dataset_GEMS_DK_HUS,
    "dk_hus_forecast": _Dataset_GEMS_DK_HUS_Forecast,
    "ger_hus": _Dataset_GEMS_GER_HUS,
    "ger_hus_forecast": _Dataset_GEMS_GER_HUS_Forecast,
    "combined_hus": _Dataset_GEMS_DK_GER_HUS,
    "combined_hus_forecast": _Dataset_GEMS_DK_GER_HUS_Forecast,
}


def make_real_forecast_factory(synth_mode: str, dataset_modes: dict | None = None):
    """Build the ``real_forecast_factory`` argument for GemsGerCallback.

    Looks up the shift-mode -> real-ECMWF-forecast pairing for the current
    training run. Returns a callable that takes the (post-infer_args) args
    object and constructs a flag='test' instance of the real-forecast
    dataset, or ``None`` if the current run is already a forecast-mode
    one (then the callback's real-forecast pass is a no-op).
    """
    from callbacks import GemsGerCallback  # local import avoids an import cycle

    dataset_modes = dataset_modes if dataset_modes is not None else DATASET_MODES
    real_mode = GemsGerCallback.SHIFT_TO_REAL.get(synth_mode)
    if real_mode is None:
        return None
    cls = dataset_modes.get(real_mode)
    if cls is None:
        return None

    def factory(args):
        try:
            return cls(
                args=args,
                root_path=getattr(args, "root_path", None),
                data_path=getattr(args, "data_path", None),
                size=[args.seq_len, args.label_len, args.pred_len],
                features=args.features,
                target=args.target,
                timeenc=args.timeenc,
                freq=args.freq,
                flag="test",
            )
        except Exception as e:  # noqa: BLE001
            print(f"[real-forecast eval] failed to build {real_mode!r} test set: {e!r}")
            return None
    return factory


def sample_holdout(config):
    """Sample held-out ('stand-in new') wells from the static file(s) matching
    the run's ``dataset_mode``, so the same machinery works for DK, GER, or the
    combined sources. Fraction + seed are config-driven (defaults 0.1 / 42) so
    every variant holds out the SAME wells; ``random_holdout_wells`` also
    restricts to wells that actually have a dynamic CSV."""
    mode = config.get("dataset_mode", "dk")
    frac = config.get("holdout_fraction", 0.1)
    seed = config.get("holdout_seed", 42)
    # holdout_fraction: 0 disables holdout entirely (random_holdout_wells
    # would otherwise floor at one well - fatal for tiny sources like the
    # 4-well Husum set, where the sampled well may be the only one trained).
    if not frac:
        return []

    def sample(src_kw, root, data_path):
        return random_holdout_wells(
            src_kw["static_filename"], fraction=frac, seed=seed,
            static_id_col=src_kw["static_id_col"], id_prefix=src_kw["id_prefix"],
            root_path=root, data_path=data_path,
        )

    if mode in ("dk", "dk_forecast"):
        return sample(_DK_KW, config.get("root_path", "dataset/denmark_data"),
                      config.get("data_path", "dynamic"))
    if mode in ("ger", "ger_forecast"):
        return sample(_GER_KW, config.get("root_path", "dataset/GEMS-GER_data"),
                      config.get("data_path", "dynamic"))
    if mode in ("hus", "hus_forecast"):
        return sample(_HUS_KW, config.get("root_path", "dataset/groundwater/husum"),
                      config.get("data_path", "dynamic"))
    if mode in ("ger_hus", "ger_hus_forecast"):
        ger = sample(_GER_KW, config.get("gems_ger_root", "dataset/GEMS-GER_data"),
                     config.get("gems_ger_data", "dynamic"))
        hus = sample(_HUS_KW, config.get("gems_hus_root", "dataset/groundwater/husum"),
                     config.get("gems_hus_data", "dynamic"))
        return ger + hus
    if mode in ("combined", "combined_forecast", "combined_hus", "combined_hus_forecast"):
        dk = sample(_DK_KW, config.get("gems_dk_root", "dataset/denmark_data"),
                    config.get("gems_dk_data", "dynamic"))
        ger = sample(_GER_KW, config.get("gems_ger_root", "dataset/GEMS-GER_data"),
                     config.get("gems_ger_data", "dynamic"))
        hus = (sample(_HUS_KW, config.get("gems_hus_root", "dataset/groundwater/husum"),
                      config.get("gems_hus_data", "dynamic"))
               if mode.startswith("combined_hus") else [])
        return dk + ger + hus
    return []
