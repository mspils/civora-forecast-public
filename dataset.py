import glob
import os
import re
import warnings
from pathlib import Path
from typing import Any
from tqdm import tqdm

import numpy as np
import pandas as pd
import torch
import xarray as xr
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset


from forecastlib.utils.timefeatures import get_data_stamp, time_features, time_features_from_frequency_str

#in bot sets, and look reasonable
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
    if fraction is not None:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        n = max(1, int(round(fraction * len(ids))))
    n = min(int(n), len(ids))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(np.asarray(ids), size=n, replace=False)
    return sorted(chosen.tolist())

class Dataset_GEMSDK(Dataset):
    def __init__(
        self,
        args,
        root_path,
        data_path,
        flag="train",
        size=(144, 48, 48),
        features="MS",
        target="GWL",
        timeenc=0,
        freq="D",
    ) -> None:
        # size [seq_len, label_len, pred_len]
        self.args = args
        if size is None:
            self.seq_len = 144
            self.label_len = 48
            self.pred_len = 48
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ["train", "val", "test"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]
        self.train_ratio = getattr(args, "train_ratio", 0.7)
        self.val_ratio = getattr(args, "val_ratio", 0.2)
        self.train_end = getattr(args, "train_end", None)
        if self.train_end is not None:
            self.train_end = pd.to_datetime(self.train_end)

        if self.set_type == 0:
            self.dynamic_scalers: dict[str, StandardScaler] = {}
        else:
            self.dynamic_scalers = args.dynamic_scalers

        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path  # folder path
        self.static_path = os.path.join(root_path, "static/static_features_dk.csv")

        self.diff = getattr(args, "diff", False)
        self.__read_data__()

        # Share per-well scalers back through args so val/test can pick them up
        if self.set_type == 0:
            args.dynamic_scalers = self.dynamic_scalers

        # Combined scaler kept for downstream API compatibility. Dynamic features
        # are already per-well normalised (~N(0,1)), so the dynamic block is
        # identity; only the static block carries real statistics.
        self.scaler = StandardScaler()
        n_dynamic = next(iter(self.dynamic_scalers.values())).mean_.shape[0]
        self.scaler.mean_ = np.concat([np.zeros(n_dynamic), self.scaler_static.mean_])
        self.scaler.scale_ = np.concat([np.ones(n_dynamic), self.scaler_static.scale_])

    def __read_data__(self):
        import glob

        # Get all DK files
        mw_files = glob.glob(os.path.join(self.root_path, self.data_path, "DK_*.csv"))
        self.ts_ids = sorted([os.path.basename(f).replace(".csv", "") for f in mw_files])

        self.train_ids = self.ts_ids
        self.val_ids = self.ts_ids
        self.test_ids = self.ts_ids

        #TODO implement leaving out some wells
        if self.set_type == 0:
            relevant_mws = self.train_ids
        elif self.set_type == 1:
            relevant_mws = self.val_ids
        else:
            relevant_mws = self.test_ids

        self.well_data = {}
        self.mw_list = []
        self.cutoffs = [0]

        static_df = pd.read_csv(self.static_path, index_col=0)
        # Build "DK_X" index to match file names
        static_df["ts_id"] = "DK_" + static_df["ts_id"].astype(int).astype(str)
        static_df.set_index("ts_id", inplace=True)

        static_df.drop(
            ["lon", "lat", "loc_id", "HYRAUM_MHD", "PreState"],
            axis=1,
            inplace=True,
        )

        categorical_cols = [
            "HUEK250_RT",
            "HUEK250_CT",
            "HUEK250_DC",
            "HUEK250_GC",
        ]
        self.encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            static_df[col] = le.fit_transform(static_df[col].astype(str))
            self.encoders[col] = le

        valid_train_mws = [m for m in self.train_ids if m in static_df.index]
        static_train = static_df.loc[valid_train_mws]
        self.scaler_static = StandardScaler().fit(static_train.values)
        static_df = pd.DataFrame(
            self.scaler_static.transform(static_df), columns=static_df.columns, index=static_df.index
        )

        for ts_id in tqdm(relevant_mws,desc="Loading data"):
            df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path, f"{ts_id}.csv"), index_col=0)
            df_raw.index = pd.to_datetime(df_raw.index, utc=True).tz_localize(None).normalize()
            df_raw.index.name = "date"
            df_raw = df_raw.reset_index()

            n = len(df_raw)
            if self.train_end is not None:
                train_cut = int((df_raw["date"] <= self.train_end).sum())
            else:
                train_cut = int(n * self.train_ratio)
            val_cut = train_cut + int(n * self.val_ratio)

            if self.set_type == 0:
                df_raw = df_raw.iloc[:train_cut]
            elif self.set_type == 1:
                df_raw = df_raw.iloc[train_cut:val_cut]
            else:
                df_raw = df_raw.iloc[val_cut:]

            if ts_id not in static_df.index:
                print(f"Skipping {ts_id}, no static")
                continue
            static_row = static_df.loc[ts_id]
            static_features = static_row.values

            if self.diff:
                cols = [self.target] if self.features in ["S", "MS"] else list(df_raw.columns[1:])
                df_diff = df_raw[cols].diff()
                df_diff.iloc[0] = 0
                df_diff.columns = df_diff.columns + "_d1"
                df_raw = pd.concat([df_raw, df_diff], axis=1)

            cols = list(df_raw.columns)
            cols.remove("date")
            df_raw = df_raw[["date", *cols]]

            if self.features in {"M", "MS"}:
                cols_data = df_raw.columns[1:]
                df_data = df_raw[cols_data]
            elif self.features == "S" and self.diff:
                df_data = df_raw[[self.target, f"{self.target}_d1"]]
            else:
                df_data = df_raw[[self.target]]
            #TODO this probably should be a number of different
            if self.set_type == 0:
                self.dynamic_scalers[ts_id] = StandardScaler().fit(df_data.values)

            df_stamp = df_raw[["date"]]
            df_stamp["date"] = pd.to_datetime(df_stamp.date)
            data_stamp = get_data_stamp(df_stamp, self.timeenc, self.freq)

            data_stamp = torch.tensor(data_stamp, dtype=torch.float32)

            num_windows = len(df_data.values) - self.seq_len - self.pred_len + 1
            if num_windows > 0:
                self.well_data[ts_id] = {
                    "data_x": df_data.values,
                    "data_stamp": data_stamp,
                    "width_dynamic": df_data.values.shape[1],
                    "static": static_features,
                    "data_x_raw": df_raw.set_index("date"),
                }

                self.mw_list.append(ts_id)
                self.cutoffs.append(self.cutoffs[-1] + num_windows)

        for ts_id in self.mw_list:
            self.well_data[ts_id]["data_x"] = torch.tensor(
                self.dynamic_scalers[ts_id].transform(self.well_data[ts_id]["data_x"]),
                dtype=torch.float32,
            )

    @property
    def data_x_raw(self):
        first_well = next(iter(self.well_data.keys()))
        return self.well_data[first_well]["data_x_raw"]



    def __getitem__(self, index):
        for j in range(len(self.cutoffs) - 1):
            if index < self.cutoffs[j + 1]:
                ts_id = self.mw_list[j]
                i = index - self.cutoffs[j]
                break
        data = self.well_data[ts_id]

        s_begin = i
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = data["data_x"][s_begin:s_end]
        seq_y = data["data_x"][r_begin:r_end]
        seq_x_mark = data["data_stamp"][s_begin:s_end]
        seq_y_mark = data["data_stamp"][r_begin:r_end]

        if self.diff:
            if self.features == "M":
                seq_x[0, data["width_dynamic"] // 2 :] = 0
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
        "accumulated_cols", "dynamic_cols",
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
        ext_forecast_length=7,
        coord_cols=("lon", "lat"),
        coord_crs="EPSG:4326",
        dynamic_cols=None,
        resample=None,
        accumulated_cols=None,
        rename=None,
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

        # Globally-shared params (apply to every source).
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
                "rename": rename,
            }]
        self._sources = [self._normalize_source(s) for s in sources]

        self.diff = getattr(args, "diff", False)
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
        n_dynamic = next(iter(self.dynamic_scalers.values())).mean_.shape[0]
        n_static = self.scaler_static.mean_.shape[0]
        self.scaler.mean_ = np.concat([np.zeros(n_dynamic), self.scaler_static.mean_])
        self.scaler.scale_ = np.concat([np.ones(n_dynamic), self.scaler_static.scale_])

        # Expose the feature-index layout for models that need it (e.g. the
        # TemporalFusionTransformer's TFTEmbedding). __getitem__ concats
        # [dynamic, static] along the last axis, so observed sits at the
        # front and static at the back. Setting these on args lets the model
        # skip the hardcoded datatype_dict lookup.
        self.observed_pos = list(range(n_dynamic))
        self.static_pos = list(range(n_dynamic, n_dynamic + n_static))
        args.observed_pos = self.observed_pos
        args.static_pos = self.static_pos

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
        if out.get("rename") is not None:
            out["rename"] = dict(out["rename"])
        return out

    # ------------------------------------------------------------------
    # Overridable hooks
    # ------------------------------------------------------------------
    def _fill_forecast_cols(self, df_raw: pd.DataFrame, lon, lat,
                            *, evap_col: str, precip_col: str) -> pd.DataFrame:
        """Shift-mode forecast: pred[t] = measured[t + ext_forecast_length].
        The last ``ext`` rows fall back to the current-day value.
        ``evap_col`` / ``precip_col`` are passed explicitly so multi-source
        loading can use each source's own column names."""
        ext = self.ext_forecast_length
        for col in (evap_col, precip_col):
            if col not in df_raw.columns:
                raise ValueError(
                    f"Missing forecast source column '{col}' in {list(df_raw.columns)}"
                )
        df_raw["evaporation_pred"] = df_raw[evap_col].shift(-ext).fillna(df_raw[evap_col])
        df_raw["precipitation_pred"] = df_raw[precip_col].shift(-ext).fillna(df_raw[precip_col])
        return df_raw

    def _window_starts(self, df_raw: pd.DataFrame) -> list[int]:
        """Return the valid ``s_begin`` indices for one (already-split) well.
        Base class allows every position that yields a full window."""
        n = len(df_raw)
        last = n - self.seq_len - self.pred_len + 1
        return list(range(max(0, last)))

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Per-source static loading (used by __read_data__).
    # ------------------------------------------------------------------
    def _load_source_static(self, src: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        """Load one source's static file, convert coords to lon/lat, filter
        to STATIC_COLS, and enumerate its well file list (after the optional
        ``wells`` filter). Returns ``(static_df, lon_lat_df, ts_ids)``."""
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
        for src in self._sources:
            sdf, ll, tids = self._load_source_static(src)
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
        self.scaler_static = StandardScaler().fit(static_train.values)
        static_df = pd.DataFrame(
            self.scaler_static.transform(static_df),
            columns=static_df.columns,
            index=static_df.index,
        )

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
        skipped_no_windows = 0

        # Stage 3: per-well dynamic processing. Each well's source dict
        # supplies its own evap_col / precip_col / dynamic_cols /
        # accumulated_cols, so DK and GER rows keep correct units.
        for ts_id in tqdm(relevant_mws, desc="Loading data"):
            src = self._ts_id_to_src[ts_id]
            if ts_id not in static_df.index:
                skipped_no_static += 1
                continue

            df_raw = pd.read_csv(
                os.path.join(src["root_path"], src["data_path"], f"{ts_id}.csv"),
                index_col=0,
            )
            df_raw.index = pd.to_datetime(df_raw.index, utc=True).tz_localize(None).normalize()
            df_raw.index.name = "date"
            df_raw = df_raw.reset_index()

            if df_raw.isna().any().any():
                warnings.warn(f"NaNs found in {ts_id}, skipping")
                continue

            # Per-source rename: maps source-specific columns to canonical
            # ones so DK and GER share a uniform column vocabulary in
            # combined training (downstream config uses the canonical names).
            if src.get("rename"):
                df_raw = df_raw.rename(columns=src["rename"])

            # Optional resampling (this source's accumulated_cols decide
            # which columns sum vs. mean).
            if self.resample is not None:
                rule = "W-MON" if str(self.resample).upper() == "W" else self.resample
                acc = set(src["accumulated_cols"])
                df_raw = df_raw.set_index("date")
                agg = {c: ("sum" if c in acc else "mean") for c in df_raw.columns}
                df_raw = df_raw.resample(rule).agg(agg)
                df_raw = df_raw.dropna(subset=[self.target]).reset_index()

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
            if not is_holdout:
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

            lon = self._lon_lat.loc[ts_id, "lon"] if ts_id in self._lon_lat.index else None
            lat = self._lon_lat.loc[ts_id, "lat"] if ts_id in self._lon_lat.index else None
            df_raw = self._fill_forecast_cols(
                df_raw, lon, lat,
                evap_col=src["evap_col"], precip_col=src["precip_col"],
            )

            # Per-source dynamic_cols filter; the two forecast cols stay
            # at the end so Dataset_GEMS_Forecast can address them via -2/-1.
            dyn = src.get("dynamic_cols")
            if dyn is not None:
                forecast_cols = ["evaporation_pred", "precipitation_pred"]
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
                # we won't emit train windows below.
                self.dynamic_scalers[ts_id] = StandardScaler().fit(df_data.values)
                if is_holdout:
                    continue

            df_stamp = df_raw[["date"]]
            df_stamp["date"] = pd.to_datetime(df_stamp.date)
            data_stamp = get_data_stamp(df_stamp, self.timeenc, self.freq)
            data_stamp = torch.tensor(data_stamp, dtype=torch.float32)

            window_starts = self._window_starts(df_raw)
            if window_starts:
                self.well_data[ts_id] = {
                    "data_x": df_data.values, #TODO hier direkt normalisierte werte reinschreiben
                    "data_stamp": data_stamp,
                    "width_dynamic": df_data.values.shape[1],
                    "static": static_features,
                    "data_x_raw": df_raw.set_index("date"),
                    "window_starts": window_starts,
                }
                self.mw_list.append(ts_id)
                self.cutoffs.append(self.cutoffs[-1] + len(window_starts))
            else:
                skipped_no_windows += 1

        for ts_id in self.mw_list:
            self.well_data[ts_id]["data_x"] = torch.tensor(
                self.dynamic_scalers[ts_id].transform(self.well_data[ts_id]["data_x"]),
                dtype=torch.float32,
            )

        # Summary of dropped wells so silent skips become visible.
        dropped = skipped_no_static + skipped_short + skipped_no_windows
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
            print(f"[{type(self).__name__} {self._flag}] dropped {dropped}/{len(relevant_mws)} wells: "
                  + ", ".join(parts))

    @property
    def data_x_raw(self):
        first_well = next(iter(self.well_data.keys()))
        return self.well_data[first_well]["data_x_raw"]

    def __getitem__(self, index):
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
    """

    def __init__(self, *args, forecast_dir, **kwargs):
        self.forecast_dir = Path(forecast_dir)
        self._evap_fc_da: xr.DataArray | None = None
        self._precip_fc_da: xr.DataArray | None = None
        self._issuance_dates: pd.DatetimeIndex | None = None
        super().__init__(*args, **kwargs)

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
        loaded: list[xr.DataArray] = []
        max_n = 1
        for p in paths:
            ds = xr.open_dataset(p, engine="netcdf4")
            da = ds[list(ds.data_vars)[0]]
            if "number" not in da.dims:
                da = da.expand_dims(number=[0])
            max_n = max(max_n, da.sizes["number"])
            loaded.append(da)

        padded: list[xr.DataArray] = []
        for da in loaded:
            cur_n = da.sizes["number"]
            if cur_n < max_n:
                da = da.pad(number=(0, max_n - cur_n), constant_values=np.nan)
                da = da.assign_coords(number=np.arange(max_n))
            padded.append(da.load())
        out = xr.concat(padded, dim="forecast_reference_time")
        return out.sortby("forecast_reference_time")

    def _init_extra(self) -> None:
        self._evap_fc_da = self._load_forecast_da("evaporation")
        self._precip_fc_da = self._load_forecast_da("total_precipitation")
        ref = pd.to_datetime(self._evap_fc_da.forecast_reference_time.values).normalize()

        # Dim order from the netcdf: (number, ref, period, lat, lon).
        # Cumulative-since-R -> daily increments along the period axis.
        evap_arr = np.diff(self._evap_fc_da.values, axis=2, prepend=0.0)
        precip_arr = np.diff(self._precip_fc_da.values, axis=2, prepend=0.0)

        # Weekly mode: aggregate the daily increments into 7-day sums and
        # restrict issuances to those that fall on the Monday week anchor,
        # so weekly-lead 1 (R+1..R+7) lines up exactly with the data's
        # next Monday-anchored bin.
        if self.resample is not None:
            rule = "W-MON" if str(self.resample).upper() == "W" else self.resample
            if rule != "W-MON":
                raise ValueError(
                    f"Dataset_GEMS_Forecast only supports Monday-anchored weekly "
                    f"resampling (W or W-MON); got {self.resample!r}."
                )
            # Drop the last (n_period % 7) leftover days; reshape to 7-day bins.
            n_period = evap_arr.shape[2]
            n_weeks = n_period // 7
            n_trim = n_weeks * 7
            evap_arr = evap_arr[:, :, :n_trim].reshape(
                *evap_arr.shape[:2], n_weeks, 7, *evap_arr.shape[3:]
            ).sum(axis=3)
            precip_arr = precip_arr[:, :, :n_trim].reshape(
                *precip_arr.shape[:2], n_weeks, 7, *precip_arr.shape[3:]
            ).sum(axis=3)
            # Keep only Monday issuances; with anchor = R, lead-1 week
            # (R+1..R+7) spans Tue..next-Monday and matches the W-MON bin.
            monday_mask = ref.dayofweek == 0
            evap_arr = evap_arr[:, monday_mask]
            precip_arr = precip_arr[:, monday_mask]
            ref = ref[monday_mask]

        self._issuance_dates = pd.DatetimeIndex(ref)
        self._evap_daily = torch.tensor(evap_arr, dtype=torch.float32)
        self._precip_daily = torch.tensor(precip_arr, dtype=torch.float32)
        self._fc_lats = self._evap_fc_da.latitude.values
        self._fc_lons = self._evap_fc_da.longitude.values

    def _nearest_grid(self, lon: float, lat: float) -> tuple[int, int]:
        lat_idx = int(np.argmin(np.abs(self._fc_lats - lat)))
        lon_idx = int(np.argmin(np.abs(self._fc_lons - lon)))
        return lat_idx, lon_idx

    # ------------------------------------------------------------------
    # Overrides: build per-sample (s_begin, R_idx, m_idx) triples after the
    # base class has laid down the shift-mode baseline data_x.
    # ------------------------------------------------------------------
    def __read_data__(self):
        super().__read_data__()
        # _evap_daily was already aggregated to weekly bins (or left daily)
        # in _init_extra; use its actual shape so the limit is consistent
        # with the configured resample mode.
        n_period = int(self._evap_daily.shape[2])
        unit = "weeks" if self.resample else "days"
        if self.pred_len > n_period:
            raise ValueError(
                f"pred_len={self.pred_len} exceeds available forecast horizon ({n_period} {unit})"
            )

        issuance_np = self._issuance_dates.values.astype("datetime64[ns]")
        # Precompute per-grid-cell "valid ensemble member" masks at the
        # required pred_len. Shape after slicing: (n_ens, n_ref, n_lat, n_lon).
        evap_head = self._evap_daily[:, :, :self.pred_len]
        precip_head = self._precip_daily[:, :, :self.pred_len]
        nan_mask = torch.isnan(evap_head).any(dim=2) | torch.isnan(precip_head).any(dim=2)  # (ens, ref, lat, lon)

        new_mw_list: list[str] = []
        new_cutoffs = [0]

        for ts_id in tqdm(self.mw_list, desc="Forecast samples"):
            data = self.well_data[ts_id]
            df = data["data_x_raw"]
            n = len(df)

            if ts_id not in self._lon_lat.index or "lon" not in self._lon_lat.columns:
                del self.well_data[ts_id]
                continue
            lon = float(self._lon_lat.loc[ts_id, "lon"])
            lat = float(self._lon_lat.loc[ts_id, "lat"])
            lat_idx, lon_idx = self._nearest_grid(lon, lat)

            # Find all (s_begin, R_idx, m_idx) triples yielding valid windows
            # with non-NaN forecasts at this grid cell. R lands on the last
            # input row, so s_begin = row_idx - seq_len + 1; the forecast
            # must cover pred_len leads beyond the issuance row.
            dates = df.index.values.astype("datetime64[ns]")
            valid_cell = ~nan_mask[:, :, lat_idx, lon_idx].numpy()  # (ens, ref)
            windows: list[tuple[int, int, int]] = []
            for R_idx, R in enumerate(issuance_np):
                rows = np.where(dates == R)[0]
                if len(rows) == 0:
                    continue
                row_idx = int(rows[0])
                s_begin = row_idx - self.seq_len + 1
                if s_begin < 0 or row_idx + 1 + self.pred_len > n:
                    continue
                # Members without padded NaN at this grid cell.
                for m in np.where(valid_cell[:, R_idx])[0]:
                    windows.append((s_begin, R_idx, int(m)))

            if windows:
                # Store only the grid index + per-well scaler params; the
                # actual forecast tensors are global (see _init_extra).
                sc = self.dynamic_scalers[ts_id]
                data["window_starts"] = windows
                data["lat_idx"] = lat_idx
                data["lon_idx"] = lon_idx
                data["scaler_evap"] = (float(sc.mean_[-2]), float(sc.scale_[-2]))
                data["scaler_precip"] = (float(sc.mean_[-1]), float(sc.scale_[-1]))
                new_mw_list.append(ts_id)
                new_cutoffs.append(new_cutoffs[-1] + len(windows))
            else:
                del self.well_data[ts_id]

        self.mw_list = new_mw_list
        self.cutoffs = new_cutoffs

    def __getitem__(self, index):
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

        seq_x = data["data_x"][s_begin:s_end].clone()
        seq_y = data["data_x"][r_begin:r_end]
        seq_x_mark = data["data_stamp"][s_begin:s_end]
        seq_y_mark = data["data_stamp"][r_begin:r_end]

        # Inject per-(R, m) forecast into the last pred_len rows of seq_x
        # at the evaporation_pred / precipitation_pred columns (-2 / -1).
        # Forecast tensors are global (shape (ens, ref, period, lat, lon));
        # we index them with the well's grid cell + (R, m), then scale into
        # the well's normalised space.
        forecast_start_idx = self.seq_len - self.pred_len
        if forecast_start_idx >= 0:
            lat_idx, lon_idx = data["lat_idx"], data["lon_idx"]
            raw_e = self._evap_daily[m_idx, R_idx, :self.pred_len, lat_idx, lon_idx]
            raw_p = self._precip_daily[m_idx, R_idx, :self.pred_len, lat_idx, lon_idx]
            em, es = data["scaler_evap"]
            pm, ps = data["scaler_precip"]
            seq_x[forecast_start_idx:forecast_start_idx + self.pred_len, -2] = (raw_e - em) / es
            seq_x[forecast_start_idx:forecast_start_idx + self.pred_len, -1] = (raw_p - pm) / ps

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
