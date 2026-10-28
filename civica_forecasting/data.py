"""Few-well datasets for a trained run.

``Dataset_GEMS`` is built for training: it globs every well of every source,
fits the static scaler on all of them, and loads the whole ECMWF grid. For
forecasting a handful of locations nearly all of that is wasted, and the one
part that looks necessary -- the static scaler -- is already in the checkpoint.

``load.py`` sets ``args.static_scaler`` so the run's saved static scaler is
reused rather than refit on the few wells loaded (refitting on five wells
would silently move every static input). Beyond that, the mixin below changes
two things, through hooks in ``gwl_forecast.data``:

* with ``open_horizon`` the test slice gets ``pred_len`` future rows, so the
  last window's encoder ends on the last observation and forecasts past it;
* the forecast variant reads only the grid cells nearest the requested wells.

Everything else -- per-well scaling, column harmonisation, window layout,
forecast injection -- is the unchanged training code path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from gwl_forecast.data import Dataset_GEMS, Dataset_GEMS_Forecast


def resample_rule(resample) -> str:
    """The pandas offset rows are spaced by; mirrors Dataset_GEMS."""
    if resample is None:
        return "D"
    return "W-MON" if str(resample).upper() == "W" else str(resample)


class _LocalMixin:
    """See the module docstring. ``open_horizon`` only acts on the test split.
    ``frames`` ({ts_id: daily DataFrame}, as a per-well CSV would hold) are
    used instead of reading those wells' files."""

    def __init__(self, *a, open_horizon: bool = False,
                 frames: dict[str, pd.DataFrame] | None = None, **kw):
        self.open_horizon = open_horizon
        self._frames = frames or {}
        super().__init__(*a, **kw)

    def _read_well(self, src: dict, ts_id: str) -> pd.DataFrame:
        if ts_id in self._frames:
            return self._frames[ts_id].copy()
        return super()._read_well(src, ts_id)

    def _load_source_static(self, src: dict):
        # A source's wells are found by listing its CSV files; frame-backed
        # wells have none, so they are added here.
        sdf, lon_lat, ts_ids = super()._load_source_static(src)
        extra = [w for w in self._frames
                 if w.startswith(src["id_prefix"]) and (self.wells is None or w in self.wells)]
        return sdf, lon_lat, sorted(set(ts_ids) | set(extra))

    def _extend_horizon(self, df_raw: pd.DataFrame, src: dict) -> pd.DataFrame:
        if not self.open_horizon or self.set_type != 2 or df_raw.empty:
            return df_raw
        rule = resample_rule(self.resample)
        future = pd.date_range(df_raw["date"].iloc[-1], periods=self.pred_len + 1,
                               freq=rule)[1:]
        # The model never reads observed covariates on horizon rows (the
        # decoder input zeroes them), but the forecast columns are copied from
        # them and ARE read as known-future inputs. Without a real forecast the
        # honest stand-in is the well's own seasonal climatology. The ECMWF
        # variant overwrites these rows with the ensemble wherever an issuance
        # lines up.
        weekly = rule.startswith("W")
        season = (lambda d: d.dt.isocalendar().week.astype(int)) if weekly else (
            lambda d: d.dt.dayofyear)
        cols = [c for c in df_raw.select_dtypes("number").columns if c != self.target]
        clim = df_raw[cols].groupby(season(df_raw["date"]).values).mean()
        pad = pd.DataFrame({"date": future})
        pad_season = season(pad["date"]).values
        filled = clim.reindex(pad_season).fillna(df_raw[cols].mean())
        pad[cols] = filled.to_numpy()
        for c in df_raw.columns.difference([*cols, "date", self.target]):
            pad[c] = df_raw[c].iloc[-1]
        pad[self.target] = np.nan
        return pd.concat([df_raw, pad[df_raw.columns]], ignore_index=True)


class LocalDataset(_LocalMixin, Dataset_GEMS):
    """Plain (shift-mode) windows over a few wells. On a forecast-trained run
    the known-future columns carry the measured weather -- perfect foresight
    for hindcasts, climatology on the open horizon."""


class LocalForecastDataset(_LocalMixin, Dataset_GEMS_Forecast):
    """ECMWF-ensemble windows over a few wells, reading only their grid cells."""

    def _forecast_cache_key(self) -> tuple:
        return super()._forecast_cache_key() + (frozenset(self.wells or ()),)

    def _forecast_subset(self, da: xr.DataArray) -> xr.DataArray:
        if not self.wells:
            return da
        lon_lat = pd.concat([self._load_source_static(s)[1] for s in self._sources])
        lon_lat = lon_lat[~lon_lat.index.duplicated()]
        ll = lon_lat[lon_lat.index.isin(self.wells)].dropna()
        if ll.empty:
            return da
        lats, lons = da.latitude.values, da.longitude.values
        # The nearest cell of each well on the full grid is kept, so the
        # nearest-cell lookup on the subset lands on the same cell.
        lat_idx = sorted({int(np.argmin(np.abs(lats - v))) for v in ll["lat"]})
        lon_idx = sorted({int(np.argmin(np.abs(lons - v))) for v in ll["lon"]})
        return da.isel(latitude=lat_idx, longitude=lon_idx)
