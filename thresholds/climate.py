"""ERA5 climate anomaly of an observation window.

The benchmark's diagnosis was that the dominant error in estimating a well's
long-run distribution from a short stub is *which year* the stub happened to
cover, not which season. This module turns that into a number: how wet or dry
the stub's window was, relative to the same calendar window in every other year
ERA5 covers (2005-2026).

The index is cumulative recharge, ``P - PET``, over the window. ERA5's
``potential_evaporation_sum`` is already negative, so recharge is simply
``tp + pev``. It is expressed as a z-score against the climatological
distribution of that same calendar window, so it is directly comparable across
wells, window lengths and start dates.

    idx = ClimateIndex("dataset/denmark_data/era5_dk")
    z = idx.anomaly(lon, lat, pd.Timestamp("2025-11-05"), pd.Timestamp("2026-06-09"))

The DK ERA5 box is 15x31 cells, so the whole 21-year daily record for both
variables is ~28 MB and is loaded once. Window sums come from a per-cell
cumulative sum, making each query O(1) and the climatology O(n_years).
"""

from __future__ import annotations

import glob
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

PRECIP_VAR = "total_precipitation_sum"
PET_VAR = "potential_evaporation_sum"


class ClimateIndex:
    def __init__(self, era5_dir, precip_var=PRECIP_VAR, pet_var=PET_VAR):
        self.era5_dir = era5_dir
        pr = self._load(precip_var)
        pet = self._load(pet_var)
        # Align on the intersection; ERA5 years can be delivered unevenly.
        common = pr.indexes["valid_time"].intersection(pet.indexes["valid_time"])
        pr, pet = pr.sel(valid_time=common), pet.sel(valid_time=common)

        # tp + pev: pev is negative, so this is precipitation minus potential ET.
        rech = (pr + pet).values.astype("float64")     # [time, lat, lon], metres/day
        self.dates = pd.DatetimeIndex(pd.to_datetime(common)).normalize()
        self.lats = pr["latitude"].values
        self.lons = pr["longitude"].values
        # Leading zero row so window_sum is a plain difference of two entries.
        self.cum = np.concatenate(
            [np.zeros((1,) + rech.shape[1:]), np.nancumsum(rech, axis=0)], axis=0
        )
        self._pos = pd.Series(np.arange(len(self.dates)), index=self.dates)

    def _load(self, var):
        files = sorted(glob.glob(os.path.join(self.era5_dir, f"era5_*_{var}.nc")))
        if not files:
            raise FileNotFoundError(f"no ERA5 files for {var!r} in {self.era5_dir}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = xr.open_mfdataset(files, combine="by_coords")
        da = ds[list(ds.data_vars)[0]].load()
        da = da.assign_coords(valid_time=pd.to_datetime(da["valid_time"].values).normalize())
        return da.groupby("valid_time").mean()

    @property
    def span(self):
        return self.dates.min(), self.dates.max()

    def cell(self, lon, lat):
        """Nearest grid cell indices for a well location."""
        return int(np.abs(self.lats - lat).argmin()), int(np.abs(self.lons - lon).argmin())

    def window_sum(self, ilat, ilon, start, end):
        """Cumulative recharge (mm) over ``[start, end)``; NaN if not fully covered."""
        lo, hi = self.dates[0], self.dates[-1]
        if start < lo or end > hi + pd.Timedelta(days=1):
            return np.nan
        i0 = int(self._pos.index.searchsorted(start))
        i1 = int(self._pos.index.searchsorted(end))
        if i1 <= i0:
            return np.nan
        return 1000.0 * (self.cum[i1, ilat, ilon] - self.cum[i0, ilat, ilon])

    def anomaly(self, lon, lat, start, end, min_years=8):
        """z-score of the window's recharge against the same calendar window
        in every other year ERA5 covers.

        Returns ``(z, value_mm, n_years, percentile)``; ``z`` is NaN when the
        window is not fully inside the ERA5 record or too few reference years
        exist. Comparing a truncated window against full-length ones is the
        easy way to get this badly wrong, so every reference window is built
        with the *same day count* as the query.
        """
        ilat, ilon = self.cell(lon, lat)
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        n_days = (end - start).days
        if n_days <= 0:
            return np.nan, np.nan, 0, np.nan

        value = self.window_sum(ilat, ilon, start, end)
        lo, hi = self.dates[0], self.dates[-1]

        ref = []
        for year in range(lo.year, hi.year + 1):
            try:
                s = start.replace(year=year)
            except ValueError:      # 29 Feb in a non-leap year
                continue
            e = s + pd.Timedelta(days=n_days)
            v = self.window_sum(ilat, ilon, s, e)
            if np.isfinite(v):
                ref.append(v)

        ref = np.asarray(ref, dtype=float)
        if len(ref) < min_years or not np.isfinite(value):
            return np.nan, value, len(ref), np.nan
        sd = ref.std(ddof=1)
        z = (value - ref.mean()) / sd if sd > 0 else 0.0
        pct = 100.0 * (ref < value).mean()
        return float(z), float(value), int(len(ref)), float(pct)
