"""How wet was the window a sensor happened to observe?

A seven-month record is not a sample of the climate; it is a sample of *one*
recharge season. The largest single error in estimating a well's long-run
distribution from a short one is not which months were seen but which **year**,
so the model needs to be told where its window sat in the climatological
distribution -- otherwise it must apply one average correction to a wet install
and a dry one alike.

The feature is deliberately dimensionless: the z-score of window recharge
against the *same calendar window* in every other available year, computed per
well. Standardising per well and per window cancels most of the difference
between the two underlying weather products, which matters because the backend
is chosen by data availability rather than preference:

``Era5Backend`` (DK)
    ``era5_dk`` covers 2005-2026, i.e. longer than every Danish groundwater
    record, which is the only reason conditioning a stub on climate is possible
    at all. Recharge is ``1000 * (tp + pev)`` mm/day -- ``pev`` is stored as
    *negative* metres, verified at -521 mm/yr against +902 mm/yr of rainfall.

``BundledBackend`` (GER)
    The German grid is outside the ERA5 box, but every GER series already ships
    with its own HYRAS/DWD meteo. Recharge is ``HYRAS_pr - 7.0 * DWD_evapo_p``
    mm/week. **The 7.0 is not a typo:** ``HYRAS_pr`` is a weekly *sum* (689-910
    mm/yr, correct for Germany) while ``DWD_evapo_p`` is a weekly *mean of daily*
    values (80-88 mm/yr, x7 = 557-615 mm/yr, correct German PET).
    ``dataset.py::_GER_UNIT_SCALE`` omits that factor; harmless there because
    per-well scaling absorbs a constant on one column, fatal in a P-PET difference.

Denmark cannot use the bundled route: a well's meteo columns are exactly as long
as its own GWL record, so ``dynamic_all/DK_35230.csv`` is 202 rows and could
never yield a climatology for the very wells that need one.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from civica import paths

#: A window standardised against fewer reference years than this is reported as
#: missing rather than as a confident zero.
MIN_REF_YEARS = 8


@dataclass(frozen=True)
class Anomaly:
    """Where one window sat in its own climatological distribution."""

    z: float
    value_mm: float
    n_ref_years: int
    pct: float
    backend: str

    @classmethod
    def missing(cls, backend: str) -> Anomaly:
        return cls(np.nan, np.nan, 0, np.nan, backend)


def _same_window_other_years(start: pd.Timestamp, n_days: int,
                             lo: pd.Timestamp, hi: pd.Timestamp):
    """The same calendar window in every year the record covers.

    Same *day count*, not same end date, so a leap year does not silently hand
    one window an extra day of rain.
    """
    for year in range(lo.year, hi.year + 1):
        try:
            s = start.replace(year=year)
        except ValueError:          # 29 Feb in a non-leap year
            s = start.replace(year=year, day=28)
        e = s + pd.Timedelta(days=n_days)
        if s >= lo and e <= hi:
            yield s, e


def _standardise(target: float, reference: list[float], backend: str) -> Anomaly:
    ref = np.asarray(reference, dtype=float)
    ref = ref[np.isfinite(ref)]
    if not np.isfinite(target) or len(ref) < MIN_REF_YEARS:
        return Anomaly.missing(backend)
    sd = float(ref.std(ddof=1))
    z = (target - float(ref.mean())) / sd if sd > 0 else 0.0
    return Anomaly(z=float(z), value_mm=float(target), n_ref_years=len(ref),
                   pct=float((ref < target).mean()), backend=backend)


class Era5Backend:
    """Gridded P-PET for Denmark, with O(1) window sums.

    The grid is loaded once and cumulatively summed along time, so a window sum
    is two array lookups rather than a slice-and-sum. With ~20 k windows to
    evaluate that is the difference between seconds and an afternoon.
    """

    name = "era5"

    def __init__(self, era5_dir=paths.DK_ERA5_DIR, zarr_path=None):
        self.dir = era5_dir
        self.zarr_path = zarr_path
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        import xarray as xr

        from preprocessing_scripts.era5_zarr import ZARR_PATH, open_era5

        # The Zarr store (preprocessing_scripts/era5_zarr.py: the yearly CDS +
        # monthly ARCO files, kept current by the civica_forecasting service)
        # when it exists; the same values where both have data, reaching ~1
        # week before today. Otherwise the yearly netcdf files as before.
        store = self.zarr_path or ZARR_PATH
        era5 = open_era5(store) if store.exists() else None

        def stack(var: str):
            if era5 is not None:
                return era5[var].load()
            files = sorted(glob.glob(str(self.dir / f"era5_*_{var}.nc")))
            if not files:
                raise FileNotFoundError(f"no ERA5 files for {var} in {self.dir}")
            # The variable inside is 'tp'/'pev', not the filename token.
            ds = xr.open_mfdataset(files, combine="by_coords")
            da = ds[list(ds.data_vars)[0]].load()
            da = da.assign_coords(valid_time=pd.to_datetime(da["valid_time"].values).normalize())
            return da.groupby("valid_time").mean()

        tp, pev = stack("total_precipitation_sum"), stack("potential_evaporation_sum")
        tp, pev = xr.align(tp, pev, join="inner")

        # pev is negative metres, so this is P - PET in mm/day.
        rech = ((tp + pev) * 1000.0).transpose("valid_time", "latitude", "longitude")
        self.dates = pd.DatetimeIndex(rech["valid_time"].values)
        self.lat = np.asarray(rech["latitude"].values, dtype=float)
        self.lon = np.asarray(rech["longitude"].values, dtype=float)
        # Leading zero row so a window starting at index 0 needs no special case.
        values = np.nan_to_num(np.asarray(rech.values, dtype=np.float64))
        self.cum = np.concatenate([np.zeros((1,) + values.shape[1:]), values.cumsum(axis=0)])
        self._loaded = True

    @property
    def span(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        self._load()
        return self.dates[0], self.dates[-1]

    def _cell(self, lon: float, lat: float) -> tuple[int, int]:
        return int(np.abs(self.lat - lat).argmin()), int(np.abs(self.lon - lon).argmin())

    def window_sum(self, lon: float, lat: float, start, end) -> float:
        """Total recharge in mm over ``[start, end)``."""
        self._load()
        i = int(self.dates.searchsorted(pd.Timestamp(start), side="left"))
        j = int(self.dates.searchsorted(pd.Timestamp(end), side="left"))
        if j <= i or i < 0 or j > len(self.dates):
            return np.nan
        r, c = self._cell(lon, lat)
        return float(self.cum[j, r, c] - self.cum[i, r, c])

    def anomaly(self, well: str, lon: float, lat: float, start, end) -> Anomaly:
        self._load()
        if not (np.isfinite(lon) and np.isfinite(lat)):
            return Anomaly.missing(self.name)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        n_days = (end - start).days
        lo, hi = self.dates[0], self.dates[-1] + pd.Timedelta(days=1)
        ref = [self.window_sum(lon, lat, s, e)
               for s, e in _same_window_other_years(start, n_days, lo, hi)]
        return _standardise(self.window_sum(lon, lat, start, end), ref, self.name)


class BundledBackend:
    """Per-well HYRAS/DWD recharge, read from the GER series themselves."""

    name = "bundled"

    def __init__(self, ger_dir=paths.GER_GWL_DIR):
        self.dir = ger_dir

    @lru_cache(maxsize=4096)
    def _series(self, well: str) -> pd.Series | None:
        path = self.dir / f"{well}.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, index_col=0, usecols=[0, 2, 7], parse_dates=[0])
        # mm/week, with PET converted from a mean-of-daily to a weekly total.
        s = df["HYRAS_pr"] - 7.0 * df["DWD_evapo_p"]
        return s.dropna()

    def anomaly(self, well: str, lon: float, lat: float, start, end) -> Anomaly:
        s = self._series(well)
        if s is None or len(s) == 0:
            return Anomaly.missing(self.name)
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        n_days = (end - start).days
        lo, hi = s.index[0], s.index[-1] + pd.Timedelta(days=7)

        def total(a, b) -> float:
            v = s.loc[(s.index >= a) & (s.index < b)]
            # A window that only caught a couple of weeks is not comparable to
            # one that caught thirty; require most of the expected weeks.
            return float(v.sum()) if len(v) >= 0.8 * n_days / 7 else np.nan

        ref = [total(a, b) for a, b in _same_window_other_years(start, n_days, lo, hi)]
        return _standardise(total(start, end), ref, self.name)


#: Lookback windows, in years, ending where the stub begins.
ANTECEDENT_YEARS: tuple[int, ...] = (1, 2, 3)


class Climate:
    """Routes each well to the backend that can actually cover it."""

    def __init__(self):
        self.era5, self.bundled = Era5Backend(), BundledBackend()

    def anomaly(self, well: str, source: str, lon: float, lat: float, start, end) -> Anomaly:
        backend = self.era5 if source == "dk" else self.bundled
        return backend.anomaly(well, lon, lat, start, end)

    def antecedent(self, well: str, source: str, lon: float, lat: float,
                   stub_start, years: int) -> Anomaly:
        """Recharge anomaly of the ``years`` ending where the stub begins.

        The stub anomaly says how wet the observed window was. It says nothing
        about the state the aquifer was already in -- and for a system whose
        variance is roughly half interannual, that matters more than the seven
        months anyone watched. A well entering its record after three dry years
        is sitting low in its own long-run distribution, and its short window
        will understate the median no matter how normal that window's own
        rainfall was.

        This is the input the model was missing. Measured on the current feature
        set, the level correction (``shift``) has an out-of-sample R-squared of
        0.002 on Denmark and 0.008 on Denmark plus Germany -- 27 times the data
        moved it not at all, which is the signature of a missing variable rather
        than a missing sample.

        Knowable at deployment: ERA5 covers 2005-2026 and the German series
        carry their own meteo from 1991, both well before any sensor was
        installed. Same construction as the stub anomaly -- a z-score against the
        same calendar window in other years, per well -- so the two are on one
        scale and the backends stay interchangeable.
        """
        stub_start = pd.Timestamp(stub_start)
        return self.anomaly(well, source, lon, lat,
                            stub_start - pd.DateOffset(years=years), stub_start)

    def frame(self, windows: pd.DataFrame, *, progress: bool = True) -> pd.DataFrame:
        """``windows`` needs well, source, lon, lat, stub_start, stub_end."""
        from tqdm import tqdm

        rows = []
        it = windows.itertuples(index=False)
        for w in tqdm(it, total=len(windows), desc="  climate", disable=not progress,
                      unit="window"):
            a = self.anomaly(w.well, w.source, w.lon, w.lat, w.stub_start, w.stub_end)
            row = {"well": w.well, "stub_start": w.stub_start, "stub_end": w.stub_end,
                   "backend": a.backend, "z_recharge": a.z, "value_mm": a.value_mm,
                   "n_ref_years": a.n_ref_years, "pct": a.pct}
            for yrs in ANTECEDENT_YEARS:
                b = self.antecedent(w.well, w.source, w.lon, w.lat, w.stub_start, yrs)
                row[f"z_ante_{yrs}y"] = b.z
                row[f"pct_ante_{yrs}y"] = b.pct
            rows.append(row)
        return pd.DataFrame(rows)


def year_effective_df(anomalies: pd.DataFrame) -> dict:
    """How much independent information the climate feature actually carries.

    In ``matched`` mode the calendar window is fixed, so ``z_recharge`` varies
    almost entirely across *years*: measured on the DK eligible pool, the
    within-well spread across years is 1.03 while the within-year spread across
    wells is 0.27. The feature is therefore close to a "which year did you
    install in" indicator, and the effective degrees of freedom behind any
    learned climate coefficient is the number of distinct install years -- ~20 --
    not the number of cases. Reported alongside the model so nobody reads
    case-count precision into that coefficient.
    """
    g = anomalies.dropna(subset=["z_recharge"])
    if g.empty:
        return {"n_cases": 0, "n_years": 0, "sd_within_well": np.nan,
                "sd_within_year": np.nan}
    year = pd.DatetimeIndex(g["stub_start"]).year
    return {
        "n_cases": len(g),
        "n_years": int(year.nunique()),
        "sd_within_well": float(g.groupby("well")["z_recharge"].std().mean()),
        "sd_within_year": float(g.groupby(year)["z_recharge"].std().mean()),
    }
