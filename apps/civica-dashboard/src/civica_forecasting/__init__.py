"""GWL forecasts from the poster's trained runs, for a few chosen locations.

Loads a run and a dataset restricted to the requested wells in seconds; see
``load.py``. Not to be confused with ``civica`` (gwl-dist), which estimates long-run
level distributions rather than forecasting.
"""

from civica_forecasting.data import LocalDataset, LocalForecastDataset
from civica_forecasting.load import Forecaster, load_forecaster, run_sources

__all__ = ["Forecaster", "LocalDataset", "LocalForecastDataset", "load_forecaster",
           "run_sources"]
