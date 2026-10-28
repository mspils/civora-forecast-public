"""Groundwater-level forecasting: GEMS datasets, the Lightning module, evaluation
and the pastas baselines. Built on forecastlib; data comes from gwl_data."""

from pathlib import Path

#: The package's own folder (holding ``configs/``): ``src/gwl_forecast/../..``.
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = PACKAGE_ROOT / "configs"
