"""pastas 1.11 x pandas 3.0 compatibility shim. Import for the side effect.

pandas 3 made ``"D"`` a calendar offset, so ``Timedelta(offset)`` raises inside
pastas' ``_get_stress_dt`` / ``_get_dt``, and the string fallback (written
before pandas 3) has no ``"D"`` branch -- every daily model dies with
``ValueError: freq of D not supported``.

Day offsets are still fixed-length for this project's data, so they are routed
through ``offset.n``. The patched names are rebound in every pastas module that
imported them at module level, since a plain monkeypatch on
``timeseries_utils`` would miss those copies.

This used to live inside ``baselines_pastas_husum``, which meant any other
script needed to import that whole module -- pumping data, config loading and
all -- just to make pastas work. Import this instead::

    from gwl_forecast.baselines import pastas_shim  # noqa: F401  - patches pastas on import
    import pastas as ps

Remove once pastas ships pandas-3 support.
"""

from __future__ import annotations

import pandas as pd
import pastas.model as _ps_model
import pastas.timeseries as _ps_timeseries
from pastas import timeseries_utils as _ps_tsu

__all__ = ["applied"]


def _day_freq_shim(orig):
    def wrapped(freq):
        if freq is not None:
            offset = pd.tseries.frequencies.to_offset(freq)
            if getattr(offset, "_prefix", "") == "D":
                return int(offset.n)
        return orig(freq)
    return wrapped


_get_dt_shim = _day_freq_shim(_ps_tsu._get_dt)
_ps_tsu._get_stress_dt = _day_freq_shim(_ps_tsu._get_stress_dt)
for _mod in (_ps_tsu, _ps_model, _ps_timeseries):
    if hasattr(_mod, "_get_dt"):
        _mod._get_dt = _get_dt_shim

#: Truthy marker so callers can assert the patch ran.
applied = True
