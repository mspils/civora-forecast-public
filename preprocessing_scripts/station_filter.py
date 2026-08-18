"""
Station-type / unit filter for the Danish WatsonC location table.

The WatsonC API serves *water level* time series, not *groundwater level* time
series: the location table mixes groundwater boreholes with surface-water
gauges (streams, lakes, wetlands, fish farms, basins, sea/fjord). Roughly 40%
of the stations that reached ``dynamic/`` were surface water — a different
physical process, with a different response to weather, pooled into the same
model under the same static features.

Two columns separate them, both in ``static/watson*_locations.csv``:

  * ``loctypename`` — ``DGU boring`` / ``Grundvand`` are groundwater; the rest
    (``Vandløb``, ``Sø``, ``Våd natur``, ``Dambrug``, ``Bassin``,
    ``Hav/Fjord``, ``Overløbsbygværk``, ``Klima``, ``Usynlig``) are not.
  * ``unit`` — most series are metres in the Danish vertical datum, spelled
    inconsistently (``m (DVR 90)``, ``m DVR90``, ``m [DVR90]``, ...). Series in
    a bare ``m``, ``mm``, ``l/s`` or ``m. over terræn`` are on a different (or
    unknown) datum, so ``terrainlevel - GWL`` is meaningless for them and they
    cannot be pooled with the rest.

Used by ``denmark_static_features.WatsonCAPI.fetch_locations`` and by
``extract_era5_to_stations``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# Groundwater location types. Everything else in loctypename is surface water.
GROUNDWATER_LOCTYPES = frozenset({"DGU boring", "Grundvand"})

# "Water level". Excludes Flow (l/s), Tryk (pressure), Position, and
# "VS over diver" (raw level above the diver, not a datum-referenced level).
WATERLEVEL_PARAMETERS = frozenset({"Vandstand"})


def _normalize_unit(unit) -> str:
    """Lowercase and strip everything but letters/digits: 'm (DVR 90)' -> 'mdvr90'."""
    if not isinstance(unit, str):
        return ""
    return re.sub(r"[^a-z0-9]", "", unit.lower())


def is_dvr90(unit) -> bool:
    """True if *unit* is one of the DVR90 spellings (the Danish vertical datum)."""
    return "dvr90" in _normalize_unit(unit)


def filter_groundwater_locations(
    df_locs: pd.DataFrame,
    *,
    loctypes: frozenset[str] = GROUNDWATER_LOCTYPES,
    parameters: frozenset[str] | None = WATERLEVEL_PARAMETERS,
    require_dvr90: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Keep only datum-referenced groundwater-level stations.

    Missing columns are skipped with a warning rather than raising, so this is
    safe to call on an older cached locations CSV.

    Parameters
    ----------
    loctypes
        ``loctypename`` values to keep. Pass ``None`` to skip the type filter.
    parameters
        ``parameter`` values to keep. Pass ``None`` to skip.
    require_dvr90
        Drop rows whose ``unit`` is not a DVR90 spelling.
    """
    n_before = len(df_locs)
    keep = pd.Series(True, index=df_locs.index)
    reasons: list[str] = []

    def _missing(col: str) -> bool:
        if col in df_locs.columns:
            return False
        print(f"  station filter: column '{col}' not in locations table, skipping that check")
        return True

    if loctypes is not None and not _missing("loctypename"):
        m = df_locs["loctypename"].isin(loctypes)
        reasons.append(f"{(~m & keep).sum()} non-groundwater loctypename")
        keep &= m

    if parameters is not None and not _missing("parameter"):
        m = df_locs["parameter"].isin(parameters)
        reasons.append(f"{(~m & keep).sum()} non-waterlevel parameter")
        keep &= m

    if require_dvr90 and not _missing("unit"):
        m = df_locs["unit"].map(is_dvr90)
        reasons.append(f"{(~m & keep).sum()} non-DVR90 unit")
        keep &= m

    out = df_locs[keep]
    if verbose:
        dropped = n_before - len(out)
        print(f"  station filter: {len(out)}/{n_before} kept ({dropped} dropped: {', '.join(reasons)})")
        if "loctypename" in df_locs.columns and dropped:
            counts = df_locs.loc[~keep, "loctypename"].value_counts()
            print("    dropped by type: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return out


def allowed_ts_ids(locations_csv: Path, **kwargs) -> set[int] | None:
    """
    ts_ids that survive :func:`filter_groundwater_locations`, read from
    *locations_csv*. Returns ``None`` if the file is absent or has no ts_id
    column, meaning "cannot filter" — callers should then pass everything
    through rather than silently dropping the whole dataset.
    """
    locations_csv = Path(locations_csv)
    if not locations_csv.exists():
        print(f"  station filter: {locations_csv} not found, keeping all stations")
        return None

    df = pd.read_csv(locations_csv)
    if "ts_id" not in df.columns:
        print(f"  station filter: no ts_id column in {locations_csv}, keeping all stations")
        return None

    return set(filter_groundwater_locations(df, **kwargs)["ts_id"].astype(int))
