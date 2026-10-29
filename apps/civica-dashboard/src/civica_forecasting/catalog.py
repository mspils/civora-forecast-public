"""Every Danish well that can be added to the service, with its GEUS identity.

A candidate is what ``service.add_wells`` accepts: a WatsonC series on the
groundwater positive list (``station_filter``: borehole, 'Vandstand', DVR90)
that also has a row in the static-feature table. For each:

  * ``dgu`` / ``intake`` -- the GEUS (Jupiter) identity: DGU borehole number
    ("145.2424") and screen number ("indtag"; spelled 'indtag1', 'Indtag 1',
    '1' in WatsonC, parsed to the number). One borehole can carry several
    series, one per screen (88 of 806 do). 448 series have no boreholeno
    (WatsonC's own 'Grundvand' sites); for 36 of them the name carries the
    number and it is taken from there (``dgu_from_name``).
  * ``name``, ``description`` -- WatsonC's location name / site description;
    ``site`` is the name without the DGU number (often empty).
  * ``terrain`` -- surveyed terrain level (m DVR90).
  * ``archive_start`` / ``archive_end`` / ``archive_years`` -- span of the
    bulk download in ``dynamic_groundwater/`` (the service fetches the current
    record itself; this is a guide to how much history a well has).
  * ``in_training`` -- has a file in ``dynamic/``, i.e. the DK models trained on it.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from gwl_data import paths

DK_ROOT = paths.DK_ROOT
LOCATIONS_CSV = DK_ROOT / "static" / "watsonc_locations.csv"
STATIC_CSV = DK_ROOT / "static" / "static_features_dk.csv"
ARCHIVE = DK_ROOT / "dynamic_groundwater"
TRAINING = DK_ROOT / "dynamic"


def surveyed_terrain(values: pd.Series) -> pd.Series:
    """WatsonC's ``terrainlevel`` with its placeholder removed: exactly 0.0
    marks a site without a survey (29 of 2035 locations, 13 of them
    groundwater series, e.g. DK_3055 inland at Tørvegyden with its water
    ~12.6 m above that "terrain"), so it becomes NaN. Real values near or
    below sea level are kept (lowest -5.2 m)."""
    return values.where(values != 0.0)


def _intake(prefix) -> int | None:
    """Screen number from WatsonC's prefix: '1', 'indtag1', 'Indtag 1',
    'filter 1', 'F1'. Others ('logger 374', 'P1 (284)', 'Pumpe') are not
    screen numbers."""
    if not isinstance(prefix, str):
        return None
    m = re.fullmatch(r"\s*(?:indtag|filter|f|-)?\s*(\d+)\s*", prefix, re.IGNORECASE)
    return int(m.group(1)) if m else None


def label(dgu, intake) -> str:
    """'DGU 145.2424 (screen 1)' -- how the well is known in GEUS' Jupiter."""
    if not isinstance(dgu, str) or not dgu:
        return "–"
    return f"DGU {dgu}" + (f" (screen {int(intake)})" if pd.notna(intake) else "")


def _span(path: Path) -> tuple[str | None, str | None]:
    """First and last date of a per-well CSV, reading only its first and
    last line."""
    try:
        with path.open("rb") as f:
            f.readline()                                   # header
            first = f.readline().split(b",", 1)[0].decode()
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 512))
            last = f.read().splitlines()[-1].split(b",", 1)[0].decode()
        return first[:10] or None, last[:10] or None
    except (OSError, IndexError):
        return None, None


@lru_cache(maxsize=1)
def well_catalog() -> pd.DataFrame:
    """The candidates, indexed by ts_id ('DK_<id>'). Cached per process: it
    only changes when the metadata files do."""
    from gwl_data.station_filter import filter_groundwater_locations

    loc = pd.read_csv(LOCATIONS_CSV, index_col=0)
    gw = filter_groundwater_locations(loc, verbose=False)
    static = pd.read_csv(STATIC_CSV, index_col=0)
    have_static = set(static.ts_id.astype(int))
    gw = gw[gw.ts_id.astype(int).isin(have_static)].drop_duplicates("ts_id")

    ids = "DK_" + gw.ts_id.astype(int).astype(str)
    cat = pd.DataFrame({
        "lon": gw.lon.to_numpy(), "lat": gw.lat.to_numpy(),
        "dgu": gw.boreholeno.fillna("").astype(str).to_numpy(),
        "intake": [_intake(p) for p in gw.prefix],
        "name": gw.loc_name.fillna("").astype(str).to_numpy(),
        "description": gw.description.fillna("").astype(str).to_numpy(),
        "terrain": surveyed_terrain(gw.terrainlevel).to_numpy(),
    }, index=pd.Index(ids.to_numpy(dtype=object), name="ts_id"))
    spans = {w: _span(ARCHIVE / f"{w}.csv") for w in cat.index}
    cat["archive_start"] = [spans[w][0] for w in cat.index]
    cat["archive_end"] = [spans[w][1] for w in cat.index]
    start = pd.to_datetime(cat.archive_start, errors="coerce")
    end = pd.to_datetime(cat.archive_end, errors="coerce")
    cat["archive_years"] = ((end - start).dt.days / 365.25).round(1)
    training = {p.stem for p in TRAINING.glob("DK_*.csv")}
    cat["in_training"] = [w in training for w in cat.index]
    # 36 'Grundvand' locations have no boreholeno but their name is (or
    # contains) a DGU number, e.g. '69.1771', 'Langeskov B1 DGU 146.5359'
    from_name = cat.name.str.extract(DGU_IN_NAME, expand=False).fillna("")
    cat["dgu_from_name"] = (cat.dgu == "") & (from_name != "")
    cat["dgu"] = cat.dgu.where(~cat.dgu_from_name, from_name)
    cat["label"] = [label(d, i) + (" (from name)" if f else "")
                    for d, i, f in zip(cat.dgu, cat.intake, cat.dgu_from_name, strict=True)]
    cat["site"] = [_site(n, d) for n, d in zip(cat.name, cat.dgu, strict=True)]
    return cat.sort_index()


DGU_IN_NAME = r"(?<![\d.])(\d{1,3}\.\d{2,5}[A-Z]?)(?![\d.])"


def _site(name: str, dgu: str) -> str:
    """The location name minus the DGU number it often just repeats
    ('137.2231 - Eranthisvej 19' -> 'Eranthisvej 19'); '' if nothing is left
    but a screen number or 'DGU'."""
    s = re.sub(r"\(\s*\)", "", name.replace(dgu, "") if dgu else name).strip(" -_")
    return "" if re.fullmatch(r"(dgu)?\s*\d*", s, re.IGNORECASE) else s


def find(query: str) -> list[str]:
    """ts_ids matching a DK id ('35163', 'DK_35163') or a DGU number
    ('137.2231', optionally with the screen: '145.2424 3' / '145.2424/3')."""
    q = query.strip()
    cat = well_catalog()
    if not q:
        return []
    ts = q if q.upper().startswith("DK_") else f"DK_{q}"
    if ts.upper() in cat.index:
        return [ts.upper()]
    m = re.match(r"^(?:dgu\s*)?([\d.]+)\s*(?:[/ ,]\s*(?:screen|indtag)?\s*(\d+))?$", q, re.IGNORECASE)
    if not m:
        return []
    hits = cat[cat.dgu == m.group(1)]
    if m.group(2):
        hits = hits[hits.intake == int(m.group(2))]
    return list(hits.index)
