"""Every Danish well that can be added to the service, with its GEUS identity.

A candidate is what ``service.add_wells`` accepts: a WatsonC series on the
groundwater positive list (``station_filter``: borehole, 'Vandstand', DVR90)
that also has a row in the model's static-feature table. Built from:

  * WatsonC's location table, fetched from its API (``fetch_locations``, two
    requests) and kept in the store (table ``location``, refreshed every
    ``spans_days``);
  * the model (its bundle or run folder, ``bundle.py``): its static table and
    the wells it trained on.

For each candidate:

  * ``dgu`` / ``intake`` -- the GEUS (Jupiter) identity: DGU borehole number
    ("145.2424") and screen number ("indtag"; spelled 'indtag1', 'Indtag 1',
    '1' in WatsonC, parsed to the number). One borehole can carry several
    series, one per screen (88 of 806 do). 448 series have no boreholeno
    (WatsonC's own 'Grundvand' sites); for 36 of them the name carries the
    number and it is taken from there (``dgu_from_name``).
  * ``name``, ``description`` -- WatsonC's location name / site description;
    ``site`` is the name without the DGU number (often empty).
  * ``terrain`` -- surveyed terrain level (m DVR90).
  * ``in_training`` -- the model trained on it.

How much record a candidate has (``first`` / ``last`` month with data,
``months`` with any) is not in these files: ``fetch_spans`` asks WatsonC's
monthly aggregate (~0.15 s per well), the service keeps the result in the
store (table ``well_span``, refreshed every ``spans_days``), and
``with_spans`` joins it on.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd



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


def fetch_locations() -> pd.DataFrame:
    """WatsonC's location table from its API: every location with a terrain
    level joined with its non-calculated water-level series -- the table
    ``watsonc_locations.csv`` holds (``WatsonCAPI.fetch_locations``)."""
    from gwl_data.denmark_static_features import WatsonCAPI

    api = WatsonCAPI()
    locs = api.get_all_locations()
    locs = locs[~locs["terrainlevel"].isna()]
    ts = api.get_all_waterlevel_timeseries()
    df = locs.join(ts.set_index("loc_id"), on="loc_id", how="inner")
    df = df[~df["is_calculated"].astype(bool)].reset_index(drop=True)
    return df.drop(columns=[c for c in df.columns if df[c].map(type).eq(dict).any()
                            or df[c].map(type).eq(list).any()])


def primary_model(cfg: dict) -> str | None:
    """The first configured model (bundle or run folder): its static table
    decides which wells can be added at all."""
    models = cfg.get("models") or []
    return (models[0].get("model") or models[0].get("run_dir")) if models else None


def well_catalog(store, cfg: dict) -> pd.DataFrame:
    """The candidates, indexed by ts_id ('DK_<id>'); empty until the store
    holds the locations. Cached until the locations or the model change."""
    from pathlib import Path

    model = primary_model(cfg)
    mtime = Path(model).stat().st_mtime if model and Path(model).exists() else None
    return _catalog(str(store.path), store.meta("locations_fetched"), model, mtime)


@lru_cache(maxsize=2)
def _catalog(db: str, _fetched, model: str | None, _mtime) -> pd.DataFrame:
    from civica_forecasting.bundle import static_table, trained_wells
    from civica_forecasting.store import Store
    from gwl_data.station_filter import filter_groundwater_locations

    loc = Store(db).locations()
    if loc.empty or model is None:
        return pd.DataFrame(columns=["lon", "lat", "dgu", "intake", "name", "description",
                                     "terrain", "in_training", "dgu_from_name", "label",
                                     "site"], index=pd.Index([], name="ts_id"))
    gw = filter_groundwater_locations(loc, verbose=False)
    have_static = set(static_table(model).index)
    gw = gw.assign(_id="DK_" + gw.ts_id.astype(int).astype(str))
    gw = gw[gw._id.isin(have_static)].drop_duplicates("ts_id")

    ids = "DK_" + gw.ts_id.astype(int).astype(str)
    cat = pd.DataFrame({
        "lon": gw.lon.to_numpy(), "lat": gw.lat.to_numpy(),
        "dgu": gw.boreholeno.fillna("").astype(str).to_numpy(),
        "intake": [_intake(p) for p in gw.prefix],
        "name": gw.loc_name.fillna("").astype(str).to_numpy(),
        "description": gw.description.fillna("").astype(str).to_numpy(),
        "terrain": surveyed_terrain(gw.terrainlevel).to_numpy(),
    }, index=pd.Index(ids.to_numpy(dtype=object), name="ts_id"))
    training = trained_wells(model)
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


def fetch_spans(ids, threads: int = 4) -> pd.DataFrame:
    """Per well the first and last month with data at WatsonC and how many
    months have any (index ts_id; columns first, last, months). A well whose
    request fails is left out, so it is asked again next time."""
    from concurrent.futures import ThreadPoolExecutor

    from gwl_data.denmark_static_features import WatsonCAPI

    def one(w: str) -> dict | None:
        try:
            months = WatsonCAPI().get_gwl_months(int(w[3:]))
        except Exception:  # noqa: BLE001 - one well's failure must not stop the rest
            return None
        return {"ts_id": w, "first": months[0] if months else None,
                "last": months[-1] if months else None, "months": len(months)}

    with ThreadPoolExecutor(threads) as ex:
        rows = [r for r in ex.map(one, list(ids)) if r is not None]
    return pd.DataFrame(rows, columns=["ts_id", "first", "last", "months"]).set_index("ts_id")


def with_spans(cat: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """The catalog with the stored record spans (``Store.well_spans``):
    ``first`` / ``last`` month with data, ``months`` with any; NaN where
    not checked yet."""
    return cat.join(spans[["first", "last", "months"]], how="left")


DGU_IN_NAME = r"(?<![\d.])(\d{1,3}\.\d{2,5}[A-Z]?)(?![\d.])"


def _site(name: str, dgu: str) -> str:
    """The location name minus the DGU number it often just repeats
    ('137.2231 - Eranthisvej 19' -> 'Eranthisvej 19'); '' if nothing is left
    but a screen number or 'DGU'."""
    s = re.sub(r"\(\s*\)", "", name.replace(dgu, "") if dgu else name).strip(" -_")
    return "" if re.fullmatch(r"(dgu)?\s*\d*", s, re.IGNORECASE) else s


def find(query: str, cat: pd.DataFrame) -> list[str]:
    """ts_ids of the catalog *cat* matching a DK id ('35163', 'DK_35163') or a
    DGU number ('137.2231', optionally with the screen: '145.2424 3' /
    '145.2424/3')."""
    q = query.strip()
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
