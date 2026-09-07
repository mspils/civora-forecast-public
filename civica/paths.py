"""Every path this package reads or writes, in one place.

Two rules are enforced here rather than restated in each module:

  * Prepared data goes to ``dataset/denmark_data/civica/``; run output goes to
    ``logs/civica_dist/``. Nothing hand-written ever lands in ``logs/``.
  * ``logs/civica/`` belongs to the older ``thresholds/`` package and must stay
    reachable and untouched, so its artefacts remain reproducible. Any output
    path that resolves inside it is a bug, and :func:`_assert_disjoint` turns it
    into an import-time failure instead of a silent overwrite.
"""

from __future__ import annotations

from pathlib import Path

# Repo root: this file is <root>/civica/paths.py.
ROOT = Path(__file__).resolve().parent.parent

# --- inputs (read-only) ----------------------------------------------------
DK_DIR = ROOT / "dataset" / "denmark_data"
GER_DIR = ROOT / "dataset" / "GEMS-GER_data"

#: Raw observed DK groundwater, one CSV per ts_id. Deliberately NOT ``dynamic/``
#: or ``dynamic_all/``: those are reindexed onto a daily grid with <=21 d linear
#: interpolation, and an empirical distribution over invented days is not one.
DK_GWL_DIR = DK_DIR / "dynamic_groundwater"
#: Interpolated DK series bundled with ERA5 meteo. Used only to cross-check the
#: ERA5 backend (the meteo columns are sampled from the same grid), never for GWL.
DK_DYNAMIC_ALL_DIR = DK_DIR / "dynamic_all"
DK_LOCATIONS_CSV = DK_DIR / "static" / "watsonc_locations.csv"
DK_STATIC_CSV = DK_DIR / "static" / "static_features_dk.csv"
DK_ERA5_DIR = DK_DIR / "era5_dk"

#: GER series are natively weekly (Monday-anchored) and carry their own meteo.
GER_GWL_DIR = GER_DIR / "dynamic"
GER_STATIC_CSV = GER_DIR / "static" / "static_features_MW_1toMW_3207.csv"

STATION_FILTER_DIR = ROOT / "preprocessing_scripts"

# --- outputs ---------------------------------------------------------------
DATA = DK_DIR / "civica"
LOGS = ROOT / "logs" / "civica_dist"

#: Owned by ``thresholds/``. Never written to, never nested under.
FORBIDDEN = ROOT / "logs" / "civica"

CONFIG_DEFAULT = ROOT / "configs" / "civica" / "distribution.yaml"

SOURCES = ("dk", "ger")
VARIANTS = ("dk_daily", "dk_weekly", "ger_weekly", "dkger_weekly")

#: Which pool files each variant is composed of. The three pools are built once;
#: a variant is a choice of which to concatenate, not a separate materialisation.
VARIANT_POOLS: dict[str, tuple[str, ...]] = {
    "dk_daily": ("dk_daily",),
    "dk_weekly": ("dk_weekly",),
    "ger_weekly": ("ger_weekly",),
    "dkger_weekly": ("dk_weekly", "ger_weekly"),
}


def pool_parquet(name: str) -> Path:
    """``name`` in {dk_daily, dk_weekly, ger_weekly}."""
    return DATA / f"gwl_{name}.parquet"


def pool_provenance(name: str) -> Path:
    return DATA / f"_provenance_gwl_{name}.json"


WELLS = DATA / "wells.parquet"
STATICS = DATA / "statics_shared.parquet"
STATICS_SCHEMA = DATA / "statics_schema.json"


def statics_file(include_ger_only: bool = False) -> Path:
    """The static feature matrix.

    A second file rather than extra columns in the shared one. The GER-only
    columns are absent for every Danish well, so folding them into
    ``statics_shared`` would hand a Danish well the German median for borehole
    depth -- a country indicator dressed up as a measurement.
    """
    return DATA / ("statics_ger_only.parquet" if include_ger_only
                   else "statics_shared.parquet")


def statics_schema_file(include_ger_only: bool = False) -> Path:
    return DATA / ("statics_ger_only_schema.json" if include_ger_only
                   else "statics_schema.json")


CLIMATE_CACHE = DATA / "climate_windows.parquet"


def tag(variant: str, mode: str) -> str:
    """Artefact key for one (pool variant, window mode) pair.

    The window mode has to be part of the name. A matched-footprint case set and
    a mixed one are different training problems -- the matched Nov-Jun window is
    systematically biased where randomly placed windows are not -- and the whole
    point is to compare them, which is impossible if they overwrite each other.
    """
    return f"{variant}__{mode}"


def pool_variant(case_tag: str) -> str:
    """Strip the window mode back off, to find which pools to read."""
    return case_tag.split("__")[0]


def result_tag(case_tag: str, feature_set: str | None = None) -> str:
    """Where results go, which is not always where the cases came from.

    The same case table can be fitted under different feature sets -- the point
    of the Germany-only ablation is to hold the wells, the windows and the folds
    fixed and vary *only* what the model is shown. Cases carry no statics (those
    are joined at batch-build time), so one case table serves both runs; only
    the results need separating.
    """
    return case_tag if not feature_set else f"{case_tag}__{feature_set}"


def cases(case_tag: str) -> Path:
    return DATA / f"cases_{case_tag}.parquet"


def folds(case_tag: str) -> Path:
    return DATA / f"folds_{case_tag}.parquet"


def folds_scheme(case_tag: str) -> Path:
    return DATA / f"folds_{case_tag}_scheme.json"


def well_labels(case_tag: str) -> Path:
    return DATA / f"well_labels_{case_tag}.parquet"


ODENSE_CASES = DATA / "odense_cases.parquet"


def predictions(case_tag: str) -> Path:
    return LOGS / f"predictions_{case_tag}.parquet"


def run_dir(case_tag: str, model: str) -> Path:
    return LOGS / "runs" / f"{case_tag}__{model.replace(':', '_')}"


def final_model(case_tag: str, model: str) -> Path:
    """The production model: fitted once by ``fit --final``, loaded by ``report``.

    Distinct from anything in ``runs/``: those are cross-validation fits, each
    missing a different fold, and none of them is the model whose numbers get
    published. This one is trained on the whole eligible set minus the target
    neighbourhood, which matches no CV fold.
    """
    return LOGS / "final" / f"{case_tag}__{model.replace(':', '_')}"


SCOREBOARD = LOGS / "scoreboard.parquet"
ODENSE_ESTIMATES = LOGS / "odense_estimates.parquet"
ODENSE_CURVES = LOGS / "odense_curves.parquet"
FIGURES = LOGS / "figures"
REPORT_MD = LOGS / "report.md"


def _assert_disjoint() -> None:
    """Fail at import if an output path would land in the thresholds/ artefacts."""
    for p in (DATA, LOGS):
        if p == FORBIDDEN or FORBIDDEN in p.parents:
            raise RuntimeError(
                f"civica output path {p} resolves inside {FORBIDDEN}, which is owned "
                "by the thresholds/ package and must not be written to."
            )


_assert_disjoint()


def ensure_dirs() -> None:
    """Create the two output roots. Called by the CLI, not at import."""
    DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
