"""A trained run as one file: everything forecasting needs, nothing else.

A run folder alone is not enough to forecast. Building the model input also
reads the run's **training data**:

* the static tables of every source it trained on (the category codes are
  fitted on all their rows, so a subset would shift them), and
* the daily records of the wells it trained on (their scalers are fitted on
  their train slices).

That ties a forecast to the whole research data tree. The bundle carries
exactly those pieces instead, as one zip:

    run/hparams.yaml, run/checkpoints/*.ckpt    the run (``from_disk`` reads these)
    sources/<prefix>/<static_filename>           each trained source's static table
    scalers.pkl                                  {ts_id: scaler} of the trained wells
    manifest.json                                what was exported, from where, when

The trained wells' scalers come from the loader's own scaler pass (``load``),
so they are the same objects a forecast from the run folder would fit.

    python -m civica_forecasting.bundle export <run_dir> model.zip
    python -m civica_forecasting.bundle info model.zip

``load.load_forecaster`` takes the zip wherever it takes a run folder; so does
the service config (``models: - model: ...``).
"""

from __future__ import annotations

import argparse
import json
import pickle
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

#: Wells whose scalers go into the bundle: the dashboard forecasts Danish
#: wells only, and the ~3,000 German ones would only make the export slow.
DEFAULT_PREFIXES = ("DK_",)


@dataclass(frozen=True)
class Bundle:
    path: Path                     # the zip
    run_dir: Path                  # extracted run: hparams.yaml + checkpoints/
    roots: dict                    # id prefix -> extracted root holding its static table
    scalers: dict                  # ts_id -> fitted scaler, wells the run trained on
    manifest: dict


def is_bundle(path) -> bool:
    return Path(path).suffix == ".zip" and Path(path).is_file()


@lru_cache(maxsize=4)
def _open(path: Path, mtime: float) -> Bundle:
    tmp = Path(tempfile.mkdtemp(prefix="gwl-model-"))
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp)
    manifest = json.loads((tmp / "manifest.json").read_text())
    with (tmp / "scalers.pkl").open("rb") as f:
        scalers = pickle.load(f)
    roots = {p: str(tmp / "sources" / p) for p in manifest["sources"]}
    return Bundle(path, tmp / "run", roots, scalers, manifest)


def open_bundle(path) -> Bundle:
    """The bundle at *path*, extracted to a temporary folder once per process
    (again when the file changes)."""
    path = Path(path).resolve()
    return _open(path, path.stat().st_mtime)


def static_table(source: str, prefix: str = "DK_") -> pd.DataFrame:
    """A model's static table for *prefix* (index ts_id 'DK_<id>'), from a
    bundle or from a run folder's training data."""
    if is_bundle(source):
        b = open_bundle(source)
        rel = b.manifest["sources"][prefix]["static_filename"]
        path = Path(b.roots[prefix]) / rel
    else:
        src = _run_source(source, prefix)
        path = Path(src["root_path"]) / src["static_filename"]
    sdf = pd.read_csv(path, index_col=0)
    sdf.index = pd.Index((prefix + sdf["ts_id"].astype(int).astype(str)).to_numpy(dtype=object),
                         name="ts_id")
    return sdf


def trained_wells(source: str, prefix: str = "DK_") -> set[str]:
    """The wells a model trained on (from a bundle: those with a scaler)."""
    if is_bundle(source):
        return {w for w in open_bundle(source).scalers if w.startswith(prefix)}
    src = _run_source(source, prefix)
    return {p.stem for p in (Path(src["root_path"]) / src["data_path"]).glob(f"{prefix}*.csv")}


def _run_source(run_dir, prefix: str) -> dict:
    from forecastlib.utils.tools import load_model_settings

    from civica_forecasting.load import run_sources

    args = load_model_settings(Path(run_dir), "cpu")
    return next(s for s in run_sources(args) if s["id_prefix"] == prefix)


def export(run_dir, out, prefixes=DEFAULT_PREFIXES) -> dict:
    """Write the bundle of *run_dir* to *out* (a .zip). Reads the run's
    training data once, to copy its static tables and fit the scalers."""
    from forecastlib.utils.tools import load_model_settings

    from civica_forecasting.load import fit_trained_scalers, run_sources

    run_dir, out = Path(run_dir), Path(out)
    if out.suffix != ".zip":
        raise ValueError(f"{out}: a bundle is a .zip")
    args = load_model_settings(run_dir, "cpu")
    sources = run_sources(args)
    held = set(getattr(args, "holdout_wells", None) or [])
    run_wells = getattr(args, "wells", None)
    wells = sorted(
        p.stem for s in sources if s["id_prefix"] in prefixes
        for p in (Path(s["root_path"]) / s["data_path"]).glob(f"{s['id_prefix']}*.csv")
        if p.stem not in held and (run_wells is None or p.stem in run_wells))
    scalers = fit_trained_scalers(run_dir, wells)
    ckpts = sorted((run_dir / "checkpoints").glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {run_dir / 'checkpoints'}")
    manifest = {
        "run_dir": str(run_dir), "exported_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "prefixes": list(prefixes), "trained_wells": len(scalers),
        "sources": {s["id_prefix"]: {"static_filename": s["static_filename"]} for s in sources},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(run_dir / "hparams.yaml", "run/hparams.yaml")
        for c in ckpts:
            z.write(c, f"run/checkpoints/{c.name}")
        for s in sources:
            z.write(Path(s["root_path"]) / s["static_filename"],
                    f"sources/{s['id_prefix']}/{s['static_filename']}")
        z.writestr("scalers.pkl", pickle.dumps(scalers))
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    tmp.replace(out)
    return manifest


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="write a run folder's bundle")
    e.add_argument("run_dir", type=Path)
    e.add_argument("out", type=Path)
    i = sub.add_parser("info", help="show a bundle's manifest")
    i.add_argument("bundle", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "export":
        m = export(a.run_dir, a.out)
        print(f"{a.out}: {m['trained_wells']} trained wells, "
              f"{a.out.stat().st_size / 1e6:.0f} MB")
    else:
        print(json.dumps(open_bundle(a.bundle).manifest, indent=2))


if __name__ == "__main__":
    main()
