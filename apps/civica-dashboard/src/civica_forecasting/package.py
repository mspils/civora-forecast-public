"""Everything a server needs, in one folder: the store, the model, the config.

    python -m civica_forecasting.package deploy-out/
    scp -rp deploy-out/. you@server:/srv/gwl/          # then deploy/README.md

Writes into the folder:

* ``gwl.sqlite`` -- a consistent snapshot of the configured store (safe while
  the local service runs), seeded (``seed.py``) with WatsonC's locations and
  the ERA5 history of every candidate well's grid cell: measurements,
  forecasts, alert state, gwl-dist estimates and weather in one file.
* ``<model name>.zip`` -- each configured model as its bundle (``bundle.py``);
  a model configured as a bundle already is copied.
* ``estimates/`` -- the gwl-dist estimate files, times kept: the server's
  refresh finds them already imported, and a newer ``report`` copied there
  later is imported.
* ``service.yaml`` -- this config with the paths of this folder (relative, the
  containers run in it). Not overwritten if the folder already has one.

Nothing else: the service downloads the rest (WatsonC, ARCO, DMI, ECMWF) into
``cache/`` itself.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path

import yaml

from civica_forecasting import bundle, longrun
from civica_forecasting.seed import seed
from civica_forecasting.service import DEFAULT_CONFIG, load_config, model_path
from civica_forecasting.store import Store


def package(cfg: dict, out: Path, say=print) -> None:
    out.mkdir(parents=True, exist_ok=True)

    models = []
    for m in cfg["models"]:
        src, dst = Path(model_path(m)), out / f"{m['name']}.zip"
        if bundle.is_bundle(src):
            shutil.copy2(src, dst)
        else:
            say(f"model {m['name']}: exporting {src}")
            bundle.export(src, dst)
        models.append({**{k: v for k, v in m.items() if k != "run_dir"}, "model": dst.name})
        say(f"model {m['name']}: {dst.name}, {dst.stat().st_size / 1e6:.0f} MB")

    est, curves = longrun._paths(cfg)
    lr = {}
    if est.exists():
        (out / "estimates").mkdir(exist_ok=True)
        for f in (est, curves):
            if f.exists():
                shutil.copy2(f, out / "estimates" / f.name)      # keeps the mtime: the import key
        lr = {"estimates": f"estimates/{est.name}", "curves": f"estimates/{curves.name}"}

    db = out / "gwl.sqlite"
    tmp = db.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    with sqlite3.connect(cfg["db"]) as src, sqlite3.connect(tmp) as dst:
        src.backup(dst)
    server = {**cfg, "db": "gwl.sqlite", "models": models, "longrun": lr or None}
    seed(Store(tmp), {**server, "models": [{**m, "model": str(out / m["model"])}
                                           for m in models]}, say=say)
    with sqlite3.connect(tmp) as c:                 # one file: no -wal next to it
        c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        c.execute("PRAGMA journal_mode=DELETE")
    tmp.replace(db)
    say(f"store: {db.name}, {db.stat().st_size / 1e6:.0f} MB")

    conf = out / "service.yaml"
    if conf.exists():
        say("service.yaml: kept the existing one")
    else:
        conf.write_text("# Server config, written by civica_forecasting.package from the local one.\n"
                        "# Paths are relative to this folder (the containers run in it); every\n"
                        "# key is explained in apps/civica-dashboard/configs/service.yaml.\n"
                        + yaml.safe_dump(server, sort_keys=False, allow_unicode=True))
        say("service.yaml: written")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    a = p.parse_args(argv)
    package(load_config(a.config), a.out)
    print(f"done: copy {a.out}/ to the server's data folder (deploy/README.md)")


if __name__ == "__main__":
    main()
