"""Name -> model, and the cross-validation loop they all share.

Every model -- "do nothing", ridge, a mixture density network -- is fitted on the
training side of a spatial fold and scored on the validation side by the same
code. Nothing about the evaluation is a model's business, which is what makes
the skill scores comparable rather than separately computed and subtracted.

Names are ``<route>:<variant>``:

    baselines            all of them at once
    stub_empirical       one baseline by name
    sk:ridge  sk:hgb     the sklearn indirect route
    nn:gaussian          the torch route, one per head
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

from civica import batching, paths
from civica.models import base, baselines


def _head_names() -> set:
    from civica.models.nn import heads

    return set(heads.HEADS)


def build(name: str, cfg):
    """Instantiate one model from its scoreboard name."""
    if name in baselines.BASELINES:
        return baselines.BASELINES[name]()

    route, _, variant = name.partition(":")
    if route == "sk":
        from civica.models import sk_indirect
        return sk_indirect.SklearnIndirect(regressor=variant, family=cfg.model.family)
    if route == "nn":
        import dataclasses
        import re

        from civica.models.nn import runner

        # A head may carry a hyperparameter in its name (``mdn5``), so that two
        # configurations are two models rather than one silently overwriting the
        # other. That name has to round-trip: it is what is stored in the
        # predictions, and rebuilding from it must give the same model back.
        head, digits = variant, ""
        m = re.fullmatch(r"([a-z_]+)(\d+)", variant)
        if m and m.group(1) in _head_names():
            head, digits = m.group(1), m.group(2)
        if digits and head == "mdn":
            cfg = dataclasses.replace(
                cfg, model=dataclasses.replace(cfg.model, n_components=int(digits)))
        return runner.TorchDistribution(head=head, cfg=cfg)
    raise KeyError(f"unknown model {name!r}")


def expand(names: str, cfg) -> list[str]:
    """``"baselines,nn:gaussian"`` -> a concrete list of model names."""
    out: list[str] = []
    for token in (t.strip() for t in names.split(",") if t.strip()):
        if token == "baselines":
            out += list(baselines.BASELINES)
        elif token == "sk:all":
            from civica.models import sk_indirect
            out += [f"sk:{r}" for r in sk_indirect.REGRESSORS]
        elif token == "nn:all":
            from civica.models.nn import heads
            out += [f"nn:{h}" for h in heads.HEADS]
        else:
            out.append(token)
    return out


def case_fingerprint(cases: pd.DataFrame) -> str:
    """Short digest of the inputs a prediction was made from.

    Case ids are reassigned from zero every time the case table is rebuilt, so
    they cannot tell two builds apart on their own. This can: it is what lets
    :func:`write_predictions` refuse to merge results computed against different
    inputs.

    **The static features are part of it.** They are joined at batch-build time
    rather than stored in the case table, so a ``civica data`` rebuild changes
    every design matrix while leaving the cases untouched. Fingerprinting the
    cases alone would have declared those results compatible and merged two
    incomparable sets of numbers -- which is exactly what happened when the
    elevation encoding changed from within-country rank to raw metres.
    """
    import hashlib

    key = f"{len(cases)}|{cases['well'].nunique()}|" + \
        "|".join(map(str, cases["well"].tolist()[:200]))
    schema = paths.STATICS_SCHEMA
    if schema.exists():
        key += "|" + hashlib.sha256(schema.read_bytes()).hexdigest()[:16]
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def normalise_split(preds: pd.DataFrame) -> pd.DataFrame:
    """Ensure every row has a ``split``.

    Rows written before train-set scoring existed have no ``split`` column, and
    concatenating them with newer rows leaves NaN. They were held-out scores by
    construction -- nothing else was ever scored back then -- so they are "val".

    Without this, ``summarise(split="val")`` would quietly drop every older model
    from the scoreboard, which is a worse failure than the join error that
    surfaced it.
    """
    if "split" not in preds.columns:
        preds = preds.copy()
        preds["split"] = "val"
        return preds
    if preds["split"].isna().any():
        preds = preds.copy()
        preds["split"] = preds["split"].fillna("val")
    return preds


#: Files already warned about in this process. ``write_predictions`` runs once
#: per model, so without this a run re-reports the same unverifiable rows on
#: every call, with a decrementing count that reads like eleven problems.
_WARNED: set = set()


def cross_validate(name: str, cases: pd.DataFrame, folds: pd.DataFrame, cfg,
                   case_tag: str, *, progress: bool = True,
                   score_train: bool = True,
                   only_folds: list[int] | None = None,
                   result_tag: str | None = None) -> pd.DataFrame:
    """Fit and score one model across every fold. Returns per-case predictions.

    Scores the *training* wells as well as the held-out ones, tagged by ``split``.
    Without the train side there is no way to tell an overfitted model from one
    whose features simply carry no signal, and those need opposite responses.

    ``only_folds=[0]`` runs a single split instead of the full rotation: one
    fold's worth of blocks held out, everything else trained on. Five times
    faster and the right thing while iterating -- but it is one draw, not an
    average of five, so on the Danish pool the estimate rests on 3-4 spatial
    blocks and is correspondingly noisy. Not a number to report.
    """
    batch = batching.build_batch(cases, cfg, case_tag)
    fingerprint = case_fingerprint(cases)
    # Results, checkpoints and logs all key off this. It equals ``case_tag``
    # unless the same cases are being fitted under a second feature set, in
    # which case the two runs must not share a version counter either.
    rtag = result_tag or case_tag
    wanted = sorted(folds["fold"].unique())
    if only_folds is not None:
        missing = set(only_folds) - set(wanted)
        if missing:
            raise KeyError(f"fold(s) {sorted(missing)} not in {wanted}")
        wanted = [f for f in wanted if f in set(only_folds)]

    rows = []
    for fold in tqdm(wanted, desc=f"  {name}", disable=not progress, unit="fold"):
        train, val = batching.split(batch, folds, fold)
        if len(train) < 20 or len(val) == 0:
            continue
        model = build(name, cfg)
        # Per (tag, model, fold), so a Lightning training curve can be traced
        # back to the run that produced it. The shared "tmp_<head>" directory
        # piled every variant and fold into one version counter.
        if hasattr(model, "run_dir"):
            model.run_dir = paths.run_dir(rtag, name) / f"fold_{fold}"
            model.run_info = {"case_tag": rtag, "model": name, "fold": int(fold),
                              "case_fingerprint": fingerprint,
                              "feature_set": ("ger_only" if cfg.statics.include_ger_only
                                              else "shared")}
        model = model.fit(train, cfg)

        scored = base.score(model, val, cfg)
        scored["split"] = "val"
        parts = [scored]
        if score_train:
            on_train = base.score(model, train, cfg)
            on_train["split"] = "train"
            parts.append(on_train)
        for part in parts:
            part["fold"] = fold
        rows.extend(parts)

    if not rows:
        raise RuntimeError(f"{name}: no fold produced predictions")
    out = pd.concat(rows, ignore_index=True)
    out["variant"] = rtag
    out["case_fingerprint"] = fingerprint
    out["feature_set"] = "ger_only" if cfg.statics.include_ger_only else "shared"
    out["n_features"] = int(batch.x.shape[1])
    # Recorded so a partial run is never mistaken for a full rotation when the
    # scoreboard is read back.
    out["n_folds_run"] = len(wanted)
    return out


def write_predictions(preds: pd.DataFrame, case_tag: str) -> None:
    """Append to the shared per-variant prediction table.

    One file for every model so comparisons are paired on ``case_id`` by
    construction; re-running a model replaces its rows rather than duplicating.

    **Rows from a different case table are dropped, not merged.** Rebuilding the
    cases -- changing the dedupe rule, the buffer, the window mode -- renumbers
    every case, so results computed against the old table describe different
    wells under the same ``case_id``. Merging them produces a scoreboard whose
    rows are not comparable and gives no sign that anything is wrong. This has
    happened once already, when a long-running fit finished after its case table
    had been rebuilt underneath it.
    """
    paths.ensure_dirs()
    path = paths.predictions(case_tag)
    fingerprint = preds["case_fingerprint"].iloc[0]
    if path.exists():
        old = pd.read_parquet(path)
        if "case_fingerprint" not in old.columns:
            old["case_fingerprint"] = pd.NA

        # Only a *known* mismatch is stale. Rows predating this check carry no
        # fingerprint, and "unknown" must not mean "delete": treating missing as
        # mismatched once wiped ten models' results, which is a worse failure
        # than the silent merge the check exists to prevent.
        known = old["case_fingerprint"].notna()
        stale = known & (old["case_fingerprint"] != fingerprint)
        if stale.any():
            dropped = sorted(old.loc[stale, "model"].unique())
            # Archive, never delete. The fingerprint cannot distinguish "the
            # inputs changed" from "the definition of the fingerprint changed",
            # and the second is a false positive that has already destroyed a
            # run's worth of valid results. Superseded rows cost a few MB and
            # can be inspected or restored; a deletion cannot be undone.
            archive = path.with_suffix(".superseded.parquet")
            keep = old[stale]
            if archive.exists():
                keep = pd.concat([pd.read_parquet(archive), keep], ignore_index=True)
            keep.to_parquet(archive, index=False)
            print(f"  {int(stale.sum())} rows were computed from different inputs "
                  f"({len(dropped)} models: {', '.join(dropped[:4])}"
                  f"{f' +{len(dropped) - 4} more' if len(dropped) > 4 else ''}).\n"
                  f"        Moved to {archive.name} rather than deleted.")
        if (~known).any() and path not in _WARNED:
            _WARNED.add(path)
            stale_models = sorted(old.loc[~known, "model"].unique())
            print(f"  note: {len(stale_models)} model(s) in {path.name} predate the "
                  "input check and cannot be verified: "
                  f"{', '.join(stale_models[:4])}"
                  f"{f' (+{len(stale_models) - 4} more)' if len(stale_models) > 4 else ''}."
                  "\n        They are kept. Any this run re-fits will be replaced; "
                  "re-fit the rest if the cases or statics changed since.")
        old = old[~stale & ~old["model"].isin(preds["model"].unique())]
        preds = pd.concat([old, preds], ignore_index=True)
    preds.to_parquet(path, index=False)


def summarise(preds: pd.DataFrame, cfg, *, by_source: bool = True,
              split: str | None = "val") -> pd.DataFrame:
    """Aggregate per-case predictions into the scoreboard.

    Defaults to the held-out split. Averaging train and validation rows together
    would flatter every model by however much it overfits, so the filter is
    explicit and on by default; ``split=None`` aggregates both, ``"train"`` gives
    the fitted side.

    Aggregated at **block** level, not case level. Cases from one well are near
    duplicates and wells in one 25 km block are not independent, so a case-level
    mean would report several times more precision than the data supports. The
    block mean is the honest number; the case mean is kept alongside only so the
    difference between them is visible.
    """
    preds = normalise_split(preds)
    if split is not None:
        preds = preds[preds["split"] == split]
    preds = preds.merge(
        pd.read_parquet(paths.WELLS).drop_duplicates("well")[["well", "block_25km"]],
        on="well", how="left")

    metrics = ["crps_m", "crps_y", "nll_y", "nll_m", "pinball_q10", "pinball_q50",
               "pinball_q90", "crossing_rate"]
    metrics += [c for c in preds.columns if c.startswith("cover")]
    metrics += [c for c in preds.columns if c.startswith("err_q")]

    keys = ["model", "variant"] + (["source"] if by_source else [])
    rows = []
    for key, g in preds.groupby(keys, dropna=False):
        per_well = g.groupby("well")[metrics].mean()
        per_block = g.groupby("block_25km")[metrics].mean()
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row.update({
            "n_cases": len(g), "n_wells": g["well"].nunique(),
            "n_blocks": g["block_25km"].nunique(),
            "crps_m_case_mean": g["crps_m"].mean(),
            "crps_m_median": g["crps_m"].median(),
        })
        for m in metrics:
            row[m] = per_block[m].mean()          # block-level: the honest one
            row[f"{m}_well"] = per_well[m].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def add_skill(board: pd.DataFrame, reference: str = "pooled_shape",
              against: str = "stub_empirical") -> pd.DataFrame:
    """Skill scores: fractional CRPS reduction against two references.

    Scale-free, unlike CRPS in metres, so it is comparable across pool variants
    whose case sets differ.
    """
    board = board.copy()
    keys = [c for c in ("variant", "source") if c in board.columns]
    for label, ref in (("skill_vs_pooled", reference), ("skill_vs_stub", against)):
        base_vals = (board[board["model"] == ref]
                     .set_index(keys)["crps_m"] if keys else None)
        if base_vals is None or base_vals.empty:
            board[label] = np.nan
            continue
        idx = pd.MultiIndex.from_frame(board[keys]) if len(keys) > 1 else board[keys[0]]
        board[label] = 1.0 - board["crps_m"].to_numpy() / base_vals.reindex(idx).to_numpy()
    return board


def inventory() -> pd.DataFrame:
    """What has actually been fitted, across every case set on disk.

    One row per (case set, model): size, which splits were scored, the case
    fingerprint it was computed against, and whether a persisted production
    model exists. The notebook entry point for "what do I have?".
    """

    rows = []
    for path in sorted(paths.LOGS.glob("predictions_*.parquet")):
        tag = path.stem.replace("predictions_", "")
        d = normalise_split(pd.read_parquet(path))
        for model, g in d.groupby("model"):
            final = paths.final_model(tag, model)
            man = final / "manifest.json"
            splits = sorted(map(str, g["split"].unique()))
            val = g[g["split"] == "val"]
            rows.append({
                "case_tag": tag, "model": model,
                "n_cases": len(val), "n_wells": int(val["well"].nunique()),
                "sources": "+".join(sorted(val["source"].unique())),
                "folds": int(val["fold"].nunique()) if "fold" in val else 0,
                "splits": "+".join(splits),
                "crps_m": float(val["crps_m"].mean()),
                "has_nll": bool(val["nll_y"].notna().any()),
                "fingerprint": (g["case_fingerprint"].iloc[0]
                                if "case_fingerprint" in g else None),
                "production": man.exists(),
                "modified": pd.Timestamp(path.stat().st_mtime, unit="s").floor("s"),
            })
    if not rows:
        return pd.DataFrame(columns=["case_tag", "model"])
    return pd.DataFrame(rows).sort_values(["case_tag", "crps_m"]).reset_index(drop=True)


def generalisation_gap(case_tag: str, *, source: str | None = None) -> pd.DataFrame:
    """Train vs held-out CRPS per model. The overfitting check.

    A large gap means the model is fitting individual wells rather than the map
    from stub to climatology. A gap near zero on a model that still loses to a
    baseline means the features do not carry the signal. Those need opposite
    responses, which is why the number is worth having at all.
    """
    d = normalise_split(pd.read_parquet(paths.predictions(case_tag)))
    if not (d["split"] == "train").any():
        raise KeyError(f"{case_tag} has no train-split scores; re-run `civica fit`")
    if source:
        d = d[d["source"] == source]
    piv = d.pivot_table(index="model", columns="split", values="crps_m", aggfunc="mean")
    if "train" in piv and "val" in piv:
        piv["gap_m"] = piv["val"] - piv["train"]
        piv["gap_pct"] = 100 * piv["gap_m"] / piv["train"]
    return piv.sort_values("val" if "val" in piv else piv.columns[0])


def runs(include_orphans: bool = True) -> pd.DataFrame:
    """Every Lightning run directory, tied to the results it produced.

    The link comes from ``run_info`` inside Lightning's own ``hparams.yaml``;
    the outcome is read from ``metrics.csv``, which already has it. Directories
    without ``run_info`` are older runs from before the stamp existed (or the
    shared ``tmp_*`` paths that predate per-model run directories) -- listed
    with nulls rather than hidden, because an unmatchable training curve is
    worth seeing.
    """
    import yaml

    root = paths.LOGS / "runs"
    rows = []
    for metrics in sorted(root.rglob("metrics.csv")):
        d = metrics.parent
        info = {"run_dir": str(d.relative_to(root)), "version": d.name,
                "modified": pd.Timestamp(metrics.stat().st_mtime, unit="s").floor("s")}
        hp = d / "hparams.yaml"
        stamped = False
        if hp.exists():
            h = yaml.safe_load(hp.read_text()) or {}
            info["head"] = h.get("head_name")
            ri = h.get("run_info") or {}
            if ri:
                stamped = True
                info.update({k: ri.get(k) for k in
                             ("case_tag", "model", "fold", "case_fingerprint")})
        if not stamped and not include_orphans:
            continue
        try:
            m = pd.read_csv(metrics)
            info["epochs"] = int(m["epoch"].max()) + 1 if "epoch" in m else None
            if "val/crps_m" in m:
                info["best_val_crps_m"] = float(m["val/crps_m"].min())
        except Exception:
            pass
        rows.append(info)
    if not rows:
        return pd.DataFrame(columns=["run_dir", "model"])
    cols = ["case_tag", "model", "head", "fold", "version", "epochs",
            "best_val_crps_m", "case_fingerprint", "modified", "run_dir"]
    df = pd.DataFrame(rows)
    return df[[c for c in cols if c in df.columns]].sort_values(
        ["case_tag", "model", "fold"], na_position="last").reset_index(drop=True)
