"""The scoreboard, and how much of it to believe.

Two rules, both about not overstating what ~17 independent Danish spatial blocks
can support.

**Aggregate at block level.** Several stub windows of one well share a target
record, and wells inside one 25 km block sit in the same aquifer and see the same
weather. A case-level mean would treat those as independent and report several
times more precision than exists. The case-level number is kept alongside only so
the difference between them is visible.

**Compare paired, with a block bootstrap.** Two models are only ever compared on
the identical set of ``case_id``s, and the interval on the difference comes from
resampling *blocks*, not cases. A claim that does not survive that interval is
not made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from civica import paths


def load(case_tag: str) -> pd.DataFrame:
    preds = pd.read_parquet(paths.predictions(case_tag))
    wells = pd.read_parquet(paths.WELLS).drop_duplicates("well")
    return preds.merge(wells[["well", "block_25km", "dist_odense_km"]],
                       on="well", how="left")


def block_bootstrap(preds: pd.DataFrame, model_a: str, model_b: str,
                    metric: str = "crps_m", *, n_boot: int = 2000,
                    seed: int = 0, source: str | None = None) -> dict:
    """Paired difference ``a - b`` with a block-resampled interval.

    Negative means ``a`` is better. Blocks are resampled with replacement and
    the paired per-case difference is averaged within each drawn block, so the
    interval reflects between-block variation rather than between-case noise.
    """
    from civica.models.registry import normalise_split

    # Held-out rows only. Predictions now carry train scores too, and pairing on
    # case_id across both splits would index duplicate labels -- silently
    # double-counting and mixing fitted with held-out numbers.
    df = normalise_split(preds)
    df = df[df["split"] == "val"]
    if source is not None:
        df = df[df["source"] == source]
    a = df[df["model"] == model_a].set_index("case_id")[[metric, "block_25km"]]
    b = df[df["model"] == model_b].set_index("case_id")[metric]
    # Always the same keys, so a comparison with no overlap becomes a visible
    # NaN row rather than a KeyError when the results are tabulated.
    empty = {"model_a": model_a, "model_b": model_b, "metric": metric,
             "n_cases": 0, "n_blocks": 0, "diff": np.nan, "lo": np.nan,
             "hi": np.nan, "p_better": np.nan}
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return empty

    a = a.loc[common]
    diff = (a[metric] - b.loc[common]).to_numpy()
    blocks = a["block_25km"].to_numpy()

    uniq = np.unique(blocks[pd.notna(blocks)])
    by_block = np.array([diff[blocks == u].mean() for u in uniq])

    rng = np.random.default_rng(seed)
    draws = rng.choice(len(by_block), (n_boot, len(by_block)), replace=True)
    boot = by_block[draws].mean(axis=1)
    return {
        "model_a": model_a, "model_b": model_b, "metric": metric,
        "n_cases": len(common), "n_blocks": len(uniq),
        "diff": float(by_block.mean()),
        "lo": float(np.quantile(boot, 0.05)),
        "hi": float(np.quantile(boot, 0.95)),
        # Share of resamples where a beats b. Not a p-value; a directness score.
        "p_better": float((boot < 0).mean()),
    }


def comparison_table(preds: pd.DataFrame, reference: str = "pooled_shape",
                     *, source: str = "dk", metric: str = "crps_m") -> pd.DataFrame:
    """Every model against one reference, with block-bootstrap intervals."""
    models = [m for m in preds["model"].unique() if m != reference]
    rows = [block_bootstrap(preds, m, reference, metric, source=source) for m in models]
    out = pd.DataFrame(rows).sort_values("diff")
    out["significant"] = (out["hi"] < 0) | (out["lo"] > 0)
    return out


def feature_ablation(case_tag: str, feature_set: str = "gerfeat", *,
                     metric: str = "crps_m", source: str | None = None,
                     n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """What the extra static columns are worth, per model.

    Reads the two prediction tables written from the *same* case table -- same
    wells, same windows, same folds, same targets -- and pairs them case by
    case. Because everything but the feature set is held fixed, the difference
    is attributable: it is not "German wells are easier", it is the value of the
    metadata Denmark does not collect. Negative ``diff`` means the extra columns
    help.

    Baselines ignore their features entirely, so any model appearing in both
    tables with a non-zero difference is a bug, not a finding -- which makes
    them a free consistency check on the pairing.
    """
    control = load(case_tag)
    treated = load(paths.result_tag(case_tag, feature_set))
    control["model"] = control["model"] + " [shared]"
    treated["model"] = treated["model"] + f" [{feature_set}]"
    both = pd.concat([control, treated], ignore_index=True)

    shared = sorted({m.rsplit(" [", 1)[0] for m in control["model"]}
                    & {m.rsplit(" [", 1)[0] for m in treated["model"]})
    rows = [block_bootstrap(both, f"{m} [{feature_set}]", f"{m} [shared]", metric,
                            n_boot=n_boot, seed=seed, source=source)
            for m in shared]
    out = pd.DataFrame(rows)
    out["model"] = shared
    out["significant"] = (out["hi"] < 0) | (out["lo"] > 0)
    return out[["model", "n_cases", "n_blocks", "diff", "lo", "hi",
                "p_better", "significant"]].sort_values("diff")


def calibration(preds: pd.DataFrame, model: str, source: str | None = None) -> dict:
    """Coverage against nominal. The number a practitioner should see first.

    A model whose 90% interval contains 60% of the record is not 'slightly
    optimistic'; it is wrong in the way that matters for a threshold decision.
    """
    from civica.models.registry import normalise_split

    df = normalise_split(preds)
    df = df[(df["model"] == model) & (df["split"] == "val")]
    if source:
        df = df[df["source"] == source]
    out = {"model": model, "n_cases": len(df)}
    for c in [c for c in df.columns if c.startswith("cover")]:
        out[c] = float(df[c].mean())
        out[f"{c}_nominal"] = int(c.replace("cover", "")) / 100
    return out


def tail_bias(preds: pd.DataFrame, source: str | None = None) -> pd.DataFrame:
    """Signed error at each reported quantile, in metres.

    The sign is the diagnosis. A short window over-states the median and
    *under*-states the upper tail, so the bias flips across the distribution and
    no single scaling correction can fix both ends -- which is exactly why the
    scale and the shape are modelled separately.
    """
    from civica.models.registry import normalise_split

    df = normalise_split(preds)
    df = df[df["split"] == "val"]
    if source is not None:
        df = df[df["source"] == source]
    cols = [c for c in df.columns if c.startswith("err_q") and c.endswith("_m")]
    return df.groupby("model")[cols].mean().round(4)


def scoreboard(case_tags: list[str], cfg) -> pd.DataFrame:
    """Combined scoreboard across pool variants and window modes."""
    from civica.models import registry

    frames = []
    for tag in case_tags:
        path = paths.predictions(tag)
        if not path.exists():
            continue
        frames.append(pd.read_parquet(path))
    if not frames:
        raise FileNotFoundError("no predictions found; run `python -m civica fit` first")
    preds = pd.concat(frames, ignore_index=True)
    return registry.add_skill(registry.summarise(preds, cfg))


def write(board: pd.DataFrame) -> None:
    paths.ensure_dirs()
    board.to_parquet(paths.SCOREBOARD, index=False)
