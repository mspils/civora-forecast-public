#!/usr/bin/env python
"""Transfer evaluation for newly-instrumented DK wells (project goal 2).

Loads a model trained with ``gwl-train`` (which holds out a fraction of DK
wells as stand-ins for newly-installed sensors) and reports held-out-well
forecast skill, plus the per-(origin, member, step) predictions that stitch
into a continuous expected-GWL estimate.

Pipeline (all reuse, no new modelling):

  1. ``LightningModule_GEMS.from_disk(run_dir)`` restores the trained model and
     its ``args`` (including ``holdout_wells`` / ``holdout_history_days``).
  2. Build the shift-mode train dataset once so the per-well ``StandardScaler``s
     land on ``args.dynamic_scalers`` exactly as during training (held-out
     wells get the honest first-N-days scaler from gwl_forecast.data), then build the
     real-ECMWF-forecast test set which reads them back.
  3. ``predict_per_member`` produces per-(well, origin, member, step)
     predictions in meters; ``ensemble_to_series`` reduces the ensemble to a
     median + 10/90% band; ``per_well_step_metrics`` scores the median against
     observed GWL *per forecast step* (the forecastlib metrics are built to
     report quality at each lead time, which a single 215-step average would
     hide), and ``skill_by_step`` pools that into a lead-time skill curve.

Run (after a training run exists):

    gwl-transfer-eval --run-dir logs/gemsdk_tft/dk_transfer/dynamic/version_0
    gwl-transfer-eval --run-dir <dir> --wells DK_12 DK_47 --out skill.csv

ZERO-SHOT GER -> HUSUM: pass ``--husum`` with a GER-trained run to evaluate on
the harmonized Husum wells instead (all of them held out; requires the run to
have an explicit ``dynamic_cols_ger`` - runs from before evap_ref was dropped
from the GER source are rejected):

    gwl-transfer-eval --run-dir logs/gemsdk_tft/ger_transfer/dynamic/version_0 --husum

ZERO-SHOT is implemented and is the recommended first validation. FEW-SHOT
fine-tuning is available as a building block (``gwl_forecast.module.finetune_on_well``)
but is intentionally NOT wired into a one-shot CLI here yet - see
``few_shot_notes()`` for the two things that need a trained checkpoint to settle
(per-well scaler consistency and the seq_len+pred_len data-age requirement).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from gwl_data import paths

from gwl_forecast.evaluation import (
    DEFAULT_METRICS,
    build_dense_set,
    build_dk_eval_set,
    build_forecast_set,
    build_husum_eval_set,
    dk_eval_targets,
    ensemble_to_series,
    husum_wells,
    load_run,
    member_variants,
    per_member_step_metrics,
    per_well_aggregate_metrics,
    per_well_step_metrics,
    predict_dense,
    resolve_holdout_wells,
    skill_by_step,
    zero_shot_eval,
)


def _representative_steps(max_step: int) -> list[int]:
    """A readable subset of lead steps (1..max_step) for console display."""
    cand = [1, 7, 14, 30, 60, 90, 120, 150, 180, 215, max_step]
    return sorted({s for s in cand if 1 <= s <= max_step})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, type=Path,
                   help="Trained run dir (contains checkpoints/ and settings).")
    p.add_argument("--wells", nargs="*", default=None,
                   help="ts_ids to evaluate (default: the run's holdout wells).")
    p.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default=None,
                   help="Device for the model and data (e.g. 'cpu', 'cuda', "
                        "'cuda:1'). Overrides the device saved in the checkpoint; "
                        "defaults to the saved one.")
    p.add_argument("--full-series", action="store_true",
                   help="Evaluate over every well's WHOLE record instead of the "
                        "test slice (leaky: overlaps the training period; for "
                        "exploration / continuous-series inference).")
    p.add_argument("--husum", action="store_true",
                   help="Zero-shot GER -> Husum: build the joint GER+HUS "
                        "forecast set with every HUS_* well held out and "
                        "evaluate on the Husum wells (requires a GER-trained "
                        "run with an explicit dynamic_cols_ger).")
    p.add_argument("--husum-root", default=str(paths.HUS_ROOT),
                   help="Root of the harmonized Husum source (default: "
                        "<data>/groundwater/husum).")
    p.add_argument("--dk", action="store_true",
                   help="Evaluate on the Danish holdout wells, for the 3-way "
                        "GER / GER+DK / DK comparison. A GER-trained run is "
                        "scored zero-shot (the DK source is appended, every DK "
                        "well held out, wells with statics unseen in GER "
                        "excluded); a run that already trained on DK uses its "
                        "own test set. Target wells default to the ones "
                        "sample_holdout draws, which are identical across dk "
                        "and combined mode.")
    p.add_argument("--dk-root", default=str(paths.DK_ROOT),
                   help="Root of the DK source (default: <data>/denmark_data).")
    p.add_argument("--dense", action="store_true",
                   help="Score EVERY window in the test split, not only the "
                        "~monthly ECMWF issuances: one origin per row. Only "
                        "meaningful without a real forecast -- for a "
                        "use_forecasts:false run it is simply its own input, "
                        "for a forecast-trained run shift mode supplies the "
                        "measured weather, i.e. the PERFECT-foresight pass. "
                        "Its purpose is the control for the ~4.35-step ripple "
                        "(PLAN.md Phase 3e): a dense origin grid has no "
                        "monthly comb to alias against, so a curve that is "
                        "still wavy here would refute that explanation. "
                        "Combines with --husum / --dk / --ger for the target "
                        "source; the target's own holdout logic is unchanged.")
    p.add_argument("--ger", action="store_true",
                   help="Evaluate on the run's held-out GERMAN wells (MW_*), "
                        "the in-domain counterpart to --husum / --dk. Requires "
                        "a run whose data includes the GER source. This is what "
                        "the no-flag default already does for a GER-only run, "
                        "but naming it buys two things: the run is CHECKED for a "
                        "GER source instead of silently scoring whatever it "
                        "trained on, and on a combined run the target list is "
                        "narrowed to the GER wells -- the no-flag default there "
                        "pools the 321 GER and 47 DK holdouts into one "
                        "unlabelled number.")
    p.add_argument("--perfect", action="store_true",
                   help="Score the PERFECT-FORESIGHT twin instead of the real "
                        "ECMWF ensemble: same wells, same issuance-anchored "
                        "windows, but the forecast columns keep their measured "
                        "values (Dataset_GEMS_Forecast.perfect_view()). This is "
                        "the skill ceiling, and the only TFT number that may be "
                        "compared against the pastas perfectfc baselines -- the "
                        "default output is a REAL-forecast score and comparing "
                        "the two measures weather-forecast error, not models.")
    p.add_argument("--model-quantiles", action="store_true",
                   help="Also emit the model's OWN predictive interval "
                        "(model_q10/q50/q90) from a pinball head, alongside the "
                        "ensemble quantiles. Independent of the weather "
                        "ensemble, and the only interval that survives "
                        "--perfect, where members are deduplicated and the "
                        "ensemble spread is zero. Silently ignored for point "
                        "models.")
    p.add_argument("--members-out", type=Path, default=None,
                   help="Optional CSV of per-(well, member, step) skill: how "
                        "good ONE ECMWF member is, rather than the ensemble.")
    p.add_argument("--variants-out", type=Path, default=None,
                   help="Optional CSV comparing ens_median / ens_mean / "
                        "member_best (oracle) / member_worst on identical "
                        "windows, indexed (variant, ts_id, forecast_step).")
    p.add_argument("--out", type=Path, default=None,
                   help="Optional CSV for the per-(well, forecast_step) metrics.")
    p.add_argument("--curve-out", type=Path, default=None,
                   help="Optional CSV for the pooled skill-vs-lead-time curve.")
    p.add_argument("--agg-out", type=Path, default=None,
                   help="Optional CSV for the per-well aggregated metrics.")
    p.add_argument("--series-out", type=Path, default=None,
                   help="Optional CSV path for the continuous (median+band) series.")
    args = p.parse_args()

    model = load_run(args.run_dir, device=args.device)
    model.eval()
    print(f"[transfer_eval] loaded {args.run_dir} on {model.device}; "
          f"seq_len={model.args.seq_len} pred_len={model.args.pred_len} "
          f"data={model.args.data}")

    picked = [f"--{n}" for n in ("husum", "dk", "ger") if getattr(args, n)]
    if len(picked) > 1:
        p.error(f"{', '.join(picked)} are mutually exclusive: pick one target "
                "source.")

    if args.husum:
        ds = build_husum_eval_set(args.run_dir, device=args.device,
                                  full_series=args.full_series,
                                  hus_root=args.husum_root, dense=args.dense)
        target_wells = args.wells or husum_wells(args.husum_root)
        with_windows = [w for w in target_wells if w in ds.mw_list]
        print(f"[transfer_eval] GER -> Husum zero-shot: {len(with_windows)}/"
              f"{len(target_wells)} Husum wells have forecast windows in the test set.")
    elif args.dk:
        ds = build_dk_eval_set(args.run_dir, device=args.device,
                               full_series=args.full_series, dk_root=args.dk_root,
                               dense=args.dense)
        target_wells = args.wells or dk_eval_targets(ds.args, dk_root=args.dk_root)
        with_windows = [w for w in target_wells if w in ds.mw_list]
        print(f"[transfer_eval] DK evaluation: {len(with_windows)}/"
              f"{len(target_wells)} target DK wells have forecast windows in the "
              f"test set. Score every arm on this same list.")
    elif args.ger:
        if "GER" not in str(model.args.data):
            p.error(f"--ger needs a run whose data includes the GER source, but "
                    f"{args.run_dir} trained on {model.args.data}. Use --dk or "
                    "--husum, or drop the flag to score its own test set.")
        ds = (build_dense_set(args.run_dir, flag="test",
                              full_series=args.full_series, device=args.device)
              if args.dense else
              build_forecast_set(args.run_dir, flag="test",
                                 full_series=args.full_series, device=args.device))
        held = resolve_holdout_wells(ds.args) or []
        # Narrow to MW_* explicitly. On a combined run `held` also carries the 47
        # DK holdouts, and pooling them into a "GER" number would misreport a
        # cross-source average as in-domain skill.
        target_wells = args.wells or [w for w in held if w.startswith("MW_")]
        with_windows = [w for w in target_wells if w in ds.mw_list]
        skipped = len(held) - len(target_wells) if not args.wells else 0
        print(f"[transfer_eval] GER in-domain: {len(with_windows)}/"
              f"{len(target_wells)} held-out GER wells have forecast windows in "
              f"the test set"
              + (f" ({skipped} non-GER holdouts excluded)." if skipped else "."))
    else:
        ds = (build_dense_set(args.run_dir, flag="test",
                              full_series=args.full_series, device=args.device)
              if args.dense else
              build_forecast_set(args.run_dir, flag="test",
                                 full_series=args.full_series, device=args.device))
        target_wells = args.wells
        held = resolve_holdout_wells(ds.args) or []
        print(f"[transfer_eval] {len(held)} holdout wells; "
              f"{len(ds.mw_list)} wells have forecast windows in the test set.")

    if args.perfect:
        if not hasattr(ds, "perfect_view"):
            p.error(f"--perfect needs a Dataset_GEMS_Forecast, got {type(ds).__name__}")
        ds = ds.perfect_view()
        print("[transfer_eval] PERFECT-FORESIGHT view: same windows and origins, "
              "measured weather instead of ECMWF members (members deduplicated).")

    if args.dense:
        # Same wells, same splits -- only the ORIGIN GRID changes, from the
        # ~monthly issuances to every row. Built from the run itself rather
        # than from `ds`, because the issuance anchoring is baked into the
        # forecast set's window_starts and cannot be widened after the fact.
        if getattr(model.args, "use_forecasts", True) and not args.perfect:
            print("[transfer_eval] NOTE: --dense on a forecast-trained run is "
                  "the PERFECT-foresight pass (shift mode fills the forecast "
                  "columns with measured values). There is no real ECMWF "
                  "forecast outside the issuance dates.")
        # `ds` was ALREADY built dense by the target branch above -- rebuilding
        # here would throw the target away and silently score the run on its
        # own source instead of on Husum / DK.
        _df = predict_dense(model, ds, batch_size=args.batch_size,
                            num_workers=args.num_workers, wells=target_wells)
        series = ensemble_to_series(_df)
        step_metrics = per_well_step_metrics(series, args.metrics)
        agg_metrics = per_well_aggregate_metrics(series, args.metrics)
        n_org = series.index.get_level_values("forecast_origin").nunique()
        print(f"[transfer_eval] DENSE: {n_org} origins (one per test row) "
              f"instead of the ~monthly issuances.")
    else:
        _df, series, step_metrics, agg_metrics = zero_shot_eval(
            model, ds, wells=target_wells, metric_names=args.metrics,
            batch_size=args.batch_size, num_workers=args.num_workers,
            model_quantiles=args.model_quantiles and getattr(model, "quantiles", None) is not None,
        )
    curve = skill_by_step(step_metrics, args.metrics)
    n_wells = step_metrics.index.get_level_values("ts_id").nunique()

    print(f"\n=== Zero-shot skill vs forecast lead time (mean over {n_wells} held-out wells) ===")
    reps = _representative_steps(int(curve.index.max()))
    with pd.option_context("display.width", 140):
        print(curve.loc[reps].round(4))
    print("(one row per lead step; full per-step x per-well detail via --out)")

    print("\n=== Aggregated per-well skill (all issuances x lead steps pooled) ===")
    print("Mean over wells:")
    print(agg_metrics.drop(columns=["n"]).mean().round(4).to_string())
    print("(defined even for single-issuance wells; per-well detail via --agg-out)")

    if args.out:
        step_metrics.to_csv(args.out)
        print(f"\nwrote per-(well, step) metrics -> {args.out}")
    if args.curve_out:
        curve.to_csv(args.curve_out)
        print(f"wrote skill-vs-lead curve -> {args.curve_out}")
    if args.agg_out:
        agg_metrics.to_csv(args.agg_out)
        print(f"wrote per-well aggregated metrics -> {args.agg_out}")
    if args.series_out:
        series.to_csv(args.series_out)
        print(f"wrote continuous series -> {args.series_out}")
    if args.members_out:
        per_member_step_metrics(_df, args.metrics).to_csv(args.members_out)
        print(f"wrote per-member skill -> {args.members_out}")
    if args.variants_out:
        parts = []
        for name, frame in member_variants(_df).items():
            m = per_well_step_metrics(frame, args.metrics)
            m.insert(0, "variant", name)
            parts.append(m)
        pd.concat(parts).set_index("variant", append=True).reorder_levels(
            ["variant", "ts_id", "forecast_step"]).sort_index().to_csv(args.variants_out)
        print(f"wrote forecast-variant comparison -> {args.variants_out}")


if __name__ == "__main__":
    main()
