"""civica CLI.

    python -m civica data                       # pools, inventory, statics
    python -m civica cases  --variant ...       # design matrix, folds, labels
    python -m civica fit    --variant ... --models ...
    python -m civica report

Four commands, not eleven. ``data`` is everything derivable from the raw files
alone, so it is built once and cached. ``cases`` is everything variant-specific;
folds are a deterministic function of the case table, so giving them their own
command would only create an ordering to get wrong. ``fit`` runs all three
routes through one registry -- a baseline is just a model that ignores its
training data, and forcing baselines down the identical predict-and-score path
is what makes the skill scores trustworthy rather than assembled by hand.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from civica import config, paths


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--yaml", type=Path, default=paths.CONFIG_DEFAULT,
                   help="config file (default: packages/gwl-dist/configs/distribution.yaml)")
    p.add_argument("--force", action="store_true", help="rebuild cached artefacts")
    p.add_argument("--quiet", action="store_true", help="no progress bars")


def cmd_data(args) -> None:
    from civica import pool, statics, wells

    cfg = config.load(args.yaml, **{"quality.max_depth_water_m": args.max_depth_water})
    paths.ensure_dirs()
    progress = not args.quiet

    print("pools")
    for name in ("dk_daily", "dk_weekly", "ger_weekly"):
        pool.write(name, force=args.force, progress=progress)

    print("\ninventory")
    wells.write(cfg, force=args.force, progress=progress)

    print("\nstatics")
    statics.write(cfg, force=args.force)
    # Both feature sets, always. The German-only matrix costs seconds and its
    # whole purpose is to be compared against the shared one on identical
    # cases; building it on demand would make the two artefacts drift apart.
    statics.write(config._override(cfg, ["statics", "include_ger_only"], True),
                  force=args.force)

    print(f"\n-> {paths.DATA.relative_to(paths.ROOT)}")


def cmd_cases(args) -> None:
    from civica import cases

    cfg = config.load(args.yaml, variant=args.variant, **{
        "window.mode": args.mode,
        "window.windows_per_well": args.windows_per_well,
        "window.exclude_stub": False if args.no_exclude_stub else None,
        "model.family": args.family,
        "splits.n_folds": args.folds,
        "splits.block_km": args.block_km,
        "splits.buffer_km": args.buffer_km,
    })
    for variant in args.variant.split(","):
        print(f"cases[{variant}]  mode={cfg.window.mode}")
        cases.write(cfg, variant.strip(), force=args.force, progress=not args.quiet)
        print()


def cmd_fit(args) -> None:
    import pandas as pd

    from civica import cases as cases_mod
    from civica.models import registry

    cfg = config.load(args.yaml, variant=args.variant,
                      **{"model.family": args.family, "window.mode": args.mode,
                         "statics.include_ger_only": args.ger_features or None})
    feat_set = "gerfeat" if cfg.statics.include_ger_only else None

    if args.final:
        from civica import predict as predict_mod
        for variant in (v.strip() for v in args.variant.split(",")):
            tag = paths.tag(variant, cfg.window.mode)
            for name in registry.expand(args.models, cfg):
                print(f"final[{tag}] {name}"
                      f"{'  (neighbourhood held out)' if args.holdout_neighbours else '  (all wells)'}")
                predict_mod.fit_production(cfg, tag, name,
                                           exclude_odense=args.holdout_neighbours)
        return

    all_preds = []
    for variant in (v.strip() for v in args.variant.split(",")):
        tag = paths.tag(variant, cfg.window.mode)
        cases, folds, _ = cases_mod.load(tag)
        rtag = paths.result_tag(tag, feat_set)
        names = registry.expand(args.models, cfg)
        print(f"fit[{rtag}]  {len(cases)} cases, {folds['fold'].nunique()} folds"
              + (f"  ({'all German metadata' if feat_set else 'shared features'})"))
        for name in names:
            preds = registry.cross_validate(
                name, cases, folds, cfg, tag, progress=not args.quiet,
                only_folds=([int(f) for f in args.only_folds.split(",")]
                            if args.only_folds else None),
                result_tag=rtag)
            registry.write_predictions(preds, rtag)
            all_preds.append(preds)

    board = registry.add_skill(registry.summarise(pd.concat(all_preds), cfg))
    _print_board(board)


def _print_board(board) -> None:
    cols = ["model", "source", "n_blocks", "crps_m", "crps_y", "nll_y",
            "skill_vs_stub", "skill_vs_pooled", "cover90"]
    b = board[[c for c in cols if c in board.columns]].sort_values(
        ["source", "crps_m"] if "source" in board.columns else ["crps_m"])
    print("\nscoreboard (block-level means; CRPS in metres)")
    print(b.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def cmd_report(args) -> None:

    from civica import evaluate, plots, predict

    cfg = config.load(args.yaml, variant=args.variant, **{"window.mode": args.mode})
    tags = [paths.tag(v.strip(), cfg.window.mode) for v in args.variant.split(",")]
    tags = [t for t in tags if paths.predictions(t).exists()]
    if not tags:
        raise SystemExit("no predictions found; run `python -m civica fit` first")

    board = evaluate.scoreboard(tags, cfg)
    evaluate.write(board)
    _print_board(board)

    head = tags[0]
    preds = evaluate.load(head)
    cmp_ = None
    print(f"\npaired block bootstrap vs {args.reference} (held-out DK, 90% interval)")
    cmp_ = evaluate.comparison_table(preds, args.reference, source="dk")
    print(cmp_[["model_a", "n_blocks", "diff", "lo", "hi", "p_better",
                "significant"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nsigned error by quantile, metres (positive = predicts water too high)")
    print(evaluate.tail_bias(preds, source="dk").to_string())

    est = curves = None
    if not args.no_predict:
        print(f"\nOdense targets via {args.model}")
        est, curves = predict.predict(cfg, head, args.model,
                                      exclude_odense=args.holdout_neighbours,
                                      refit=args.refit)
        predict.write(est, curves)
        depth_cols = [c for c in est.columns if c.startswith("depth_q")]
        print(est[["well", "n_stub", "terrain_m", "z_recharge"] + depth_cols]
              .to_string(index=False, float_format=lambda v: f"{v:.2f}"))

        if not args.no_local_value:
            print("\nvalue of local data: predicted depth with all wells minus "
                  "the same model with the\n"
                  f"{cfg.splits.holdout_radius_km:g} km neighbourhood removed "
                  "(small = the estimate transfers; large = it leans on neighbours)")
            print(predict.local_data_value(cfg, head, args.model)
                  .to_string(float_format=lambda v: f"{v:+.3f}"))

    print("\nfigures")
    # Pass what is already in hand: all_figures would otherwise re-read the
    # predictions and recompute the scoreboard built a few lines above.
    plots.all_figures(cfg, head, est, curves, preds=preds, board=board)
    _write_markdown(cfg, board, cmp_, est, curves, head)
    print(f"\n-> {paths.LOGS.relative_to(paths.ROOT)}")


def _write_markdown(cfg, board, cmp_, est, curves, tag) -> None:
    lines = [f"# civica — {tag}", "",
             f"config hash `{cfg.hash()}` · window mode `{cfg.window.mode}` · "
             f"family `{cfg.model.family}`", "",
             "## Scoreboard (block-level means, CRPS in metres)", "",
             board.to_markdown(index=False, floatfmt=".4f"), "",
             ]
    if est is not None:
        lines += ["## Odense targets", "",
                  est.to_markdown(index=False, floatfmt=".3f"), ""]
    if cmp_ is not None:
        lines += ["## Paired block bootstrap", "",
                  cmp_.to_markdown(index=False, floatfmt=".4f"), ""]
    lines += ["## Figures", ""]
    lines += [f"![{p.stem}](figures/{p.name})" for p in sorted(paths.FIGURES.glob("*.png"))]
    paths.REPORT_MD.write_text("\n".join(lines))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="civica", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data", help="build pools, well inventory and static features")
    _common(d)
    d.add_argument("--max-depth-water", type=float, default=None,
                   help="max median depth to water below terrain, m (default: from config)")
    d.set_defaults(func=cmd_data)

    c = sub.add_parser("cases", help="build the design matrix, folds and labels")
    _common(c)
    c.add_argument("--variant", default="dkger_weekly",
                   help="comma separated: dk_daily, dk_weekly, dkger_weekly")
    c.add_argument("--mode", choices=["matched", "random", "mixed"], default=None,
                   help="stub window placement (default: from config)")
    c.add_argument("--windows-per-well", type=int, default=None)
    c.add_argument("--no-exclude-stub", action="store_true",
                   help="keep the stub inside the target sample")
    c.add_argument("--family", default=None, help="family fitted per well for the sklearn labels")
    c.add_argument("--folds", type=int, default=None)
    c.add_argument("--block-km", type=float, default=None)
    c.add_argument("--buffer-km", type=float, default=None)
    c.set_defaults(func=cmd_cases)

    f = sub.add_parser("fit", help="fit and score models (baselines, sklearn, torch)")
    _common(f)
    f.add_argument("--variant", default="dkger_weekly")
    f.add_argument("--models", default="baselines",
                   help="comma separated; 'baselines', 'sk:all', 'nn:all', or names "
                        "like 'sk:ridge', 'nn:johnsonsu'")
    f.add_argument("--family", default=None, help="distribution family for parametric routes")
    f.add_argument("--mode", choices=["matched", "random", "mixed"], default=None,
                   help="which case set to fit on (default: from config)")
    f.add_argument("--final", action="store_true",
                   help="fit the PRODUCTION model on the whole training set and "
                        "persist it, instead of cross-validating. This is the model "
                        "`report` uses for the target wells.")
    f.add_argument("--holdout-neighbours", action="store_true",
                   help="with --final: fit WITHOUT wells near the targets (the "
                        "diagnostic variant; the default uses every well)")
    f.add_argument("--ger-features", action="store_true",
                   help="use the ~70 static columns Germany records and Denmark does "
                        "not (borehole depth, screen length, aquifer medium, ...). "
                        "Results are written under a separate tag so the same cases "
                        "can be fitted both ways and the difference measured.")
    f.add_argument("--only-folds", default=None, metavar="K[,K...]",
                   help="run a single split instead of the full rotation, e.g. "
                        "--only-folds 0 holds out one fold's blocks (~20%% of "
                        "wells) and trains on the rest. 5x faster; one draw "
                        "rather than an average of five, so noisier.")
    f.set_defaults(func=cmd_fit)

    r = sub.add_parser("report", help="scoreboard, target predictions and figures")
    _common(r)
    r.add_argument("--variant", default="dkger_weekly")
    r.add_argument("--mode", choices=["matched", "random", "mixed"], default=None)
    r.add_argument("--model", default="nn:johnsonsu",
                   help="model used for the target-well predictions")
    r.add_argument("--reference", default="pooled_shape",
                   help="baseline the bootstrap compares every model against")
    r.add_argument("--holdout-neighbours", action="store_true",
                   help="fit the target model WITHOUT wells near the targets. Off by "
                        "default: cross-validation already establishes generalisation, "
                        "and excluding neighbours costs 48 of 130 Danish wells for a "
                        "deliverable that has no label to leak.")
    r.add_argument("--no-local-value", action="store_true",
                   help="skip the with/without-neighbours comparison")
    r.add_argument("--no-predict", action="store_true",
                   help="scoreboard and figures only; skip the target wells")
    r.add_argument("--refit", action="store_true",
                   help="retrain the production model even if a saved one is current")
    r.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
