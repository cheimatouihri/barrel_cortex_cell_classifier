import argparse
import pandas as pd

import config as cfg
from features import build_features, complete_cases
from models import best_model, feature_importance, run_all
from plots import build_plots
from stats_tests import compare_sets


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", action="store_true", help="build the feature table")
    ap.add_argument("--models", action="store_true", help="train and evaluate classifiers")
    ap.add_argument("--model", choices=cfg.MODELS, nargs="+", default=cfg.MODELS,
                    help="which model(s) to run: LogReg, RandomForest")
    ap.add_argument("--plots", action="store_true", help="draw figures from saved results")
    ap.add_argument("--n-perm", type=int, default=cfg.N_PERM,
                    help="label permutations for the significance test")
    ap.add_argument("--force", action="store_true",
                    help="recompute the feature table even if it is saved")
    args = ap.parse_args()

    run_all_steps = not (args.features or args.models or args.plots)
    cfg.make_dirs()

    if args.features or run_all_steps:
        print("Features")
        build_features(force=args.force)

    if args.models or run_all_steps:
        print("\nRunning models ===")
        data = complete_cases(build_features())
        run_all(data, models=args.model, n_perm=args.n_perm)
        compare_sets(pd.read_csv(cfg.TABLES_DIR / "fold_scores.csv"), len(data))
        for m in args.model:
            feature_importance(data, m)

    if args.plots or run_all_steps:
        print("\nPlots")
        build_plots()


if __name__ == "__main__":
    main()