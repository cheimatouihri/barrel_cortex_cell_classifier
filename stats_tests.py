import numpy as np
import pandas as pd
from scipy import stats

import config as cfg


def corrected_ttest(diff, n_train, n_test):
    """Corrected resampled t-test.

    diff: per-fold differences in score between two feature sets, computed on the
    SAME folds (repeats x splits values). The variance is inflated by n_test/n_train
    to account for the overlap between training sets across folds.
    """
    diff = np.asarray(diff, float)
    k = diff.size
    var = diff.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = diff.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


def compare_sets(fold_scores: pd.DataFrame, n_cells: int, reference="A: passive"):
    """Compare every feature set to the reference set, for each model."""
    n_test = n_cells / cfg.N_SPLITS
    n_train = n_cells - n_test
    rows = []
    for model in fold_scores["model"].unique():
        d = fold_scores[fold_scores["model"] == model]
        ref = d[d["feature_set"] == reference].sort_values(["repeat", "fold"])["bal_acc"].to_numpy()
        for set_name in cfg.FEATURE_SETS:
            if set_name == reference:
                continue
            s = d[d["feature_set"] == set_name].sort_values(["repeat", "fold"])["bal_acc"].to_numpy()
            diff = s - ref
            t, p = corrected_ttest(diff, n_train, n_test)
            rows.append({"model": model, "comparison": f"{set_name} vs {reference}",
                         "mean_diff_pct": diff.mean() * 100, "t": t, "p": p})
    out = pd.DataFrame(rows)
    out.to_csv(cfg.TABLES_DIR / "set_comparisons.csv", index=False)
    print("\nFeature set vs passive (corrected resampled t-test):")
    for _, r in out.iterrows():
        print(f"  {r['model']:12s} {r['comparison']:32s} "
              f"diff = {r['mean_diff_pct']:+5.1f} pts   t = {r['t']:5.2f}   p = {r['p']:.3f}")
    return out


if __name__ == "__main__":
    folds = pd.read_csv(cfg.TABLES_DIR / "fold_scores.csv")
    n = int(pd.read_csv(cfg.TABLES_DIR / "fold_scores_meta.csv")["n_cells"].iloc[0])
    compare_sets(folds, n)