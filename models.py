import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as cfg


def build_model(name: str, seed: int):
    if name == "LogReg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000))
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            random_state=seed, n_jobs=-1)
    raise ValueError(name)


def _xyg(df, features):
    return (df[features].to_numpy(float),
            df["Cell_Type"].to_numpy(),
            df["Mouse"].to_numpy())


def cv_predict(model_name, X, y, groups, seed, return_folds=False):
    """Out-of-fold predictions; folds grouped by mouse, stratified by class.

    With return_folds=True also returns, for each fold, the balanced accuracy on
    the test cells and on the training cells (to check for overfitting).
    """
    cv = StratifiedGroupKFold(n_splits=cfg.N_SPLITS, shuffle=True, random_state=seed)
    pred = np.empty_like(y)
    folds = []
    for k, (train, test) in enumerate(cv.split(X, y, groups)):
        model = build_model(model_name, seed).fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        if return_folds:
            folds.append({"fold": k,
                          "bal_acc": balanced_accuracy_score(y[test], pred[test]),
                          "train_bal_acc": balanced_accuracy_score(y[train], model.predict(X[train]))})
    return (pred, folds) if return_folds else pred


def evaluate(df, features, model_name, n_perm, rng):
    """Repeated grouped CV + permutation test for one feature set and model."""
    X, y, g = _xyg(df, features)

    accs, recalls, cms, fold_rows = [], [], [], []
    for rep in range(cfg.N_REPEATS):
        pred, folds = cv_predict(model_name, X, y, g, seed=rep, return_folds=True)
        accs.append(balanced_accuracy_score(y, pred))
        recalls.append(recall_score(y, pred, labels=cfg.CLASSES, average=None))
        cms.append(confusion_matrix(y, pred, labels=cfg.CLASSES, normalize="true"))
        fold_rows += [{"repeat": rep, **f} for f in folds]

    null = np.array([
        balanced_accuracy_score(y_p, cv_predict(model_name, X, y_p, g, seed=p))
        for p, y_p in enumerate(rng.permutation(y) for _ in range(n_perm))
    ])
    acc = float(np.mean(accs))
    p_val = (np.sum(null >= acc) + 1) / (n_perm + 1)
    train_acc = float(np.mean([f["train_bal_acc"] for f in fold_rows]))

    return {"acc_mean": acc, "acc_sd": float(np.std(accs)), "train_acc": train_acc,
            "recall": np.mean(recalls, axis=0), "cm": np.mean(cms, axis=0),
            "null_mean": float(null.mean()), "p_perm": p_val, "folds": fold_rows}


def run_all(df, models=cfg.MODELS, n_perm=cfg.N_PERM):
    """Evaluate every feature set for the chosen models; merge with saved results."""
    rng = np.random.default_rng(cfg.SEED)
    rows, cms, fold_rows = [], {}, []
    for set_name, feats in cfg.FEATURE_SETS.items():
        for model_name in models:
            r = evaluate(df, feats, model_name, n_perm, rng)
            cms[f"{set_name} | {model_name}"] = r["cm"]
            fold_rows += [{"feature_set": set_name, "model": model_name, **f} for f in r["folds"]]
            rows.append({"feature_set": set_name, "model": model_name,
                         "acc_mean": r["acc_mean"], "acc_sd": r["acc_sd"],
                         "train_acc": r["train_acc"],
                         "null_mean": r["null_mean"], "p_perm": r["p_perm"],
                         **{f"recall_{c}": v for c, v in zip(cfg.CLASSES, r["recall"])}})
            print(f"{set_name:22s} {model_name:12s} "
                  f"test = {r['acc_mean']*100:5.1f} ± {r['acc_sd']*100:4.1f} %  "
                  f"train = {r['train_acc']*100:5.1f} %  "
                  f"(null {r['null_mean']*100:4.1f} %, p = {r['p_perm']:.3f})  "
                  + "  ".join(f"{c}:{v*100:3.0f}" for c, v in zip(cfg.CLASSES, r["recall"])))

    new, folds = pd.DataFrame(rows), pd.DataFrame(fold_rows)
    # merge with results of models run earlier (replace rows of the models just rerun)
    fold_csv = cfg.TABLES_DIR / "fold_scores.csv"
    if cfg.RESULTS_CSV.exists():
        old = pd.read_csv(cfg.RESULTS_CSV)
        new = pd.concat([old[~old["model"].isin(models)], new], ignore_index=True)
    if fold_csv.exists():
        old = pd.read_csv(fold_csv)
        folds = pd.concat([old[~old["model"].isin(models)], folds], ignore_index=True)
    new.to_csv(cfg.RESULTS_CSV, index=False)
    folds.to_csv(fold_csv, index=False)
    pd.DataFrame({"n_cells": [len(df)]}).to_csv(cfg.TABLES_DIR / "fold_scores_meta.csv", index=False)

    if cfg.CONFUSION_NPZ.exists():
        cms = {**dict(np.load(cfg.CONFUSION_NPZ)), **cms}
    np.savez(cfg.CONFUSION_NPZ, **cms)
    print(f"\nSaved {cfg.RESULTS_CSV}, {fold_csv} and {cfg.CONFUSION_NPZ}")
    return new


def best_model(res: pd.DataFrame, set_name="E: all") -> str:
    r = res[res["feature_set"] == set_name]
    return r.sort_values("acc_mean").iloc[-1]["model"]


def feature_importance(df, model_name, set_name="E: all", seed=cfg.SEED):
    """Permutation importance on held-out folds, saved per model."""
    features = cfg.FEATURE_SETS[set_name]
    X, y, g = _xyg(df, features)
    cv = StratifiedGroupKFold(n_splits=cfg.N_SPLITS, shuffle=True, random_state=seed)
    imps = []
    for train, test in cv.split(X, y, g):
        model = build_model(model_name, seed).fit(X[train], y[train])
        r = permutation_importance(model, X[test], y[test], scoring="balanced_accuracy",
                                   n_repeats=20, random_state=seed)
        imps.append(r.importances_mean)
    imp = pd.Series(np.mean(imps, axis=0), index=features, name="drop_in_bal_acc").sort_values()
    out = cfg.TABLES_DIR / f"feature_importance_{model_name}.csv"
    imp.to_csv(out)
    print(f"Saved {out}")
    return imp