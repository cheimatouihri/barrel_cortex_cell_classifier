import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal
import scikit_posthocs as sp

import config as cfg

MODEL_COLORS = {"LogReg": "#4C72B0", "RandomForest": "#DD8452"}
CLASS_COLORS = {"EXC": "black", "PV": "red", "VIP": "blue", "SST": "darkorange"}

def plot_accuracy(res: pd.DataFrame):
    sets = list(cfg.FEATURE_SETS)
    x = np.arange(len(sets))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, m in enumerate(res["model"].unique()):
        r = res[res["model"] == m].set_index("feature_set").loc[sets]
        ax.bar(x + (i - 0.5) * w, r["acc_mean"] * 100, w, yerr=r["acc_sd"] * 100,
               capsize=3, label=m, color=MODEL_COLORS[m])
    ax.axhline(25, ls="--", color="grey", label="chance (25%)")
    ax.set_xticks(x, sets, rotation=20, ha="right")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / "Q4_accuracy.png", dpi=300)
    plt.close(fig)


def plot_confusions(cms, model_name, set_a="A: passive", set_b="E: all"):
    pairs = [(set_a, cms[f"{set_a} | {model_name}"]), (set_b, cms[f"{set_b} | {model_name}"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for k, (ax, (name, cm)) in enumerate(zip(axes, pairs)):
        im = ax.imshow(cm * 100, vmin=0, vmax=100, cmap="Blues")
        for i in range(len(cfg.CLASSES)):
            for j in range(len(cfg.CLASSES)):
                ax.text(j, i, f"{cm[i, j]*100:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(cfg.CLASSES)), cfg.CLASSES)
        ax.set_yticks(range(len(cfg.CLASSES)), cfg.CLASSES)
        ax.set_xlabel("Predicted class")
        if k == 0:
            ax.set_ylabel("True class")
        ax.set_title(f"{name} ({model_name})")
    fig.colorbar(im, ax=axes, label="% of true class", shrink=0.8)
    fig.savefig(cfg.FIG_DIR / f"Q4_confusion_{model_name}.png", dpi=300)
    plt.close(fig)


def plot_importance(imp: pd.Series, model_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(imp.index, imp.values * 100, color=MODEL_COLORS.get(model_name, "grey"))
    ax.set_xlabel("Drop in balanced accuracy (%)")
    ax.set_title(f"Feature importance, E: all ({model_name})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / f"Q4_importance_{model_name}.png", dpi=300)
    plt.close(fig)


def plot_timing_by_class():
    """ISI CV and burst index per cell class (cells with timing features)."""

    df = pd.read_csv(cfg.FEATURES_CSV).dropna(subset=["ISI_CV", "burst_index"])
    feats = [("ISI_CV", "ISI coefficient of variation"),
             ("burst_index", "Burst index (fraction of ISIs < 10 ms)")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    print("\nSpike-timing features per class (median [IQR]):")
    for ax, (col, label) in zip(axes, feats):
        groups = [df.loc[df["Cell_Type"] == c, col].to_numpy() for c in cfg.CLASSES]
        for i, (c, v) in enumerate(zip(cfg.CLASSES, groups)):
            x = i + rng.uniform(-0.15, 0.15, v.size)
            ax.scatter(x, v, s=14, facecolors="none", edgecolors=CLASS_COLORS[c])
            ax.errorbar(i + 0.3, v.mean(), yerr=v.std(ddof=1), fmt="o", color="black", capsize=3)
        H, p = kruskal(*groups)
        ax.set_xticks(range(len(cfg.CLASSES)), cfg.CLASSES)
        ax.set_ylabel(label)
        ax.set_title(f"Kruskal-Wallis p = {p:.1e}", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        print(f"  {col}: " + "  ".join(
            f"{c} {np.median(v):.2f} [{np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}] (n={v.size})"
            for c, v in zip(cfg.CLASSES, groups)) + f"   KW p = {p:.1e}")
        try:
            long = pd.DataFrame([(c, x) for c, v in zip(cfg.CLASSES, groups) for x in v],
                                columns=["cls", "val"])
            print(sp.posthoc_dunn(long, val_col="val", group_col="cls", p_adjust="holm")
                  .loc[cfg.CLASSES, cfg.CLASSES].map(lambda x: f"{x:.1e}").to_string())
        except ImportError:
            pass
    fig.tight_layout()
    fig.savefig(cfg.FIG_DIR / "Q4_spike_timing_by_class.png", dpi=300)
    plt.close(fig)


def build_plots(model_name=None):
    """Draw every figure from the saved results; uses the best model available."""
    res = pd.read_csv(cfg.RESULTS_CSV)
    cms = dict(np.load(cfg.CONFUSION_NPZ))

    if model_name is None:
        r = res[res["feature_set"] == "E: all"]
        model_name = r.sort_values("acc_mean").iloc[-1]["model"]
    imp = pd.read_csv(cfg.TABLES_DIR / f"feature_importance_{model_name}.csv", index_col=0)

    plot_accuracy(res)
    for m in res["model"].unique():
        imp = pd.read_csv(cfg.TABLES_DIR / f"feature_importance_{m}.csv", index_col=0)
        plot_confusions(cms, m)
        plot_importance(imp["drop_in_bal_acc"], m)
    plot_timing_by_class()
    print(f"Figures saved to {cfg.FIG_DIR}")
