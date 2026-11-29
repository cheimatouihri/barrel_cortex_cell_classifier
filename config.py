from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "Results"
TABLES_DIR = ROOT / "Tables"
FIG_DIR = ROOT / "Figures"
DATA_DIR = ROOT / "converted_data"
Q4_DIR = RESULTS_DIR / "PART_4"   

FEATURES_CSV = TABLES_DIR / "features.csv"
RESULTS_CSV = TABLES_DIR / "class_results.csv"
CONFUSION_NPZ = Q4_DIR / "confusion_matrices.npz"
IMPORTANCE_CSV = TABLES_DIR / "feature_importance.csv"

CLASSES = ["EXC", "PV", "VIP", "SST"]

PASSIVE = ["log_FR", "AP_Threshold", "AP_Duration", "mean_Vm", "SD_Vm", "FFT_LF", "FFT_HF"]
DEPTH = ["Cell_Depth"]
WHISK = ["whisk_dVm", "whisk_dFR"]
TIMING = ["ISI_CV", "burst_index"]

FEATURE_SETS = {
    "A: passive": PASSIVE,
    "B: A + depth": PASSIVE + DEPTH,
    "C: A + whisking": PASSIVE + WHISK,
    "D: A + spike timing": PASSIVE + TIMING,
    "E: all": PASSIVE + DEPTH + WHISK + TIMING,
}
MODELS = ["LogReg", "RandomForest"]

SWEEP_TYPE = "free whisking"
BURST_ISI = 0.010     # s, ISIs shorter than this count as burst ISIs
MIN_ISI = 10          # minimum number of ISIs to compute timing features

N_SPLITS = 5          # CV folds, grouped by mouse
N_REPEATS = 10        # CV repeats with different shuffles
N_PERM = 100          # label permutations for the significance test
SEED = 0

def make_dirs():
    for d in (TABLES_DIR, FIG_DIR, Q4_DIR):
        d.mkdir(parents=True, exist_ok=True)
