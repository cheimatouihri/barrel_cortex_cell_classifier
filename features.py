import pickle
import sys

import numpy as np
import pandas as pd

import config as cfg


def load_part1_part2() -> pd.DataFrame:
    """Part 1 properties + depth + Part 2 whisking responses, one row per cell."""
    with open(cfg.RESULTS_DIR / "Result_1.pkl", "rb") as f:
        r1 = pd.concat(pickle.load(f).values(), ignore_index=True)
    with open(cfg.RESULTS_DIR / "Result_2.pkl", "rb") as f:
        r2 = pd.concat(pickle.load(f).values(), ignore_index=True)

    df = r1[["Cell_Name", "Cell_Type", "Cell_Depth", "Firing_Rate", "AP_Threshold",
             "AP_Duration", "mean_Vm", "SD_Vm", "FFT_LF", "FFT_HF"]].copy()
    for c in ["AP_Threshold", "mean_Vm", "SD_Vm", "FFT_LF", "FFT_HF"]:
        df[c] = df[c] * 1000                          # V -> mV
    df["log_FR"] = np.log10(df["Firing_Rate"].replace(0, np.nan))

    whisk = pd.DataFrame({
        "Cell_Name": r2["Cell_Name"],
        "whisk_dVm": (r2["Vm_Amplitude_post"] - r2["Vm_Amplitude_pre"]) * 1000,
        "whisk_dFR": r2["AP_FiringRate_post"] - r2["AP_FiringRate_pre"],
    })
    df = df.merge(whisk, on="Cell_Name", how="left")
    df["Mouse"] = df["Cell_Name"].str.split("_").str[0]
    return df


def isi_features(isis: np.ndarray) -> dict:
    """ISI coefficient of variation and burst index from a set of ISIs (s)."""
    if isis.size < cfg.MIN_ISI:
        return {"ISI_CV": np.nan, "burst_index": np.nan, "n_ISI": isis.size}
    return {
        "ISI_CV": isis.std() / isis.mean(),
        "burst_index": np.mean(isis < cfg.BURST_ISI),
        "n_ISI": isis.size,
    }


def compute_spike_timing() -> pd.DataFrame:
    """Re-detect APs in free-whisking sweeps and compute timing features per cell.

    ISIs are computed within each sweep, never across sweep boundaries.
    """
    sys.path.insert(0, str(cfg.ROOT / "src"))
    from bio482.ap_detection import detect_aps
    from bio482.io import Bio482Dataset

    ds = Bio482Dataset(cfg.DATA_DIR)
    rows = []
    for cell_type in cfg.CLASSES:
        for cell_id, meta, sweep_indices in ds.iter_cells(cfg.SWEEP_TYPE, cell_type):
            sr = meta["Sweep_MembranePotential_SamplingRate"]
            slope = meta["Cell_APThreshold_Slope"]
            isis = []
            for i in sweep_indices:
                vm = ds.get_sweep(i).membrane_potential
                ap = detect_aps(vm, sr, slope)
                if ap.shape[0] > 1:
                    isis.append(np.diff(np.sort(ap[:, 2])))   # col 2 = AP peak time (s)
            isis = np.concatenate(isis) if isis else np.array([])
            rows.append({"Cell_Name": cell_id, **isi_features(isis)})
        print(f"  spike timing done for {cell_type}")
    ds.close()
    return pd.DataFrame(rows)


def build_features(force: bool = False) -> pd.DataFrame:
    """Build or load feature table."""
    if cfg.FEATURES_CSV.exists() and not force:
        print(f"Loading cached features: {cfg.FEATURES_CSV.name}")
        return pd.read_csv(cfg.FEATURES_CSV)

    print("Loading Part 1 and Part 2 results...")
    df = load_part1_part2()
    print("Computing spike-timing features (re-detects APs, a few minutes)...")
    df = df.merge(compute_spike_timing(), on="Cell_Name", how="left")
    df.to_csv(cfg.FEATURES_CSV, index=False)
    print(f"Saved {cfg.FEATURES_CSV}")
    return df


def complete_cases(df: pd.DataFrame) -> pd.DataFrame:
    """make sure all sets are compared on the same cells."""
    all_feats = cfg.FEATURE_SETS["E: all"]
    common = df.dropna(subset=all_feats + ["Cell_Type"]).reset_index(drop=True)
    print(f"\nCells with all features: {len(common)} / {len(df)}")
    print(common["Cell_Type"].value_counts().reindex(cfg.CLASSES).to_string())
    print(f"Mice: {common['Mouse'].nunique()}")
    missing = df[all_feats].isna().sum()
    print("Missing values per feature (all cells):")
    print(missing[missing > 0].to_string() if missing.any() else "  none")
    return common
