# BIO-482 Mini-Project : Cell-class classifier

Can the class of a cortical neuron (**EXC, PV, VIP or SST**) be predicted from its
in vivo membrane potential (Vm) properties, and does adding **cortical depth**,
**whisking-related responses** or **spike timing** improve this prediction?

This repository contains the code for the personal question (Question 4) of the
BIO-482 mini-project, based on whole-cell recordings from layer 2/3 of the
mouse barrel cortex.

**The data and the course code are not included in this repository**.

### Data

The recordings come from Kiritani et al. (2023) and are publicly available:

> Kiritani T, Pala A, Gasselin C, Crochet S, Petersen CCH (2023). Membrane potential
> dynamics of excitatory and inhibitory neurons in mouse barrel cortex during active
> whisker sensing. *PLOS ONE* 18: e0287174.
> Dataset: Zenodo, [doi:10.5281/zenodo.7833080](https://doi.org/10.5281/zenodo.7833080)

### Repository structure

| File | Content |
|---|---|
| `config.py` | Paths, feature sets, model list and analysis parameters |
| `features.py` | **Step 1** builds one row per cell: Part 1 properties, depth, whisking responses and spike-timing features |
| `models.py` | **Step 2** trains and evaluates the classifiers (cross-validation, permutation test, feature importance) |
| `stats_tests.py` | Compares each feature set with the passive set (corrected resampled t-test) |
| `plots.py` | **Step 3** draws the figures from the saved results |
| `main.py` | Runs the steps, all at once or one by one |
| `requirements.txt` | Python dependencies |

### Setup

This code depends on files from course project folder, which are not part of
this repository.

```
BIO482_MiniProject_2026_Python
├── src/bio482/          # course Python package (AP detection, data loader)
├── converted_data/      # converted dataset (bio482_metadata.parquet, bio482_traces.h5)
├── Results/
│   ├── Result_1.pkl     # output of the course Part 1 notebook
│   └── Result_2.pkl     # output of the course Part 2 notebook
├── config.py, features.py, models.py, plots.py, main.py
└── ...
```

```bash
conda env create -f Bio482_v3.yml   
conda activate bio482
pip install -r requirements.txt
```

### Usage

Run from the repository folder:

```bash
python main.py                                 # all steps
python main.py --features                      # step 1 only
python main.py --models                        # step 2 only (both models)
python main.py --models --model LogReg         # step 2, logistic regression only
python main.py --models --model RandomForest   # step 2, random forest only
python main.py --plots                         # step 3 only
python main.py --models --n-perm 20            # quick test (fewer permutations)
python main.py --features --force              # recompute the feature table
```

### Method

**Features** (one row per cell, free-whisking sweeps):

| Set | Features |
|---|---|
| A: passive | log firing rate, AP threshold, AP duration, mean Vm, Vm SD, FFT amplitude 1–10 Hz and 30–90 Hz |
| B: A + depth | + recording depth (µm) |
| C: A + whisking | + change in Vm and firing rate at whisking onset |
| D: A + spike timing | + ISI coefficient of variation, burst index (fraction of ISIs < 10 ms) |
| E: all | A + depth + whisking + spike timing |

All feature sets are compared on the **same cells** (cells with every feature).

**Models:** multinomial logistic regression (linear) and random forest (non-linear),
with balanced class weights.

**Validation:** 5-fold cross-validation grouped by mouse (cells from the same mouse
are never in both training and test sets), repeated 10 times.

**Evaluation:** balanced accuracy (chance = 25%), per-class recall, confusion
matrices, a label-permutation test against chance, and permutation feature
importance on held-out folds.
