"""Gold (e): positive control. Can the method detect a quantum advantage when one exists?

For seeds 0, 1, 2: take 700 balanced points from KDDTrain+, preprocess (fit on these points).
For the ZZ (pi-map) kernel at scales 0.1 (alignment-tuned, small g), 0.3 and 1.0:
  - g_min: smallest g(K_C || K_Q) over the classical family (RBF at 5 gammas, twin at 5 scales), lam = 1e-3
  - engineered labels from K_Q against that closest classical kernel (Huang et al. 2021 construction)
  - 5 stratified 500/200 splits: quantum SVM with K_Q (C by 5-fold CV) vs best classical kernel
    (kernel and C chosen by 5-fold CV over the whole family, 25 settings)
  - the same comparison with the real attack/normal labels, as a reference
Prediction from the theory: the quantum win on engineered labels grows with g_min.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, balanced_subsample, make_preprocessor
from src.kernels import fidelity_kernel, classical_twin_kernel
from src.fast_zz import zz_statevectors
from src.geometry import geometric_difference, engineered_labels

SEEDS, N_POINTS, N_QUBITS, LAM = [0, 1, 2], 700, 8, 1e-3
SCALES = [0.1, 0.3, 1.0]
C_GRID = [0.1, 1, 10, 100, 1000]
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
TWIN_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def cv_best(kernels, y, idx, seed):
    """Best (kernel index, C) by 5-fold CV inside idx; kernels: list of full N x N matrices."""
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, y[idx]))
    best = (-1, None, None)
    for k, K in enumerate(kernels):
        Ks = K[np.ix_(idx, idx)]
        for C in C_GRID:
            s = np.mean([SVC(kernel="precomputed", C=C).fit(Ks[np.ix_(a, a)], y[idx][a])
                         .score(Ks[np.ix_(b, a)], y[idx][b]) for a, b in folds])
            if s > best[0]:
                best = (s, k, C)
    return best[1], best[2]


def test_acc(K, C, y, tr, te):
    return SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], y[tr]).score(K[np.ix_(te, tr)], y[te])


train_full = load("KDDTrain+")
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)
rows = []
for seed in SEEDS:
    pts = balanced_subsample(train_full, N_POINTS, 1000 + seed)
    X = make_preprocessor(N_QUBITS).fit_transform(pts)
    y_real = pts["y"].values
    family = [rbf_kernel(X, gamma=g) for g in GAMMA_GRID] + [classical_twin_kernel(s * X, s * X) for s in TWIN_GRID]
    for scale in SCALES:
        S = zz_statevectors(scale * X)  # verified equal to qiskit (experiments/check_fast_zz.py)
        KQ = fidelity_kernel(S, S)
        gs = [geometric_difference(Kc, KQ, LAM) for Kc in family]
        closest = int(np.argmin(gs))
        y_eng = engineered_labels(family[closest], KQ, LAM)
        for labels_name, y in [("engineered", y_eng), ("real", y_real)]:
            splits = StratifiedShuffleSplit(5, test_size=200, random_state=seed).split(X, y)
            for split, (tr, te) in enumerate(splits):
                _, Cq = cv_best([KQ], y, tr, seed)
                k, Cc = cv_best(family, y, tr, seed)
                rows.append(dict(seed=seed, scale=scale, g_min=min(gs), labels=labels_name, split=split,
                                 quantum_acc=test_acc(KQ, Cq, y, tr, te),
                                 classical_acc=test_acc(family[k], Cc, y, tr, te),
                                 classical_choice=("RBF g=%g" % GAMMA_GRID[k]) if k < 5 else ("twin s=%g" % TWIN_GRID[k - 5])))
        print(f"seed {seed} scale {scale}: g_min {min(gs):.2f} (closest: {'RBF' if closest < 5 else 'twin'})", flush=True)

df = pd.DataFrame(rows)
df["quantum_minus_classical"] = df.quantum_acc - df.classical_acc
df.to_csv(OUTDIR / "gold_e_control_runs.csv", index=False)
pd.set_option("display.width", 200)
summary = df.groupby(["scale", "labels"]).agg(
    g_min=("g_min", "mean"), quantum=("quantum_acc", "mean"), classical=("classical_acc", "mean"),
    gap=("quantum_minus_classical", "mean"), gap_std=("quantum_minus_classical", "std"),
    quantum_wins=("quantum_minus_classical", lambda d: f"{(d > 0).sum()}/{len(d)}")).round(3)
print(summary.to_string())
summary.to_csv(OUTDIR / "gold_e_control_summary.csv")
