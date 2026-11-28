"""Gold (d2): verify the single-seed finding that kernel-target alignment picks better kernel settings
than CV accuracy (which saturates near 0.98).

For seeds 0 to 4 and every kernel model (3 quantum kernels, classical twin, RBF):
  1. choose scale (quantum, twin) or gamma (RBF) by the highest centered alignment on the 500 training
     points (training labels only), from the same grid as Silver v2
  2. choose C by 5-fold CV on the training points (same grid as Silver v2)
  3. score on full KDDTest+
Compared side by side with the CV-tuned Silver v2 results.
Also: g_min = min over the classical family (RBF at every gamma, twin at every scale) of g(K_C || K_Q)
for the alignment-selected quantum kernel (Huang et al. take the minimum over classical models).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel
from src.geometry import geometric_difference, centered_alignment

SEEDS, N_TRAIN, N_QUBITS = [0, 1, 2, 3, 4], 500, 8
C_GRID = [0.1, 1, 10, 100, 1000]
SCALE_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
LAMS = [1e-5, 1e-3, 1e-1]
QK = {"quantum ZZ (pi-map)": ("zz", None), "quantum ZZ (xy-map)": ("zz", "xy"), "quantum angle": ("angle", None)}

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen


def metrics(pred):
    return dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred), attack_recall=pred[yte == 1].mean(),
                unseen_recall=pred[unseen].mean(), seen_recall=pred[seen].mean(), false_alarm=pred[yte == 0].mean())


def best_C(K, y, folds):
    scores = {C: np.mean([SVC(kernel="precomputed", C=C).fit(K[np.ix_(a, a)], y[a]).score(K[np.ix_(b, a)], y[b])
                          for a, b in folds]) for C in C_GRID}
    return max(scores, key=scores.get)


rows = []
for seed in SEEDS:
    t0 = time.time()
    tr = balanced_subsample(train_full, N_TRAIN, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    Xtr, Xte, ytr = prep.transform(tr), prep.transform(test), tr["y"].values
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))

    # Classical family for g_min
    family = [rbf_kernel(Xtr, gamma=g) for g in GAMMA_GRID] + \
             [classical_twin_kernel(s * Xtr, s * Xtr) for s in SCALE_GRID]

    # Kernel builders: name -> function(setting) returning (K_train, K_test_vs_train)
    def quantum(kind, dmap):
        fm = make_feature_map(kind, N_QUBITS, data_map=dmap)
        def build(s, need_test):
            Str = statevectors(fm, s * Xtr); Ktr = fidelity_kernel(Str, Str)
            return Ktr, (fidelity_kernel(statevectors(fm, s * Xte), Str) if need_test else None)
        return build, SCALE_GRID
    builders = {n: quantum(k, d) for n, (k, d) in QK.items()}
    builders["classical twin"] = (lambda s, nt: (classical_twin_kernel(s * Xtr, s * Xtr),
                                                 classical_twin_kernel(s * Xte, s * Xtr) if nt else None), SCALE_GRID)
    builders["RBF SVM"] = (lambda g, nt: (rbf_kernel(Xtr, gamma=g), rbf_kernel(Xte, Xtr, gamma=g) if nt else None), GAMMA_GRID)

    for name, (build, grid) in builders.items():
        align = {v: centered_alignment(build(v, False)[0], ytr) for v in grid}
        v = max(align, key=align.get)
        Ktr, Kte = build(v, True)
        C = best_C(Ktr, ytr, folds)
        pred = SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kte)
        row = dict(seed=seed, model=name, selection="alignment", params=json.dumps({"setting": v, "C": C}),
                   train_alignment=align[v], kernel_median=float(np.median(Ktr[~np.eye(N_TRAIN, dtype=bool)])),
                   **metrics(pred))
        if name in QK:
            for lam in LAMS:
                row[f"g_min_lam{lam:g}"] = min(geometric_difference(Kc, Ktr, lam) for Kc in family)
        rows.append(row)
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)

new = pd.DataFrame(rows)
new.to_csv(ROOT / "results" / "gold_d2_alignment_tuned_runs.csv", index=False)

old = pd.read_csv(ROOT / "results" / "silver_runs.csv")
old = old[old.model.isin(new.model.unique())].assign(selection="CV (Silver v2)")
both = pd.concat([old, new], ignore_index=True)
num = ["acc", "f1", "unseen_recall", "seen_recall", "false_alarm"]
pd.set_option("display.width", 250)
print("\nMean (std) over 5 seeds:")
print(both.groupby(["model", "selection"], sort=False)[num].agg(["mean", "std"]).round(3).to_string())
print("\nPer-seed unseen recall:")
print(both.pivot_table(index=["model", "selection"], columns="seed", values="unseen_recall").round(3).to_string())
print("\nPer-seed accuracy:")
print(both.pivot_table(index=["model", "selection"], columns="seed", values="acc").round(3).to_string())
print("\nChosen settings (alignment selection):")
print(new.pivot_table(index="model", columns="seed", values="params", aggfunc="first").to_string())
gcols = [c for c in new.columns if c.startswith("g_min")]
print("\ng_min over the classical family (sqrt(N) = 22.4):")
print(new[new.model.isin(QK)].groupby("model")[gcols].agg(["mean", "min", "max"]).round(2).to_string())
