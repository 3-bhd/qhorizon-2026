"""Gold (d): is the quantum kernel geometry different from classical, and does it fit the attacks?

Part 1 (seeds 0, 1, 2; hyperparameters as tuned in Silver v2 for that seed):
  - geometric difference g(K_C || K_Q) on the 500 training points, for each quantum kernel vs RBF,
    linear and classical twin, at lam in {1e-5, 1e-3, 1e-1}; reference sqrt(N) = 22.4
  - centered kernel-target alignment of every kernel on: training points; a test sample of
    250 seen-type attacks + 250 normals; a test sample of 250 unseen-type attacks + 250 normals
Part 2 (seed 0): sweep the ZZ (pi-map) scale and track g vs RBF, alignment, and test accuracy.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel
from src.geometry import geometric_difference, centered_alignment

SEEDS, N_TRAIN, N_QUBITS, N_EVAL = [0, 1, 2], 500, 8, 250
LAMS = [1e-5, 1e-3, 1e-1]
QK = {"quantum ZZ (pi-map)": ("zz", None), "quantum ZZ (xy-map)": ("zz", "xy"), "quantum angle": ("angle", None)}

train_full, test = load("KDDTrain+"), load("KDDTest+")
unseen = tag_unseen(test, train_full).values
silver = pd.read_csv(ROOT / "results" / "silver_runs.csv")


def params(seed, model):
    return json.loads(silver[(silver.seed == seed) & (silver.model == model)].params.iloc[0])


def eval_sets(seed):
    rng = np.random.default_rng(100 + seed)
    normal = np.flatnonzero(test.y.values == 0)
    seen_att = np.flatnonzero((test.y.values == 1) & ~unseen)
    unseen_att = np.flatnonzero(unseen)
    pick = lambda a: rng.choice(a, N_EVAL, replace=False)
    return {"seen attacks vs normal": np.r_[pick(seen_att), pick(normal)],
            "unseen attacks vs normal": np.r_[pick(unseen_att), pick(normal)]}


def kernels_on(A, seed):
    """All kernels on point set A (rows already preprocessed), using seed's tuned hyperparameters."""
    K = {}
    for name, (kind, dmap) in QK.items():
        s = params(seed, name)["scale"]
        S = statevectors(make_feature_map(kind, N_QUBITS, data_map=dmap), s * A)
        K[name] = fidelity_kernel(S, S)
    K["classical twin"] = classical_twin_kernel(params(seed, "classical twin")["scale"] * A,
                                                params(seed, "classical twin")["scale"] * A)
    K["RBF"] = rbf_kernel(A, gamma=params(seed, "RBF SVM")["gamma"])
    K["linear"] = A @ A.T
    return K


rows_g, rows_a = [], []
for seed in SEEDS:
    tr = balanced_subsample(train_full, N_TRAIN, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    Xtr = prep.transform(tr)
    sets = {"train": (Xtr, tr.y.values)}
    for name, idx in eval_sets(seed).items():
        sets[name] = (prep.transform(test.iloc[idx]), test.y.values[idx])
    for set_name, (A, y) in sets.items():
        K = kernels_on(A, seed)
        for kname, Kk in K.items():
            rows_a.append(dict(seed=seed, set=set_name, kernel=kname, alignment=centered_alignment(Kk, y)))
        if set_name == "train":
            for q in QK:
                for c in ["RBF", "linear", "classical twin"]:
                    for lam in LAMS:
                        rows_g.append(dict(seed=seed, quantum=q, classical=c, lam=lam,
                                           g=geometric_difference(K[c], K[q], lam)))
    print(f"seed {seed} done", flush=True)

G, A = pd.DataFrame(rows_g), pd.DataFrame(rows_a)
G.to_csv(ROOT / "results" / "gold_d_geometric_difference.csv", index=False)
A.to_csv(ROOT / "results" / "gold_d_alignment.csv", index=False)
pd.set_option("display.width", 200)
print("\nGeometric difference g(K_C || K_Q), mean over 3 seeds (sqrt(N) = 22.4):")
print(G.groupby(["quantum", "classical", "lam"]).g.agg(["mean", "std"]).round(2).unstack("lam").to_string())
print("\nCentered alignment, mean (std) over 3 seeds:")
print(A.groupby(["kernel", "set"]).alignment.agg(["mean", "std"]).round(3).unstack("set").to_string())

# Part 2: scale sweep of the ZZ (pi-map) kernel, seed 0
seed = 0
tr = balanced_subsample(train_full, N_TRAIN, seed)
prep = make_preprocessor(N_QUBITS).fit(tr)
Xtr, ytr, Xte, yte = prep.transform(tr), tr.y.values, prep.transform(test), test.y.values
K_rbf = rbf_kernel(Xtr, gamma=params(seed, "RBF SVM")["gamma"])
K_lin = Xtr @ Xtr.T
C = params(seed, "quantum ZZ (pi-map)")["C"]
fm = make_feature_map("zz", N_QUBITS)
rows = []
for s in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
    Str, Ste = statevectors(fm, s * Xtr), statevectors(fm, s * Xte)
    Ktr = fidelity_kernel(Str, Str)
    pred = SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(fidelity_kernel(Ste, Str))
    off = Ktr[~np.eye(N_TRAIN, dtype=bool)]
    rows.append(dict(scale=s, kernel_median=float(np.median(off)),
                     g_vs_rbf=geometric_difference(K_rbf, Ktr), g_vs_linear=geometric_difference(K_lin, Ktr),
                     train_alignment=centered_alignment(Ktr, ytr), test_acc=float((pred == yte).mean()),
                     unseen_recall=float(pred[unseen].mean())))
    print(rows[-1], flush=True)
S = pd.DataFrame(rows)
S.to_csv(ROOT / "results" / "gold_d_scale_sweep_seed0.csv", index=False)
print(S.round(3).to_string())
