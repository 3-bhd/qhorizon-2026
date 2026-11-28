"""Gold sweeps (a) encodings, (b) qubits, (c) training size, (f) shot noise. Seeds 0, 1, 2.

Same protocol as Silver v2: balanced subsample, preprocessing fit on it, setting (scale or gamma) x C chosen by
5-fold CV over the same 25-setting grid, refit, score on full KDDTest+. ZZ statevectors from src/fast_zz.py
(verified against qiskit to 5.8e-15). Reported: accuracy, F1, AUC (all, unseen), recall at 5% false alarm
(threshold on test normal traffic), training-kernel median, and g_min vs the classical family (lam = 1e-3).
Usage: python gold_sweeps.py [a|b|c|f] [output_dir]
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import fidelity_kernel, classical_twin_kernel
from src.fast_zz import zz_statevectors
from src.geometry import geometric_difference

PART = sys.argv[1]
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
OUTDIR.mkdir(parents=True, exist_ok=True)
import os
SEEDS = [int(x) for x in os.environ.get("SWEEP_SEEDS", "0,1,2").split(",")]
C_GRID = [0.1, 1, 10, 100, 1000]
SCALE_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
LR_C_GRID = list(np.logspace(-3, 4, 25))

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
normal = yte == 0


def score_metrics(score, pred):
    thr = np.quantile(score[normal], 0.95)
    return dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred), auc=roc_auc_score(yte, score),
                auc_unseen=roc_auc_score(yte[normal | unseen], score[normal | unseen]),
                unseen_recall_default=pred[unseen].mean(), unseen_recall_fa5=(score[unseen] > thr).mean())


def cv_select(build, grid, ytr, folds):
    """build(v) -> train kernel. Returns (v, C) maximizing 5-fold CV accuracy (first maximum wins)."""
    best = (-1, None, None)
    for v in grid:
        K = build(v)
        for C in C_GRID:
            s = np.mean([SVC(kernel="precomputed", C=C).fit(K[np.ix_(a, a)], ytr[a]).score(K[np.ix_(b, a)], ytr[b])
                         for a, b in folds])
            if s > best[0]:
                best = (s, v, C)
    return best[1], best[2]


def family(X):
    return [rbf_kernel(X, gamma=g) for g in GAMMA_GRID] + [classical_twin_kernel(s * X, s * X) for s in SCALE_GRID]


def run_kernel(name, kind, Xtr, ytr, Xte, folds, fam=None, reps=2, ent="linear", dmap=None, shots=None, rng=None):
    if kind == "zz":
        sv = lambda X, v: zz_statevectors(v * X, reps, ent, dmap)
        build_tr = lambda v: fidelity_kernel(sv(Xtr, v), sv(Xtr, v))
        grid = SCALE_GRID
    elif kind == "twin":
        build_tr = lambda v: classical_twin_kernel(v * Xtr, v * Xtr); grid = SCALE_GRID
    else:
        build_tr = lambda v: rbf_kernel(Xtr, gamma=v); grid = GAMMA_GRID
    v, C = cv_select(build_tr, grid, ytr, folds)
    if kind == "zz":
        Str = sv(Xtr, v); Ktr, Kte = fidelity_kernel(Str, Str), fidelity_kernel(sv(Xte, v), Str)
    elif kind == "twin":
        Ktr, Kte = classical_twin_kernel(v * Xtr, v * Xtr), classical_twin_kernel(v * Xte, v * Xtr)
    else:
        Ktr, Kte = rbf_kernel(Xtr, gamma=v), rbf_kernel(Xte, Xtr, gamma=v)
    out = []
    for sh in (shots or [None]):
        Kt, Ke = Ktr, Kte
        if sh is not None:  # each kernel entry estimated from sh shots of the compute-uncompute circuit
            Kt = rng.binomial(sh, np.clip(Ktr, 0, 1)) / sh
            Kt = np.triu(Kt, 1); Kt = Kt + Kt.T + np.eye(len(Kt))
            Ke = rng.binomial(sh, np.clip(Kte, 0, 1)) / sh
        clf = SVC(kernel="precomputed", C=C).fit(Kt, ytr)
        row = dict(model=name, setting=v, C=C, shots=sh if sh else "exact",
                   kernel_median=float(np.median(Ktr[~np.eye(len(Ktr), dtype=bool)])),
                   **score_metrics(clf.decision_function(Ke), clf.predict(Ke)))
        if fam is not None and kind == "zz" and sh is None:
            row["g_min"] = min(geometric_difference(Kc, Ktr, 1e-3) for Kc in fam)
        out.append(row)
    return out


def logreg(Xtr, ytr, Xte, folds):
    cv = {C: np.mean([LogisticRegression(C=C, max_iter=5000).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds])
          for C in LR_C_GRID}
    clf = LogisticRegression(C=max(cv, key=cv.get), max_iter=5000).fit(Xtr, ytr)
    return [dict(model="logistic regression", **score_metrics(clf.decision_function(Xte), clf.predict(Xte)))]


rows = []
for seed in SEEDS:
    t0 = time.time()
    configs = {"a": [(500, 8)], "b": [(500, n) for n in [2, 4, 6, 8, 10]], "c": [(n, 8) for n in [100, 250, 500, 1000]],
               "f": [(500, 8)]}[PART]
    for n_train, n_q in configs:
        tr = balanced_subsample(train_full, n_train, seed)
        prep = make_preprocessor(n_q).fit(tr)
        Xtr, Xte, ytr = prep.transform(tr), prep.transform(test), tr["y"].values
        folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
        tag = dict(seed=seed, n_train=n_train, n_qubits=n_q)
        if PART == "a":
            fam = family(Xtr)
            for dmap in [None, "xy"]:
                for ent in ["linear", "full"]:
                    for reps in [1, 2, 3]:
                        name = f"ZZ {'xy' if dmap else 'pi'}-map, {ent}, reps {reps}"
                        for r in run_kernel(name, "zz", Xtr, ytr, Xte, folds, fam, reps, ent, dmap):
                            rows.append({**tag, **r, "map": "xy" if dmap else "pi", "entanglement": ent, "reps": reps})
            for r in run_kernel("angle = classical twin", "twin", Xtr, ytr, Xte, folds):
                rows.append({**tag, **r})
        elif PART in "bc":
            fam = family(Xtr) if n_train <= 500 else None
            for r in run_kernel("quantum ZZ (pi-map)", "zz", Xtr, ytr, Xte, folds, fam):
                rows.append({**tag, **r})
            for name, kind in [("angle = classical twin", "twin"), ("RBF SVM", "rbf")]:
                for r in run_kernel(name, kind, Xtr, ytr, Xte, folds):
                    rows.append({**tag, **r})
            for r in logreg(Xtr, ytr, Xte, folds):
                rows.append({**tag, **r})
        elif PART == "f":
            rng = np.random.default_rng(seed)
            for r in run_kernel("quantum ZZ (pi-map)", "zz", Xtr, ytr, Xte, folds, shots=[None, 100, 1000, 10000], rng=rng):
                rows.append({**tag, **r})
        print(f"part {PART} seed {seed} n_train {n_train} qubits {n_q} done ({time.time() - t0:.0f}s)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUTDIR / f"gold_{PART}_runs.csv", index=False)
keys = {"a": ["model"], "b": ["model", "n_qubits"], "c": ["model", "n_train"], "f": ["model", "shots"]}[PART]
cols = [c for c in ["acc", "f1", "auc", "auc_unseen", "unseen_recall_fa5", "kernel_median", "g_min"] if c in df]
pd.set_option("display.width", 250)
summary = df.groupby(keys, sort=False)[cols].agg(["mean", "std"]).round(3)
summary.to_csv(OUTDIR / f"gold_{PART}_summary.csv")
print(summary.to_string())
