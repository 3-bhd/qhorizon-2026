"""Silver: fair comparison of kernel models and classical baselines.

Protocol (D1, D7): for each of 5 seeds, draw a balanced 500-point training subsample, fit
preprocessing on it, tune every model with the same 5-fold CV and the same number of settings
(25), refit on the whole subsample, score on full KDDTest+. Reported as mean and std over seeds.
"""
import json, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.kernels import make_feature_map, statevectors, fidelity_kernel, classical_twin_kernel

SEEDS, N_TRAIN, N_QUBITS = [0, 1, 2, 3, 4], 500, 8
C_GRID = [0.1, 1, 10, 100, 1000]
SCALE_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]     # quantum feature scale (radians per std)
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]   # RBF width
LR_C_GRID = list(np.logspace(-3, 4, 25))  # logistic regression has one knob: 25 values
QUANTUM = {"quantum ZZ (pi-map)": ("zz", None), "quantum ZZ (xy-map)": ("zz", "xy"),
           "quantum angle": ("angle", None)}

train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen


def metrics(pred):
    return dict(acc=accuracy_score(yte, pred), f1=f1_score(yte, pred),
                attack_recall=pred[yte == 1].mean(), unseen_recall=pred[unseen].mean(),
                seen_recall=pred[seen].mean(), false_alarm=pred[yte == 0].mean())


def cv_precomputed(K, y, folds):
    """Mean CV accuracy for each C on a precomputed kernel."""
    out = {}
    for C in C_GRID:
        s = []
        for tr, va in folds:
            clf = SVC(kernel="precomputed", C=C).fit(K[np.ix_(tr, tr)], y[tr])
            s.append((clf.predict(K[np.ix_(va, tr)]) == y[va]).mean())
        out[C] = float(np.mean(s))
    return out


rows = []
for seed in SEEDS:
    t0 = time.time()
    tr = balanced_subsample(train_full, N_TRAIN, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    Xtr, Xte, ytr = prep.transform(tr), prep.transform(test), tr["y"].values
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))

    # Quantum kernels and the classical twin: grid over scale x C
    kernel_models = dict(QUANTUM, **{"classical twin": ("twin", None)})
    for name, (kind, dmap) in kernel_models.items():
        best = (-1, None, None)
        fm = None if kind == "twin" else make_feature_map(kind, N_QUBITS, data_map=dmap)
        for s in SCALE_GRID:
            if kind == "twin":
                K = classical_twin_kernel(s * Xtr, s * Xtr)
            else:
                St = statevectors(fm, s * Xtr); K = fidelity_kernel(St, St)
            for C, sc in cv_precomputed(K, ytr, folds).items():
                if sc > best[0]:
                    best = (sc, s, C)
        sc, s, C = best
        if kind == "twin":
            Ktr, Kte = classical_twin_kernel(s * Xtr, s * Xtr), classical_twin_kernel(s * Xte, s * Xtr)
        else:
            Str = statevectors(fm, s * Xtr); Ste = statevectors(fm, s * Xte)
            Ktr, Kte = fidelity_kernel(Str, Str), fidelity_kernel(Ste, Str)
        pred = SVC(kernel="precomputed", C=C).fit(Ktr, ytr).predict(Kte)
        off = Ktr[~np.eye(N_TRAIN, dtype=bool)]
        rows.append(dict(seed=seed, model=name, cv_acc=sc, params=json.dumps({"scale": s, "C": C}),
                         kernel_median=float(np.median(off)), **metrics(pred)))

    # RBF SVM: grid over gamma x C
    best = (-1, None)
    for g, C in product(GAMMA_GRID, C_GRID):
        sc = np.mean([SVC(C=C, gamma=g).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds])
        if sc > best[0]:
            best = (sc, (g, C))
    sc, (g, C) = best
    pred = SVC(C=C, gamma=g).fit(Xtr, ytr).predict(Xte)
    rows.append(dict(seed=seed, model="RBF SVM", cv_acc=sc, params=json.dumps({"gamma": g, "C": C}), **metrics(pred)))

    # Logistic regression: 16 values of C
    best = (-1, None)
    for C in LR_C_GRID:
        sc = np.mean([LogisticRegression(C=C, max_iter=5000).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds])
        if sc > best[0]:
            best = (sc, C)
    sc, C = best
    pred = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr).predict(Xte)
    rows.append(dict(seed=seed, model="logistic regression", cv_acc=sc, params=json.dumps({"C": float(C)}), **metrics(pred)))

    # References (untuned defaults), same 500 points and 8 features
    for name, m in [("ref: random forest (same data)", RandomForestClassifier(300, random_state=seed, n_jobs=-1)),
                    ("ref: gradient boosting (same data)", HistGradientBoostingClassifier(random_state=seed))]:
        rows.append(dict(seed=seed, model=name, params="defaults", **metrics(m.fit(Xtr, ytr).predict(Xte))))
    print(f"seed {seed} done in {time.time() - t0:.0f}s", flush=True)

# Ceiling references: all 125,973 training rows, all features (no PCA), untuned defaults
cols = make_preprocessor(N_QUBITS).named_steps["columns"].fit(train_full)
Xf, Xtf = cols.transform(train_full), cols.transform(test)
for name, m in [("ceiling: random forest (full data)", RandomForestClassifier(300, random_state=0, n_jobs=-1)),
                ("ceiling: gradient boosting (full data)", HistGradientBoostingClassifier(random_state=0))]:
    t = time.time()
    rows.append(dict(seed=-1, model=name, params="defaults", **metrics(m.fit(Xf, train_full["y"].values).predict(Xtf))))
    print(f"{name} in {time.time() - t:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "silver_runs.csv", index=False)
num = ["acc", "f1", "attack_recall", "unseen_recall", "seen_recall", "false_alarm"]
summary = df.groupby("model", sort=False)[num].agg(["mean", "std"]).round(3)
summary.to_csv(ROOT / "results" / "silver_summary.csv")
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(summary)
    print(df[["seed", "model", "params", "cv_acc", "kernel_median"]].to_string())
