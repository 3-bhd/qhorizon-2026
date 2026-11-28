"""Shared experiment protocol used by the submission notebook.

Protocol (decisions D1, D3, D7): balanced 500-point training subsample per seed, preprocessing fit on it,
every kernel model tuned by the same 5-fold CV over 25 settings (5 scales or gammas x 5 values of C;
ties keep the first setting checked), refit on the subsample, scored on full KDDTest+.
Quantum ZZ statevectors come from src/fast_zz.py (equal to qiskit's to ~1e-15).
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from .data import balanced_subsample, make_preprocessor
from .fast_zz import zz_statevectors
from .geometry import geometric_difference
from .kernels import classical_twin_kernel, fidelity_kernel

C_GRID = [0.1, 1, 10, 100, 1000]
SCALE_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]
LR_C_GRID = list(np.logspace(-3, 4, 25))
KERNEL_MODELS = {
    "quantum ZZ (pi-map)": dict(kind="zz", dmap=None),
    "quantum ZZ (xy-map)": dict(kind="zz", dmap="xy"),
    "quantum angle / classical twin": dict(kind="twin"),  # identical kernels (proved in section 2)
    "RBF SVM": dict(kind="rbf"),
}


class Evaluator:
    """Holds the test set and computes every metric we report from a model's score and prediction."""

    def __init__(self, test, unseen):
        self.y = test["y"].values
        self.unseen = np.asarray(unseen)
        self.seen = (self.y == 1) & ~self.unseen
        self.normal = self.y == 0

    def __call__(self, score, pred):
        y, n, u, s = self.y, self.normal, self.unseen, self.seen
        thr5, thr1 = np.quantile(score[n], 0.95), np.quantile(score[n], 0.99)
        return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred),
                    unseen_recall=pred[u].mean(), seen_recall=pred[s].mean(), false_alarm=pred[n].mean(),
                    auc=roc_auc_score(y, score), auc_unseen=roc_auc_score(y[n | u], score[n | u]),
                    unseen_recall_fa5=(score[u] > thr5).mean(), seen_recall_fa5=(score[s] > thr5).mean(),
                    unseen_recall_fa1=(score[u] > thr1).mean())


def split(train_full, test, seed, n_train=500, n_qubits=8):
    tr = balanced_subsample(train_full, n_train, seed)
    prep = make_preprocessor(n_qubits).fit(tr)
    return prep.transform(tr), tr["y"].values, prep.transform(test)


def kernel_pair(kind, v, Xtr, Xte=None, dmap=None, reps=2, ent="linear"):
    """Train kernel (and test-vs-train kernel if Xte is given) for setting v (scale or gamma)."""
    if kind == "zz":
        Str = zz_statevectors(v * Xtr, reps, ent, dmap)
        Ktr = fidelity_kernel(Str, Str)
        Kte = None if Xte is None else fidelity_kernel(zz_statevectors(v * Xte, reps, ent, dmap), Str)
    elif kind == "twin":
        Ktr = classical_twin_kernel(v * Xtr, v * Xtr)
        Kte = None if Xte is None else classical_twin_kernel(v * Xte, v * Xtr)
    else:
        Ktr = rbf_kernel(Xtr, gamma=v)
        Kte = None if Xte is None else rbf_kernel(Xte, Xtr, gamma=v)
    return Ktr, Kte


def cv_select(kind, Xtr, ytr, folds, **kw):
    grid = GAMMA_GRID if kind == "rbf" else SCALE_GRID
    best = (-1, None, None)
    for v in grid:
        K, _ = kernel_pair(kind, v, Xtr, **kw)
        for C in C_GRID:
            s = np.mean([SVC(kernel="precomputed", C=C).fit(K[np.ix_(a, a)], ytr[a]).score(K[np.ix_(b, a)], ytr[b])
                         for a, b in folds])
            if s > best[0]:
                best = (s, v, C)
    return best[1], best[2], best[0]


def classical_family(Xtr):
    return [rbf_kernel(Xtr, gamma=g) for g in GAMMA_GRID] + [classical_twin_kernel(s * Xtr, s * Xtr) for s in SCALE_GRID]


def run_seed(train_full, test, seed, evaluate, with_g=True, references=True):
    """Main comparison for one seed. Returns a list of result rows (one per model)."""
    Xtr, ytr, Xte = split(train_full, test, seed)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Xtr, ytr))
    fam = classical_family(Xtr) if with_g else None
    rows = []
    for name, cfg in KERNEL_MODELS.items():
        kw = {"dmap": cfg["dmap"]} if cfg["kind"] == "zz" else {}
        v, C, cv = cv_select(cfg["kind"], Xtr, ytr, folds, **kw)
        Ktr, Kte = kernel_pair(cfg["kind"], v, Xtr, Xte, **kw)
        clf = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
        row = dict(seed=seed, model=name, setting=v, C=C, cv_acc=cv, **evaluate(clf.decision_function(Kte), clf.predict(Kte)))
        if fam is not None and cfg["kind"] == "zz":
            row["g_min"] = min(geometric_difference(Kc, Ktr, 1e-3) for Kc in fam)
        rows.append(row)
    cv = {C: np.mean([LogisticRegression(C=C, max_iter=5000).fit(Xtr[a], ytr[a]).score(Xtr[b], ytr[b]) for a, b in folds])
          for C in LR_C_GRID}
    lr = LogisticRegression(C=max(cv, key=cv.get), max_iter=5000).fit(Xtr, ytr)
    rows.append(dict(seed=seed, model="logistic regression", C=lr.C, cv_acc=max(cv.values()),
                     **evaluate(lr.decision_function(Xte), lr.predict(Xte))))
    if references:
        for name, m in [("ref: random forest (same 500 points)", RandomForestClassifier(300, random_state=seed, n_jobs=-1)),
                        ("ref: gradient boosting (same 500 points)", HistGradientBoostingClassifier(random_state=seed))]:
            m.fit(Xtr, ytr)
            rows.append(dict(seed=seed, model=name, **evaluate(m.predict_proba(Xte)[:, 1], m.predict(Xte))))
    return rows
