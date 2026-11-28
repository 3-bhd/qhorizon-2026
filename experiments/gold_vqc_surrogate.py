"""Is the VQC's edge on unseen attacks quantum, or does it come from its function class?

Claim: with RX(x_i) angle encoding, qubit i is in state rho_i = (I - sin(x_i) Y + cos(x_i) Z) / 2, so for ANY
ansatz parameters the VQC output <Z_0> = Tr(Z_0 U rho(x) U^dagger) is a linear combination of the 3^n product
features prod_i f_i(x_i), with f_i in {1, cos x_i, sin x_i}.
Part 1: check this exactly (least squares on random points and random ansatz parameters).
Part 2: classical surrogate = L2 logistic regression on those 3^8 = 6561 features (same scale as the VQC,
        C chosen by 5-fold CV over 25 values), same 5 seeds and 500 points, scored at equal false alarm.
"""
import json, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load, tag_unseen, balanced_subsample, make_preprocessor
from src.vqc import VQC

N_QUBITS = 8
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
(OUTDIR / "scores").mkdir(parents=True, exist_ok=True)
vqc_params = json.loads(pd.read_csv(ROOT / "results" / "vqc_runs.csv").params.iloc[0])
SCALE, REPS = vqc_params["scale"], vqc_params["reps"]


def trig_features(X):
    """(m, n) -> (m, 3^n) products of {1, cos x_i, sin x_i}."""
    per = np.stack([np.ones_like(X), np.cos(X), np.sin(X)], axis=2)  # (m, n, 3)
    F = per[:, 0, :]
    for i in range(1, X.shape[1]):
        F = (F[:, :, None] * per[:, i, None, :]).reshape(len(X), -1)
    return F


# Part 1: exactness check with random ansatz parameters
rng = np.random.default_rng(0)
m = VQC(N_QUBITS, REPS, 1.0)
m.theta_ = rng.uniform(-np.pi, np.pi, m.ansatz.num_parameters)
Xr = rng.uniform(-3, 3, size=(8000, N_QUBITS))
from src.kernels import statevectors
z = m._expect_z(statevectors(m.fm, Xr), m.theta_)
F = trig_features(Xr)
w, *_ = np.linalg.lstsq(F[:7000], z[:7000], rcond=None)
print(f"Part 1: max |VQC output - linear model on 6561 trig features| on 1000 held-out points: "
      f"{np.abs(F[7000:] @ w - z[7000:]).max():.2e} (output range {z.min():.2f} to {z.max():.2f})", flush=True)

# Part 2: classical surrogate
train_full, test = load("KDDTrain+"), load("KDDTest+")
yte = test["y"].values
unseen = tag_unseen(test, train_full).values
seen = (yte == 1) & ~unseen
normal = yte == 0
C_GRID = list(np.logspace(-4, 4, 25))
rows = []
for seed in range(5):
    t = time.time()
    tr = balanced_subsample(train_full, 500, seed)
    prep = make_preprocessor(N_QUBITS).fit(tr)
    Xtr, ytr = prep.transform(tr), tr["y"].values
    Ftr = trig_features(SCALE * Xtr)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Ftr, ytr))
    cv = {C: np.mean([LogisticRegression(C=C, max_iter=5000).fit(Ftr[a], ytr[a]).score(Ftr[b], ytr[b]) for a, b in folds])
          for C in C_GRID}
    C = max(cv, key=cv.get)
    clf = LogisticRegression(C=C, max_iter=5000).fit(Ftr, ytr)
    Xte = prep.transform(test)
    score = np.concatenate([clf.decision_function(trig_features(SCALE * Xte[i:i + 4000])) for i in range(0, len(Xte), 4000)])
    np.save(OUTDIR / "scores" / f"vqc_classical_surrogate__seed{seed}.npy", score)
    row = dict(seed=seed, model="classical surrogate of VQC", C=C, cv_acc=cv[C], train_acc=clf.score(Ftr, ytr),
               auc_all=roc_auc_score(yte, score), auc_unseen=roc_auc_score(yte[normal | unseen], score[normal | unseen]),
               auc_seen=roc_auc_score(yte[normal | seen], score[normal | seen]))
    for fa in [0.05, 0.01]:
        thr = np.quantile(score[normal], 1 - fa); pred = score > thr
        row[f"seen_recall@FA{fa:g}"] = pred[seen].mean(); row[f"unseen_recall@FA{fa:g}"] = pred[unseen].mean()
    rows.append(row)
    print(f"seed {seed}: C={C:.3g} unseen@5% {row['unseen_recall@FA0.05']:.3f} auc_unseen {row['auc_unseen']:.3f} ({time.time() - t:.0f}s)", flush=True)

S = pd.DataFrame(rows)
S.to_csv(OUTDIR / "gold_vqc_surrogate_runs.csv", index=False)
fa = pd.read_csv(ROOT / "results" / "gold_fa_runs.csv")
both = pd.concat([fa[fa.model.isin(["quantum VQC", "logistic regression", "RBF SVM"]) & (fa.tuning != "alignment (d2)")], S])
cols = ["auc_all", "auc_seen", "auc_unseen", "seen_recall@FA0.05", "unseen_recall@FA0.05", "unseen_recall@FA0.01"]
pd.set_option("display.width", 250)
print(both.groupby("model", sort=False)[cols].agg(["mean", "std"]).round(3).to_string())
print(both.pivot_table(index="model", columns="seed", values="unseen_recall@FA0.05").round(3).to_string())
